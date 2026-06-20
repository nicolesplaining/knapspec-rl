# train_onpolicy.py
# On-policy GRPO with a FULL-WINDOW realized reward.
#
# Two fixes over the offline reranker, which failed realized (§6):
#   1. Reward = full-window fork rollout (long horizon), so low-acceptance
#      aggressive configs are properly penalized (the offline short-rollout reward
#      was biased toward aggression).
#   2. Data is collected ALONG THE POLICY'S OWN TRAJECTORY (the policy's sampled
#      picks are committed and decoding continues), closing the distribution-shift
#      gap that sank the offline-trained models.
#
# Loop: for each round, decode training prompts; at every re-plan sample G
# candidates from the policy, fork + full-window-rollout each, store the group
# (all-candidate features + sampled idx + realized rewards), commit a sampled pick
# and continue. Then do a GRPO gradient update on the collected groups. Warm-start
# from the offline GRPO policy (grpo.pkl).
#
# Usage:
#   python -m knapspec_rerank.train_onpolicy --model Qwen/Qwen3-8B \
#       --warm knapspec_rerank/out/grpo.pkl --num-prompts 8 --rounds 2 \
#       --group 4 --horizon 64 --save knapspec_rerank/out/onpolicy.pkl \
#       --coeffs 0.203932 7.79477e-05 0.348216

import argparse
import pickle
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from profile_modules import profile_model
from self_speculation_strategy.knapspec import Knapspec
from knapspec_rerank.diagnostic import RerankDiagnosticGenerator, _ACCUMULATE_STEPS
from knapspec_rerank.rollout import clone_kv, rollout_throughput
from knapspec_rerank.train_grpo import Scorer
from knapspec_rerank.train_reranker import FEATURES


def feat_matrix(candidates, ctx_len):
    return np.array([[{**c, "context_length": ctx_len}[n] for n in FEATURES]
                     for c in candidates], dtype=np.float64)


class OnPolicyGenerator(RerankDiagnosticGenerator):
    def attach_policy(self, net, mu, sd, G, temp, horizon):
        self.net, self.mu, self.sd = net, mu, sd
        self.G, self.temp, self.pol_horizon = G, temp, horizon
        self.groups = []

    @torch.inference_mode()
    def collect(self, prompt, max_new_tokens):
        self.knapspec_model = Knapspec(L=self.L, M=int(self.M), model=self.model,
                                       coefficients=self.coefficients, sim_threshold=self.sim_threshold)
        self.knapspec_model.candidate_callback = self._capture
        self._pending_candidates = None

        enc = self.env.tok(prompt, return_tensors="pt")
        input_ids_list = enc["input_ids"][0].tolist()
        input_ids = torch.tensor([input_ids_list], device=self.model.device)
        eos_ids = [self.env.eos_id] if self.env.eos_id is not None else []
        self.step_count = 0
        output_ids = []
        past_key_values = None
        fire_step = 1 + _ACCUMULATE_STEPS

        while len(output_ids) < max_new_tokens:
            num_spec = min(self.gamma, max_new_tokens - len(output_ids) - 1)
            prev = len(output_ids)
            (input_ids, output_ids, past_key_values, _, _) = self.single_step_speculation(
                input_ids=input_ids, input_ids_list=input_ids_list, output_ids=output_ids,
                num_speculations=num_spec, past_key_values=past_key_values, eos_token_ids=eos_ids,
                sample=False, temperature=0.0, top_k=0, top_p=1.0, reference_output_ids=None)
            if len(output_ids) == prev:
                break
            fired = ((self.step_count % self.optimize_interval) == fire_step
                     and self._pending_candidates is not None)
            self.step_count += 1
            if fired:
                cands = self._pending_candidates
                ctx = past_key_values[0][0].shape[2]
                X = feat_matrix(cands, ctx)
                scores = self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32))
                probs = torch.softmax(scores / self.temp, dim=0)
                g = min(self.G, len(cands))
                idx = torch.multinomial(probs, g, replacement=False).tolist()
                # full-window realized reward for each sampled candidate
                rewards = []
                for j in idx:
                    tps, _, _ = rollout_throughput(
                        self.model, cands[j]["skip_set"], input_ids.clone(),
                        clone_kv(past_key_values), gamma=self.gamma, threshold=self.threshold,
                        eos_ids=eos_ids, horizon=self.pol_horizon)
                    rewards.append(tps)
                self.groups.append({"X": X, "idx": idx, "rewards": rewards})
                # commit a sampled pick (on-policy trajectory)
                self.knapspec_model.skip_set = list(cands[idx[0]]["skip_set"])
                self._pending_candidates = None
            if any(e in output_ids for e in eos_ids):
                break
        return len(output_ids)


def grpo_step(net, opt, groups, mu, sd, epochs=4):
    mu_t = torch.tensor(mu, dtype=torch.float32)
    sd_t = torch.tensor(sd, dtype=torch.float32)
    for _ in range(epochs):
        np.random.shuffle(groups)
        for grp in groups:
            X = torch.tensor((grp["X"] - mu) / sd, dtype=torch.float32)
            scores = net(X)
            logp = torch.log_softmax(scores, dim=0)
            idx = torch.tensor(grp["idx"], dtype=torch.long)
            r = torch.tensor(grp["rewards"], dtype=torch.float32)
            adv = (r - r.mean()) / (r.std() + 1e-6)
            loss = -(adv * logp[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--warm", default=None, help="warm-start policy (grpo.pkl)")
    ap.add_argument("--longctx", default="govreport")
    ap.add_argument("--longctx-tokens", type=int, default=8000)
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--start-idx", type=int, default=0, help="training prompts (held out: 50+)")
    ap.add_argument("--max-new-tokens", type=int, default=450)
    ap.add_argument("--optimize-interval", type=int, default=32)
    ap.add_argument("--gamma", type=int, default=8)
    ap.add_argument("--skip-budget", type=int, default=8)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=64, help="full-window reward rollout length")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--coeffs", type=float, nargs=3, default=None)
    ap.add_argument("--save", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True).eval()
    env = Env(model=model, tok=tok, device=device, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id)
    coeffs = tuple(args.coeffs) if args.coeffs else profile_model(env.model)

    # policy (warm-start strongly recommended so mu/sd are calibrated)
    if args.warm:
        b = pickle.load(open(args.warm, "rb"))
        net = Scorer(len(FEATURES), b.get("hidden", 16))
        net.load_state_dict(b["state_dict"])
        mu, sd = b["mu"], b["sd"]
        print(f"[WARM] loaded policy from {args.warm}")
    else:
        net = Scorer(len(FEATURES))
        mu, sd = np.zeros(len(FEATURES)), np.ones(len(FEATURES))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)

    from knapspec_rerank.longctx import build_longctx_prompts
    prompts = build_longctx_prompts(tok, args.longctx, args.start_idx + args.num_prompts, args.longctx_tokens)
    prompts = prompts[args.start_idx:]
    print(f"[ONPOLICY] {len(prompts)} training prompts, {args.rounds} rounds, "
          f"G={args.group}, horizon={args.horizon}")

    gen = OnPolicyGenerator(env, gamma=args.gamma, skip_budget_M=args.skip_budget,
                            optimize_interval=args.optimize_interval, coefficients=coeffs,
                            sim_threshold=args.sim_threshold, horizon=args.horizon, repeats=1)

    for rnd in range(args.rounds):
        gen.attach_policy(net, mu, sd, G=args.group, temp=args.temp, horizon=args.horizon)
        gen.groups = []
        t0 = time.perf_counter()
        for i, prompt in enumerate(prompts):
            if device == "cuda":
                torch.cuda.empty_cache()
            n = gen.collect(prompt, args.max_new_tokens)
            print(f"  round {rnd} prompt {i}: {n} tok, {len(gen.groups)} groups so far", flush=True)
        # reward stats this round
        all_r = [r for grp in gen.groups for r in grp["rewards"]]
        print(f"  round {rnd}: {len(gen.groups)} groups, mean reward {np.mean(all_r):.2f} tok/s, "
              f"collected in {time.perf_counter()-t0:.0f}s", flush=True)
        grpo_step(net, opt, gen.groups, mu, sd, epochs=4)
        print(f"  round {rnd}: GRPO update done", flush=True)

    with open(args.save, "wb") as fh:
        pickle.dump({"state_dict": net.state_dict(), "mu": mu, "sd": sd,
                     "features": FEATURES, "hidden": 16}, fh)
    print(f"[SAVE] {args.save}")


if __name__ == "__main__":
    main()
