# eval_ceiling.py
# Realized CEILING: what end-to-end tok/s could a perfect reranker achieve?
# At every re-plan we fork the live state, measure each candidate's realized
# rollout reward, and pick the actual best (oracle-in-loop), then keep decoding
# with it. We exclude the oracle-DISCOVERY forking time from the throughput, so
# the number reflects "if you always picked the realized-best candidate".
#
# Compared against the baseline (proxy top-1) on the same held-out prompts, this
# gives (a) the maximum realized speedup any candidate reranker can reach and
# (b) whether the offline reward signal transfers to realized decoding.
#
# Usage:
#   python -m knapspec_rerank.eval_ceiling --model Qwen/Qwen3-8B \
#       --longctx govreport --longctx-tokens 8000 --num-prompts 6 --start-idx 50 \
#       --max-new-tokens 450 --coeffs 0.203932 7.79477e-05 0.348216

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from profile_modules import profile_model
from self_speculation_strategy.knapspec_generator import KnapspecGenerator
from self_speculation_strategy.knapspec import Knapspec
from knapspec_rerank.diagnostic import RerankDiagnosticGenerator, _ACCUMULATE_STEPS


class OracleInLoopGenerator(RerankDiagnosticGenerator):
    """Runs a full generation; at each re-plan, forks+measures every candidate
    and switches the skip-set to the realized-best one. Tracks the forking
    (discovery) time so it can be excluded from the throughput number."""

    @torch.inference_mode()
    def generate_oracle(self, prompt: str, max_new_tokens: int = 450) -> dict:
        self.knapspec_model = Knapspec(L=self.L, M=int(self.M), model=self.model,
                                       coefficients=self.coefficients, sim_threshold=self.sim_threshold)
        self.knapspec_model.candidate_callback = self._capture
        self._pending_candidates = None
        self.window_records = []

        enc = self.env.tok(prompt, return_tensors="pt")
        input_ids_list = enc["input_ids"][0].tolist()
        input_ids = torch.tensor([input_ids_list], device=self.model.device)
        eos_ids = [self.env.eos_id] if self.env.eos_id is not None else []

        self.step_count = 0
        output_ids = []
        past_key_values = None
        fire_step = 1 + _ACCUMULATE_STEPS
        fork_time = 0.0

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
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
                tf = time.perf_counter()
                pend = self._pending_candidates  # full candidates incl. skip_set
                self._measure_window(pend, input_ids, output_ids, past_key_values, eos_ids)
                # oracle: switch to the realized-best candidate for the next window.
                # recorded candidates omit skip_set, so match back by budget_bin.
                best = max(self.window_records[-1]["candidates"], key=lambda c: c["real_tps_mean"])
                skip = next(c["skip_set"] for c in pend if c["budget_bin"] == best["budget_bin"])
                self.knapspec_model.skip_set = list(skip)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                fork_time += time.perf_counter() - tf
                self._pending_candidates = None

            if any(e in output_ids for e in eos_ids):
                break

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        n = len(output_ids)
        decode_time = wall - fork_time
        return {"tokens": n, "wall": wall, "fork_time": fork_time,
                "eff_tps": n / decode_time if decode_time > 0 else 0.0,
                "raw_tps": n / wall if wall > 0 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--longctx", default="govreport", choices=["govreport", "pg19"])
    ap.add_argument("--longctx-tokens", type=int, default=8000)
    ap.add_argument("--num-prompts", type=int, default=6)
    ap.add_argument("--start-idx", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=450)
    ap.add_argument("--optimize-interval", type=int, default=32)
    ap.add_argument("--gamma", type=int, default=8)
    ap.add_argument("--skip-budget", type=int, default=8)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-candidates", type=int, default=24)
    ap.add_argument("--coeffs", type=float, nargs=3, default=None)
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

    from knapspec_rerank.longctx import build_longctx_prompts
    prompts = build_longctx_prompts(tok, args.longctx, args.start_idx + args.num_prompts, args.longctx_tokens)
    prompts = prompts[args.start_idx:]
    print(f"[CEILING] {len(prompts)} held-out prompts\n")

    def base_gen():
        return KnapspecGenerator(env, gamma=args.gamma, skip_budget_M=args.skip_budget,
                                 optimize_interval=args.optimize_interval, coefficients=coeffs,
                                 sim_threshold=args.sim_threshold)

    base_tps, oracle_tps = [], []
    for i, prompt in enumerate(prompts):
        if device == "cuda":
            torch.cuda.empty_cache()
        with torch.inference_mode():
            rb = base_gen().generate(prompt=prompt, max_new_tokens=args.max_new_tokens, sample=False)
        b = rb.num_output_tokens / rb.total_time if rb.total_time else 0.0

        if device == "cuda":
            torch.cuda.empty_cache()
        og = OracleInLoopGenerator(env, gamma=args.gamma, skip_budget_M=args.skip_budget,
                                   optimize_interval=args.optimize_interval, coefficients=coeffs,
                                   sim_threshold=args.sim_threshold, horizon=args.horizon,
                                   repeats=args.repeats, max_candidates=args.max_candidates)
        r = og.generate_oracle(prompt=prompt, max_new_tokens=args.max_new_tokens)
        sp = 100.0 * (r["eff_tps"] - b) / b if b else 0.0
        base_tps.append(b); oracle_tps.append(r["eff_tps"])
        print(f"  prompt{args.start_idx + i}: baseline {b:6.2f}  oracle {r['eff_tps']:6.2f} tok/s "
              f"(raw {r['raw_tps']:.2f}, fork {r['fork_time']:.1f}s)  ceiling {sp:+5.1f}%")

    b, o = sum(base_tps) / len(base_tps), sum(oracle_tps) / len(oracle_tps)
    print(f"\n[CEILING RESULT] baseline {b:.2f} -> oracle {o:.2f} tok/s = {100.0*(o-b)/b:+.1f}% "
          f"realized ceiling over {len(prompts)} prompts")


if __name__ == "__main__":
    main()
