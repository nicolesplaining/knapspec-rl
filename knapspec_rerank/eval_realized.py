# eval_realized.py
# Headline number: realized end-to-end speedup of the learned reranker vs
# KnapSpec's proxy top-1, on HELD-OUT prompts.
#
# For each prompt we decode twice with the real KnapspecGenerator:
#   (a) baseline  - KnapSpec's normal proxy top-1 skip_set selection
#   (b) reranker  - the learned model overrides selection at each re-plan
# Speculative decoding is exact, so both produce identical tokens; only
# wall-clock differs. We report tok/s for each and the speedup.
#
# Usage:
#   python -m knapspec_rerank.eval_realized \
#       --model Qwen/Qwen3-8B --reranker knapspec_rerank/out/reranker.pkl \
#       --longctx govreport --longctx-tokens 8000 --num-prompts 4 --start-idx 50 \
#       --max-new-tokens 450 --coeffs 0.203932 7.79477e-05 0.348216

import argparse
import pickle

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from self_speculation_strategy.knapspec_generator import KnapspecGenerator
from knapspec_rerank.train_reranker import FEATURES


def make_selector(bundle, margin: float = 0.0):
    """Supports both the LTR bundle ({'model': sklearn, 'features'}) and the GRPO
    bundle ({'state_dict', 'mu', 'sd', 'features', 'hidden'}).
    margin: conservative/abstention threshold — keep the proxy top-1 unless the
    predicted best exceeds top-1's predicted score by >margin (relative)."""
    feats = bundle["features"]

    if "state_dict" in bundle:  # GRPO torch policy
        import torch
        from knapspec_rerank.train_grpo import Scorer
        net = Scorer(len(feats), bundle.get("hidden", 16))
        net.load_state_dict(bundle["state_dict"])
        net.eval()
        mu, sd = bundle["mu"], bundle["sd"]

        def score(X):
            with torch.no_grad():
                return net(torch.tensor((X - mu) / sd, dtype=torch.float32)).numpy()
    else:                       # LTR sklearn regressor
        model = bundle["model"]

        def score(X):
            return model.predict(X)

    def selector(candidates, context_length):
        X = np.array([[{**c, "context_length": context_length}[name] for name in feats]
                      for c in candidates], dtype=np.float64)
        s = score(X)
        best_i = int(np.argmax(s))
        if margin > 0.0:
            top1_i = next((i for i, c in enumerate(candidates) if c.get("is_proxy_top1")), best_i)
            # abstain (keep proxy top-1) unless the predicted gain clears the margin
            if s[best_i] < s[top1_i] * (1.0 + margin):
                return candidates[top1_i]["skip_set"]
        return candidates[best_i]["skip_set"]

    return selector


def tps(res):
    return res.num_output_tokens / res.total_time if res.total_time else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reranker", required=True)
    ap.add_argument("--dataset", default=None, choices=get_valid_dataset_formats())
    ap.add_argument("--longctx", default=None, choices=["govreport", "pg19"])
    ap.add_argument("--longctx-tokens", type=int, default=8000)
    ap.add_argument("--num-prompts", type=int, default=4)
    ap.add_argument("--start-idx", type=int, default=50, help="offset to hold out from training prompts")
    ap.add_argument("--max-new-tokens", type=int, default=450)
    ap.add_argument("--optimize-interval", type=int, default=32)
    ap.add_argument("--gamma", type=int, default=8)
    ap.add_argument("--skip-budget", type=int, default=8)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--coeffs", type=float, nargs=3, default=None)
    ap.add_argument("--margin", type=float, default=0.0,
                    help="conservative selector: keep proxy top-1 unless predicted gain > margin")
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
    with open(args.reranker, "rb") as fh:
        bundle = pickle.load(fh)
    selector = make_selector(bundle, margin=args.margin)
    print(f"[SELECTOR] margin={args.margin}")

    if args.longctx:
        from knapspec_rerank.longctx import build_longctx_prompts
        # hold out prompts AFTER the training range by skipping start-idx docs
        prompts = build_longctx_prompts(tok, args.longctx,
                                        args.start_idx + args.num_prompts, args.longctx_tokens)
        prompts = prompts[args.start_idx:]
    else:
        ex = get_dataset(dataset_format=args.dataset, num_samples=None, random_shuffle=False)
        prompts = [e.input for e in ex[args.start_idx:args.start_idx + args.num_prompts]]

    print(f"[EVAL] {len(prompts)} held-out prompts\n")

    def new_gen():
        return KnapspecGenerator(env, gamma=args.gamma, skip_budget_M=args.skip_budget,
                                 optimize_interval=args.optimize_interval, coefficients=coeffs,
                                 sim_threshold=args.sim_threshold)

    base_tps, rer_tps = [], []
    for i, prompt in enumerate(prompts):
        if device == "cuda":
            torch.cuda.empty_cache()
        # NOTE: base KnapspecGenerator.generate is NOT decorated with
        # inference_mode, so we must disable autograd here or the 8K prefill +
        # generation graph blows up GPU memory.
        with torch.inference_mode():
            g = new_gen()
            rb = g.generate(prompt=prompt, max_new_tokens=args.max_new_tokens, sample=False)

            if device == "cuda":
                torch.cuda.empty_cache()
            g2 = new_gen()
            g2.candidate_selector = selector
            rr = g2.generate(prompt=prompt, max_new_tokens=args.max_new_tokens, sample=False)

        identical = (rb.output_ids == rr.output_ids)
        sp = 100.0 * (tps(rr) - tps(rb)) / tps(rb) if tps(rb) else 0.0
        base_tps.append(tps(rb)); rer_tps.append(tps(rr))
        print(f"  prompt{args.start_idx + i}: baseline {tps(rb):6.2f}  reranker {tps(rr):6.2f} "
              f"tok/s  speedup {sp:+5.1f}%  identical_output={identical}")

    b, r = sum(base_tps) / len(base_tps), sum(rer_tps) / len(rer_tps)
    print(f"\n[RESULT] baseline {b:.2f} tok/s  ->  reranker {r:.2f} tok/s  "
          f"= {100.0 * (r - b) / b:+.1f}% realized speedup over {len(prompts)} held-out prompts")


if __name__ == "__main__":
    main()
