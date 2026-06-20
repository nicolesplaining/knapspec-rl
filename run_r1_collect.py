# run_r1_collect.py
"""KnapSpec-R1 gate / data-collection harness.

For each prompt:
  1. run AR greedily to get the canonical reference token sequence,
  2. run EVERY candidate draft mode under reference-forcing (so all modes commit
     the identical token trajectory -- same states, lossless, apples-to-apples),
  3. log per-round (features + reward) rows to JSONL.

This produces both the offline bandit training data AND the oracle-gap analysis
that tells us whether there is any slack worth learning. Run analyze_gate.py on
the resulting JSONL.
"""
import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from self_speculation_strategy.autoregressive_generator import AutoregressiveGenerator
from self_speculation_strategy.knapspec_generator import KnapspecGenerator
from knapspec_r1.modes import get_candidate_modes, DEFAULT_MODE_NAME


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=get_valid_dataset_formats())
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--default-gamma", type=int, default=10)
    ap.add_argument("--default-threshold", type=float, default=0.7)
    ap.add_argument("--skip-budget", type=int, default=8)
    ap.add_argument("--optimize-interval", type=int, default=64)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--modes", nargs="+", default=None,
                    help="subset of mode names to run (default: all)")
    ap.add_argument("--out", default="bench_out/r1_collect.jsonl")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # fresh log
    open(args.out, "w").close()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    print(f"[MODEL] {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16,
        device_map="auto" if device == "cuda" else None,
        low_cpu_mem_usage=True,
    ).eval()

    env = Env(model=model, tok=tok, device=device,
              eos_id=tok.eos_token_id, pad_id=tok.pad_token_id)

    # Inference-only script: disable autograd globally so decode steps don't
    # accumulate an activation graph (otherwise long generations OOM).
    torch.set_grad_enabled(False)

    print("[PROFILE] measuring attn/mlp latencies...")
    coefficients = profile_model(env.model)
    print(f"[PROFILE] c1,c2,c3 = {coefficients}")

    examples = get_dataset(dataset_format=args.dataset, num_samples=None,
                           random_shuffle=False, seed=42)
    examples = examples[args.start_idx:args.start_idx + args.num_samples]
    print(f"[DATA] {len(examples)} prompts")

    modes = get_candidate_modes(args.default_gamma, args.default_threshold)
    if args.modes:
        modes = [m for m in modes if m.name in args.modes]
    print(f"[MODES] {[m.name for m in modes]}")

    ar = AutoregressiveGenerator(env, coefficients=coefficients)

    for pid, ex in enumerate(examples):
        prompt = ex.input
        if args.enable_thinking:
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True)

        # 1. canonical reference
        t0 = time.perf_counter()
        ref = ar.generate(prompt=prompt, max_new_tokens=args.max_length,
                          temperature=0.0, sample=False)
        ref_ids = ref.output_ids
        print(f"[P{pid}] reference {len(ref_ids)} toks in {time.perf_counter()-t0:.1f}s")

        # 2. every mode under reference-forcing
        for m in modes:
            gen = KnapspecGenerator(
                env, gamma=m.gamma, skip_budget_M=args.skip_budget,
                optimize_interval=args.optimize_interval,
                coefficients=coefficients, sim_threshold=args.sim_threshold)
            m.apply(gen)  # sets gamma + threshold
            gen.r1_log = args.out
            gen.r1_meta = {"prompt_id": pid, "mode": m.name,
                           "default_mode": DEFAULT_MODE_NAME}
            res = gen.generate(prompt=prompt, max_new_tokens=args.max_length,
                               temperature=0.0, sample=False,
                               reference_output_ids=ref_ids)
            ok = (res.output_ids[:len(ref_ids)] == ref_ids[:len(res.output_ids)])
            print(f"[P{pid}] {m.name:16s} gamma={m.gamma:<3d} thr={m.threshold:.2f} "
                  f"toks={res.num_output_tokens:<4d} lossless={ok}")

    print(f"[DONE] logs -> {args.out}")


if __name__ == "__main__":
    main()
