# run_r1_eval.py
"""KnapSpec-R1 head-to-head deployment eval.

Compares deployable policies on HELD-OUT prompts using END-TO-END wall-clock
(num_output_tokens / total_time -- includes draft+verify+optimize, unlike the
gate's per-round reward):

  * A0        : stock KnapSpec default (gamma=10)              <- baseline
  * A3_fixed  : best static mode from the gate (gamma=5)
  * bandit    : trained context-binned policy (KnapSpec-R1)

Each policy runs free (no reference forcing = real deployment), but we also run
AR once per prompt to (a) verify losslessness and (b) report speedup. Paired
per-prompt deltas with a bootstrap 95% CI, since gains are small/noisy.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from self_speculation_strategy.autoregressive_generator import AutoregressiveGenerator
from self_speculation_strategy.knapspec_generator import KnapspecGenerator
from knapspec_r1.controller import ModeController, train_binned_policy


def boot_ci(deltas, n=5000, lo=2.5, hi=97.5, seed=0):
    """Percentile bootstrap CI of the mean of paired deltas, resampling prompts
    with replacement (seeded for reproducibility)."""
    if not deltas:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    m = len(deltas)
    means = []
    for _ in range(n):
        s = sum(deltas[rng.randrange(m)] for _ in range(m)) / m
        means.append(s)
    means.sort()
    return (sum(deltas) / m, means[int(lo / 100 * n)], means[int(hi / 100 * n)])


def make_gen(env, coeff, args, controller):
    g = KnapspecGenerator(env, gamma=args.default_gamma, skip_budget_M=args.skip_budget,
                          optimize_interval=args.optimize_interval, coefficients=coeff,
                          sim_threshold=args.sim_threshold)
    g.r1_controller = controller
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=get_valid_dataset_formats())
    ap.add_argument("--start-idx", type=int, default=15, help="held-out start")
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--default-gamma", type=int, default=10)
    ap.add_argument("--default-threshold", type=float, default=0.7)
    ap.add_argument("--skip-budget", type=int, default=8)
    ap.add_argument("--optimize-interval", type=int, default=64)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--train-logs", nargs="+", required=True, help="gate JSONL(s) to train policy")
    ap.add_argument("--policy-bin", type=int, default=256)
    ap.add_argument("--policy-out", default="bench_out/r1_policy.json")
    args = ap.parse_args()

    Path(args.policy_out).parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # train policy from gate logs
    policy = train_binned_policy(args.train_logs, bin_width=args.policy_bin,
                                 out_path=args.policy_out)
    print("[POLICY] context-binned table (bin=%d):" % args.policy_bin)
    for b, m in sorted(policy["table"].items(), key=lambda x: int(x[0])):
        print(f"   ctx {int(b)*args.policy_bin:>6d}+ -> {m}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16,
        device_map="auto" if device == "cuda" else None, low_cpu_mem_usage=True).eval()
    env = Env(model=model, tok=tok, device=device, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id)
    torch.set_grad_enabled(False)

    coeff = profile_model(env.model)
    print(f"[PROFILE] {coeff}")

    examples = get_dataset(dataset_format=args.dataset, num_samples=None,
                           random_shuffle=False, seed=42)
    examples = examples[args.start_idx:args.start_idx + args.num_samples]
    print(f"[DATA] {len(examples)} held-out prompts (start={args.start_idx})")

    policies = {
        "A0": ModeController(kind="fixed", fixed_name="A0_default",
                             default_gamma=args.default_gamma, default_threshold=args.default_threshold),
        "A3_fixed": ModeController(kind="fixed", fixed_name="A3_conservative",
                                   default_gamma=args.default_gamma, default_threshold=args.default_threshold),
        "bandit": ModeController(kind="bandit", policy=policy,
                                 default_gamma=args.default_gamma, default_threshold=args.default_threshold),
    }
    ar = AutoregressiveGenerator(env, coefficients=coeff)

    per_prompt = {name: [] for name in policies}  # tok/s per prompt
    for pid, ex in enumerate(examples):
        prompt = ex.input
        if args.enable_thinking:
            prompt = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ref = ar.generate(prompt=prompt, max_new_tokens=args.max_length, temperature=0.0, sample=False)
        ref_ids = ref.output_ids
        line = [f"P{pid} (ref {len(ref_ids)} tok)"]
        for name, ctrl in policies.items():
            gen = make_gen(env, coeff, args, ctrl)
            res = gen.generate(prompt=prompt, max_new_tokens=args.max_length, temperature=0.0, sample=False)
            tps = res.num_output_tokens / res.total_time if res.total_time else 0.0
            n = min(len(res.output_ids), len(ref_ids))
            lossless = res.output_ids[:n] == ref_ids[:n]
            per_prompt[name].append(tps)
            line.append(f"{name}={tps:.1f}{'' if lossless else '!LOSSY'}")
        print("  ".join(line))

    print("\n=== deployment results (end-to-end tok/s, %d prompts) ===" % len(examples))
    a0 = per_prompt["A0"]
    base = sum(a0) / len(a0)
    for name, vals in per_prompt.items():
        mean = sum(vals) / len(vals)
        deltas = [(v - a) / a for v, a in zip(vals, a0)]  # per-prompt relative speedup
        sp, clo, chi = boot_ci(deltas)
        print(f"{name:10s} {mean:6.2f} tok/s   speedup {1+sp:.3f}x  95%CI[{1+clo:.3f}, {1+chi:.3f}]")
    print(f"\n[bandit deviation rate from A0: {policies['bandit'].deviation_rate():.2%}]")
    print("Gate oracle ceilings (hindsight): mmlu 1.073x, aime 1.036x")


if __name__ == "__main__":
    main()
