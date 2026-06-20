# run_interval_sweep.py
"""Sweep KnapSpec's hardcoded optimize_interval (default 64).

optimize_interval controls how often KnapSpec re-runs its DP layer-selection.
We measured that DP eating 20-30% of wall-clock, so re-optimizing less often
could reclaim it -- IF acceptance doesn't degrade from a staler skip-set. This
sweep finds the static optimum and quantifies the overhead/acceptance tradeoff;
it's the gate for a future "re-optimize only on drift" bandit.

End-to-end tok/s (includes the optimize cost) is the metric. Baseline = 64.
"""
import argparse, random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from self_speculation_strategy.knapspec_generator import KnapspecGenerator


def boot_ci(deltas, n=5000, seed=0):
    if not deltas:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed); m = len(deltas); means = []
    for _ in range(n):
        means.append(sum(deltas[rng.randrange(m)] for _ in range(m)) / m)
    means.sort()
    return (sum(deltas) / m, means[int(0.025 * n)], means[int(0.975 * n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=get_valid_dataset_formats())
    ap.add_argument("--start-idx", type=int, default=11)
    ap.add_argument("--num-samples", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--gamma", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--skip-budget", type=int, default=8)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--intervals", nargs="+", type=int, default=[16, 32, 64, 128, 256, 1000000])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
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

    examples = get_dataset(dataset_format=args.dataset, num_samples=None, random_shuffle=False, seed=42)
    examples = examples[args.start_idx:args.start_idx + args.num_samples]
    print(f"[DATA] {len(examples)} held-out prompts (start={args.start_idx}); intervals={args.intervals}")

    tps = {iv: [] for iv in args.intervals}      # tok/s per prompt
    ovh = {iv: [] for iv in args.intervals}      # optimize overhead fraction per prompt
    for pid, ex in enumerate(examples):
        prompt = ex.input
        if args.enable_thinking:
            prompt = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True)
        line = [f"P{pid}"]
        for iv in args.intervals:
            gen = KnapspecGenerator(env, gamma=args.gamma, skip_budget_M=args.skip_budget,
                                    optimize_interval=iv, coefficients=coeff, sim_threshold=args.sim_threshold)
            gen.threshold = args.threshold
            res = gen.generate(prompt=prompt, max_new_tokens=args.max_length, temperature=0.0, sample=False)
            t = res.num_output_tokens / res.total_time if res.total_time else 0.0
            o = (res.optimization_time / res.total_time) if res.total_time else 0.0
            tps[iv].append(t); ovh[iv].append(o)
            label = "never" if iv >= 1_000_000 else str(iv)
            line.append(f"{label}={t:.1f}")
        print("  ".join(line))

    base_iv = 64 if 64 in args.intervals else args.intervals[0]
    base = tps[base_iv]
    print(f"\n=== optimize_interval sweep (end-to-end tok/s, {len(examples)} prompts, baseline={base_iv}) ===")
    print(f"{'interval':>10s} {'tok/s':>8s} {'vs64':>8s} {'95% CI':>18s} {'opt_overhead':>13s}")
    for iv in args.intervals:
        mean = sum(tps[iv]) / len(tps[iv])
        deltas = [(v - b) / b for v, b in zip(tps[iv], base)]
        sp, lo, hi = boot_ci(deltas)
        label = "never" if iv >= 1_000_000 else str(iv)
        print(f"{label:>10s} {mean:8.2f} {1+sp:7.3f}x [{1+lo:.3f}, {1+hi:.3f}] {sum(ovh[iv])/len(ovh[iv])*100:11.1f}%")


if __name__ == "__main__":
    main()
