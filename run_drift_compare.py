# run_drift_compare.py
"""Exp #2 — drift-triggered re-optimization vs static interval, at long context.

The one place adaptivity might beat a static default (Exp 5 vs 7: optimal interval
is context-dependent). Compares, at long context, all with gamma=5:

  static_256   optimize_interval=256, fixed cadence   <- baseline
  static_never optimize once, then freeze
  drift        re-optimize only when acceptance decays vs fresh post-opt baseline

If drift beats static_256 (CI > 1.0), a learned/triggered policy is justified.
If it ties/loses, the answer is "just set interval=256". Also reports the number
of re-optimizations each config performed (drift should adapt it).
"""
import argparse, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from self_speculation_strategy.knapspec_generator import KnapspecGenerator

# (name, gamma, interval, drift_reopt, acc_drop)
CONFIGS = [
    ("static_256",   5, 256,       False, 0.0),
    ("static_never", 5, 10**9,     False, 0.0),
    ("drift",        5, 64,        True,  0.08),
]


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
    ap.add_argument("--start-idx", type=int, default=22)
    ap.add_argument("--num-samples", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--enable-thinking", action="store_true")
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
    print(f"[DATA] {len(examples)} held-out prompts (start={args.start_idx})")

    tps = {name: [] for name, *_ in CONFIGS}
    nopt = {name: [] for name, *_ in CONFIGS}
    for pid, ex in enumerate(examples):
        prompt = ex.input
        if args.enable_thinking:
            prompt = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True)
        line = [f"P{pid}"]
        for name, g, iv, drift, drop in CONFIGS:
            gen = KnapspecGenerator(env, gamma=g, optimize_interval=iv,
                                    coefficients=coeff, sim_threshold=args.sim_threshold)
            gen.threshold = args.threshold
            if drift:
                gen.drift_reopt = True
                gen.drift_acc_drop = drop
            res = gen.generate(prompt=prompt, max_new_tokens=args.max_length, temperature=0.0, sample=False)
            t = res.num_output_tokens / res.total_time if res.total_time else 0.0
            tps[name].append(t)
            nopt[name].append(gen.knapspec_model.optimize_count)
            line.append(f"{name}={t:.1f}(opt{gen.knapspec_model.optimize_count})")
        print("  ".join(line))

    base = tps["static_256"]
    print(f"\n=== drift vs static re-optimization (end-to-end tok/s, {len(examples)} prompts) ===")
    print(f"{'config':>14s} {'tok/s':>8s} {'vs256':>8s} {'95% CI':>18s} {'avg #opt':>9s}")
    for name, *_ in CONFIGS:
        mean = sum(tps[name]) / len(tps[name])
        deltas = [(v - b) / b for v, b in zip(tps[name], base)]
        sp, lo, hi = boot_ci(deltas)
        print(f"{name:>14s} {mean:8.2f} {1+sp:7.3f}x [{1+lo:.3f}, {1+hi:.3f}] {sum(nopt[name])/len(nopt[name]):9.1f}")


if __name__ == "__main__":
    main()
