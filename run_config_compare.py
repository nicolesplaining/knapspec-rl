# run_config_compare.py
"""Exp #1 — confirm the combined static fix stacks.

Compares fixed (gamma, optimize_interval) configs head-to-head, end-to-end tok/s,
free-running, held-out, paired bootstrap CIs vs A0:

  A0_default     gamma=10 interval=64   <- stock KnapSpec (baseline)
  gamma_only     gamma=5  interval=64   <- the gamma fix alone
  interval_only  gamma=10 interval=256  <- the interval fix alone
  combined       gamma=5  interval=256  <- both (does it stack?)
"""
import argparse, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from self_speculation_strategy.knapspec_generator import KnapspecGenerator

CONFIGS = [
    ("A0_default",    10, 64),
    ("gamma_only",     5, 64),
    ("interval_only", 10, 256),
    ("combined",       5, 256),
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
    ap.add_argument("--start-idx", type=int, default=18)
    ap.add_argument("--num-samples", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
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

    tps = {name: [] for name, _, _ in CONFIGS}
    for pid, ex in enumerate(examples):
        prompt = ex.input
        if args.enable_thinking:
            prompt = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True)
        line = [f"P{pid}"]
        for name, g, iv in CONFIGS:
            gen = KnapspecGenerator(env, gamma=g, optimize_interval=iv,
                                    coefficients=coeff, sim_threshold=args.sim_threshold)
            gen.threshold = args.threshold
            res = gen.generate(prompt=prompt, max_new_tokens=args.max_length, temperature=0.0, sample=False)
            t = res.num_output_tokens / res.total_time if res.total_time else 0.0
            tps[name].append(t)
            line.append(f"{name}={t:.1f}")
        print("  ".join(line))

    base = tps["A0_default"]
    print(f"\n=== combined static fix (end-to-end tok/s, {len(examples)} prompts) ===")
    print(f"{'config':>14s} {'g/iv':>8s} {'tok/s':>8s} {'vs A0':>8s} {'95% CI':>18s}")
    for name, g, iv in CONFIGS:
        mean = sum(tps[name]) / len(tps[name])
        deltas = [(v - b) / b for v, b in zip(tps[name], base)]
        sp, lo, hi = boot_ci(deltas)
        print(f"{name:>14s} {f'{g}/{iv}':>8s} {mean:8.2f} {1+sp:7.3f}x [{1+lo:.3f}, {1+hi:.3f}]")


if __name__ == "__main__":
    main()
