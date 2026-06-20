# autotune.py
"""KnapSpec auto-tuner: pick (gamma, optimize_interval) for a given model.

Why this shape (and not an RL policy): the optimal config is a *static* setting
whose reward is *aggregate* throughput — a stable, low-variance signal (unlike the
noisy per-window selection that defeats bandits/RL). So the right tool is a fast
micro-sweep, plus a knowledge base that turns into a model->config predictor once
enough models have been tuned.

Modes:
  sweep   : profile the model, micro-sweep the (gamma, interval) grid on a few
            short prompts, pick the best config, append to the KB.
  predict : read off a config from the KB (k-NN in model-feature space) WITHOUT
            sweeping. Requires >= MIN_KB models; else falls back to sweep.
  auto    : predict if the KB is rich enough, else sweep (default).

Model features (cheap, from one profiling pass): L, hidden, heads, kv_heads,
t_mlp, attn latency slope/intercept, and the attn/mlp latency ratio at 2k ctx.
"""
import argparse, json, math, os, random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import Env
from data import get_dataset, get_valid_dataset_formats
from profile_modules import profile_model
from self_speculation_strategy.knapspec_generator import KnapspecGenerator

KB_PATH_DEFAULT = "bench_out/autotune_kb.json"
MIN_KB = 6                      # models needed before predict-without-sweep is trusted
GAMMA_GRID = [5, 10]
INTERVAL_GRID = [64, 256, 10**9]   # 64 = stock default; 10**9 = "optimize once"
DEFAULT_CFG = (10, 64)             # stock KnapSpec
FEAT_KEYS = ["L", "hidden", "heads", "kv_heads", "t_mlp", "attn_slope",
             "attn_intercept", "ratio_2k"]


def iv_name(iv):
    return "never" if iv >= 10**9 else str(iv)


def extract_features(model, coeff):
    c1, c2, c3 = coeff
    cfg = model.config
    L = cfg.num_hidden_layers
    heads = cfg.num_attention_heads
    return {
        "L": L,
        "hidden": cfg.hidden_size,
        "heads": heads,
        "kv_heads": getattr(cfg, "num_key_value_heads", heads),
        "t_mlp": c1,
        "attn_slope": c2,
        "attn_intercept": c3,
        "ratio_2k": (c2 * 2048 + c3) / c1 if c1 else 0.0,   # attn/mlp cost ratio @2k
    }


def run_config(env, coeff, gamma, interval, prompts, max_length, sim_threshold=0.5):
    tps = []
    for p in prompts:
        gen = KnapspecGenerator(env, gamma=gamma, optimize_interval=interval,
                                coefficients=coeff, sim_threshold=sim_threshold)
        res = gen.generate(prompt=p, max_new_tokens=max_length, temperature=0.0, sample=False)
        tps.append(res.num_output_tokens / res.total_time if res.total_time else 0.0)
    return sum(tps) / len(tps) if tps else 0.0


def micro_sweep(env, coeff, prompts, max_length):
    results = {}
    for g in GAMMA_GRID:
        for iv in INTERVAL_GRID:
            t = run_config(env, coeff, g, iv, prompts, max_length)
            results[(g, iv)] = t
            print(f"  [sweep] gamma={g:<3d} interval={iv_name(iv):<6s} -> {t:.2f} tok/s")
    return results


def kb_load(path):
    return json.load(open(path)) if os.path.exists(path) else []


def kb_save(path, kb):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(kb, open(path, "w"), indent=2)


def predict_from_kb(features, kb, k=3):
    """k-NN over z-scored features -> majority best config among neighbors."""
    if len(kb) < MIN_KB:
        return None
    keys = FEAT_KEYS
    mat = [[e["features"][kk] for kk in keys] for e in kb]
    mean = [sum(col) / len(col) for col in zip(*mat)]
    std = [(sum((x - m) ** 2 for x in col) / len(col)) ** 0.5 or 1.0
           for col, m in zip(zip(*mat), mean)]
    def z(v):
        return [(v[kk] - mean[i]) / std[i] for i, kk in enumerate(keys)]
    fz = z(features)
    dists = []
    for e in kb:
        ez = z(e["features"])
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(fz, ez)))
        dists.append((d, tuple(e["best"])))
    dists.sort()
    from collections import Counter
    vote = Counter(cfg for _, cfg in dists[:k]).most_common(1)[0][0]
    return vote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="aime24", choices=get_valid_dataset_formats())
    ap.add_argument("--mode", default="auto", choices=["auto", "sweep", "predict"])
    ap.add_argument("--probe-start", type=int, default=25)
    ap.add_argument("--probe-prompts", type=int, default=3)
    ap.add_argument("--probe-length", type=int, default=512)
    ap.add_argument("--kb", default=KB_PATH_DEFAULT)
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

    print(f"[AUTOTUNE] {args.model}: profiling...")
    coeff = profile_model(env.model)
    feats = extract_features(model, coeff)
    print(f"[FEATURES] {json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in feats.items()})}")

    kb = kb_load(args.kb)
    pred = predict_from_kb(feats, kb)

    if args.mode == "predict" or (args.mode == "auto" and pred is not None):
        if pred is None:
            print(f"[PREDICT] KB has only {len(kb)} models (< {MIN_KB}); cannot predict — run --mode sweep.")
            return
        g, iv = pred
        print(f"\n=== PREDICTED CONFIG (from KB, no sweep) ===")
        print(f"  gamma={g}, optimize_interval={iv_name(iv)}   [k-NN over {len(kb)} models]")
        return

    # sweep
    examples = get_dataset(dataset_format=args.dataset, num_samples=None, random_shuffle=False, seed=42)
    sl = examples[args.probe_start:args.probe_start + args.probe_prompts]
    prompts = []
    for ex in sl:
        p = ex.input
        if args.enable_thinking:
            p = tok.apply_chat_template([{"role": "user", "content": p}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=True)
        prompts.append(p)

    print(f"[SWEEP] {len(prompts)} probe prompts x {args.probe_length} tok over "
          f"{len(GAMMA_GRID)*len(INTERVAL_GRID)} configs")
    results = micro_sweep(env, coeff, prompts, args.probe_length)
    best = max(results, key=results.get)
    default_tps = results.get(DEFAULT_CFG, max(results.values()))
    bg, biv = best
    speedup = results[best] / default_tps if default_tps else 1.0

    print(f"\n=== RECOMMENDED CONFIG for {args.model} ===")
    print(f"  gamma={bg}, optimize_interval={iv_name(biv)}")
    print(f"  {results[best]:.2f} tok/s  ({speedup:.3f}x vs stock gamma=10/interval=64)")

    # record to KB
    kb = [e for e in kb if e["model"] != args.model]  # replace if re-tuned
    kb.append({"model": args.model, "features": feats, "best": [bg, biv],
               "best_tps": results[best], "default_tps": default_tps, "speedup": speedup,
               "grid": {f"{g}_{iv_name(iv)}": t for (g, iv), t in results.items()}})
    kb_save(args.kb, kb)
    print(f"[KB] recorded -> {args.kb} ({len(kb)} models; predictor activates at {MIN_KB})")


if __name__ == "__main__":
    main()
