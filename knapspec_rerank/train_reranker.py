# train_reranker.py
# Learning-to-rank over KnapSpec candidates. Each diagnostic window gives a set
# of candidates with pre-decision features and a MEASURED real tok/s. We learn a
# model that scores candidates so its argmax beats KnapSpec's proxy top-1.
#
# Because every candidate's real tok/s was measured, we can evaluate ANY
# selection policy offline (no new inference): leave-prompts-out CV, then report
# how much of the oracle headroom the learned reranker recovers vs the proxy
# top-1 and vs simple rules.
#
# Trains a final model on all data and pickles it (+ feature list) for the
# in-loop realized-speedup eval (eval_realized.py).
#
# Usage:
#   python -m knapspec_rerank.train_reranker knapspec_rerank/out/*.jsonl \
#       --save knapspec_rerank/out/reranker.pkl

import argparse
import glob
import json
import pickle
import statistics
from typing import List

import numpy as np

try:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    _HAVE_SK = True
except Exception:
    _HAVE_SK = False

# Pre-decision features only (no real_tps — that's the label). Must match the
# features the in-loop selector can compute (eval_realized.py), i.e. candidate
# features + context_length.
FEATURES = [
    "skip_count", "n_attn_skip", "n_mlp_skip", "alpha", "cos_avg",
    "pred_tpt", "pred_draft_len", "budget_bin", "context_length",
]


def load_windows(paths: List[str]) -> List[dict]:
    rows = []
    for pat in paths:
        for path in glob.glob(pat):
            for ln in open(path):
                ln = ln.strip()
                if ln:
                    rows.append(json.loads(ln))
    return [w for w in rows if w.get("num_candidates", 0) >= 2]


def feat_row(window, cand):
    # Order MUST match FEATURES (and eval_realized's in-loop selector).
    return [
        cand["skip_count"], cand["n_attn_skip"], cand["n_mlp_skip"],
        cand["alpha"], cand["cos_avg"], cand["pred_tpt"], cand["pred_draft_len"],
        cand["budget_bin"], window["context_length"],
    ]


def proxy_top1(cs):
    for c in cs:
        if c["is_proxy_top1"]:
            return c
    return max(cs, key=lambda c: c["pred_tpt"])


def build_xy(windows):
    """Feature matrix + per-window-normalized labels. The target is each
    candidate's real tok/s divided by its window's mean, so the model learns
    RELATIVE candidate quality (scale-free) rather than absolute throughput
    (which is dominated by context length). argmax is unchanged within a window."""
    X, y = [], []
    for w in windows:
        cs = w["candidates"]
        wm = statistics.mean(c["real_tps_mean"] for c in cs) or 1.0
        for c in cs:
            X.append(feat_row(w, c))
            y.append(c["real_tps_mean"] / wm)
    return np.array(X), np.array(y)


def evaluate_policy(windows, pick_fn):
    """pick_fn(window) -> chosen candidate. Returns mean real tok/s of picks and
    fraction of measured-oracle headroom recovered."""
    picked, top1, oracle = [], [], []
    wins = 0
    for w in windows:
        cs = w["candidates"]
        p = pick_fn(w)
        t = proxy_top1(cs)
        o = max(cs, key=lambda c: c["real_tps_mean"])
        picked.append(p["real_tps_mean"])
        top1.append(t["real_tps_mean"])
        oracle.append(o["real_tps_mean"])
        if p["real_tps_mean"] > t["real_tps_mean"] + 1e-9:
            wins += 1
    base, ceil, got = statistics.mean(top1), statistics.mean(oracle), statistics.mean(picked)
    span = ceil - base
    recov = 100.0 * (got - base) / span if span > 1e-9 else 0.0
    return {"real_tps": got, "recovered_pct": recov, "win_rate": 100.0 * wins / len(windows),
            "speedup_vs_top1": 100.0 * (got - base) / base}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--save", type=str, default=None)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    windows = load_windows(args.paths)
    groups = [w.get("prompt_idx", i) for i, w in enumerate(windows)]
    n_groups = len(set(groups))
    print(f"Loaded {len(windows)} windows across {n_groups} prompt groups, "
          f"{sum(len(w['candidates']) for w in windows)} candidate rows.\n")

    # ---- Baselines (simple rules), evaluated on all windows ----
    rules = {
        "proxy_top1 (KnapSpec)": lambda w: proxy_top1(w["candidates"]),
        "highest_alpha": lambda w: max(w["candidates"], key=lambda c: c["alpha"]),
        "highest_pred_tpt": lambda w: max(w["candidates"], key=lambda c: c["pred_tpt"]),
        "most_skips": lambda w: max(w["candidates"], key=lambda c: c["skip_count"]),
    }
    print("=== Simple-rule baselines (all windows) ===")
    for name, fn in rules.items():
        r = evaluate_policy(windows, fn)
        print(f"  {name:24s}: {r['real_tps']:6.2f} tok/s  "
              f"recover {r['recovered_pct']:+6.1f}%  speedup {r['speedup_vs_top1']:+5.1f}%  "
              f"win {r['win_rate']:4.0f}%")

    if not _HAVE_SK:
        print("\n[!] scikit-learn not available; skipping learned reranker. "
              "pip install scikit-learn")
        return

    # ---- Learned reranker: leave-prompts-out CV ----
    print(f"\n=== Learned reranker ({args.folds}-fold GroupKFold by prompt) ===")
    n_splits = min(args.folds, n_groups)
    if n_splits < 2:
        print("  Need >=2 prompt groups for CV; training on all instead.")
        n_splits = 0

    cv_results = []
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        widx = np.arange(len(windows))
        for tr, te in gkf.split(widx, groups=[groups[i] for i in widx]):
            Xtr, ytr = build_xy([windows[i] for i in tr.tolist()])
            model = GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                              learning_rate=0.05, subsample=0.8)
            model.fit(Xtr, ytr)

            test_windows = [windows[i] for i in te]

            def pick(w, m=model):
                cs = w["candidates"]
                scores = m.predict(np.array([feat_row(w, c) for c in cs]))
                return cs[int(np.argmax(scores))]

            cv_results.append(evaluate_policy(test_windows, pick))

        agg = lambda k: statistics.mean(r[k] for r in cv_results)
        print(f"  CV reranker            : {agg('real_tps'):6.2f} tok/s  "
              f"recover {agg('recovered_pct'):+6.1f}%  speedup {agg('speedup_vs_top1'):+5.1f}%  "
              f"win {agg('win_rate'):4.0f}%   (held-out)")

    # ---- Final model on all data ----
    Xall, yall = build_xy(windows)
    final = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                      learning_rate=0.05, subsample=0.8)
    final.fit(Xall, yall)

    imp = sorted(zip(FEATURES, final.feature_importances_), key=lambda x: -x[1])
    print("\n  feature importances:", ", ".join(f"{n}={v:.2f}" for n, v in imp[:6]))

    if args.save:
        with open(args.save, "wb") as fh:
            pickle.dump({"model": final, "features": FEATURES}, fh)
        print(f"\n[SAVE] {args.save}")


if __name__ == "__main__":
    main()
