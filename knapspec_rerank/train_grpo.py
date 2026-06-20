# train_grpo.py
# A GRPO experiment for candidate reranking, run OFFLINE on logged windows.
#
# Each diagnostic window is a "group": the candidates are the actions, and every
# action's reward (real tok/s) was already measured. The policy pi_theta(cand|win)
# is a softmax over a small MLP's per-candidate scores. GRPO training: for each
# window, sample G candidates from the policy, compute group-relative advantages
# A_i = (r_i - mean)/(std+eps), and ascend sum(A_i * log pi(i)).
#
# We compare GRPO head-to-head against the supervised learning-to-rank model
# (GradientBoostingRegressor on per-window-normalized labels) on IDENTICAL
# leave-prompts-out folds, plus the proxy-top-1 baseline. This tests whether
# sampling-based GRPO buys anything over LTR when rewards are fully observed.
#
# Usage:
#   python -m knapspec_rerank.train_grpo knapspec_rerank/out/*.jsonl \
#       --save knapspec_rerank/out/grpo.pkl

import argparse
import pickle
import statistics

import numpy as np
import torch
import torch.nn as nn

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from knapspec_rerank.train_reranker import (
    FEATURES, feat_row, load_windows, proxy_top1, evaluate_policy, build_xy,
)

torch.manual_seed(0)
np.random.seed(0)


class Scorer(nn.Module):
    def __init__(self, d_in, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):                      # x: [n_cand, d_in]
        return self.net(x).squeeze(-1)         # [n_cand]


def standardizer(train_windows):
    X = np.array([feat_row(w, c) for w in train_windows for c in w["candidates"]], dtype=np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


def win_feats(window, mu, sd):
    X = np.array([feat_row(window, c) for c in window["candidates"]], dtype=np.float64)
    return torch.tensor((X - mu) / sd, dtype=torch.float32)


def train_grpo(train_windows, mu, sd, epochs=300, G=8, lr=1e-3, ent_coef=0.01):
    model = Scorer(len(FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    feats = [win_feats(w, mu, sd) for w in train_windows]
    rewards = [torch.tensor([c["real_tps_mean"] for c in w["candidates"]], dtype=torch.float32)
               for w in train_windows]
    for _ in range(epochs):
        order = np.random.permutation(len(train_windows))
        for i in order:
            x, r = feats[i], rewards[i]
            n = x.shape[0]
            scores = model(x)
            logp = torch.log_softmax(scores, dim=0)
            probs = torch.softmax(scores, dim=0)
            g = min(G, n)
            idx = torch.multinomial(probs.detach(), g, replacement=False)
            rs = r[idx]
            adv = (rs - rs.mean()) / (rs.std() + 1e-6)
            entropy = -(probs * logp).sum()
            loss = -(adv * logp[idx]).mean() - ent_coef * entropy
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def grpo_pick_fn(model, mu, sd):
    def pick(w):
        with torch.no_grad():
            s = model(win_feats(w, mu, sd))
        return w["candidates"][int(torch.argmax(s))]
    return pick


def ltr_pick_fn(model):
    def pick(w):
        X = np.array([feat_row(w, c) for c in w["candidates"]])
        return w["candidates"][int(np.argmax(model.predict(X)))]
    return pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--save", type=str, default=None)
    args = ap.parse_args()

    windows = load_windows(args.paths)
    groups = [w.get("prompt_idx", i) for i, w in enumerate(windows)]
    n_groups = len(set(groups))
    print(f"Loaded {len(windows)} windows / {n_groups} prompt groups / "
          f"{sum(len(w['candidates']) for w in windows)} candidates\n")

    base = evaluate_policy(windows, lambda w: proxy_top1(w["candidates"]))
    print(f"proxy_top1 baseline: {base['real_tps']:.2f} tok/s\n")

    n_splits = min(args.folds, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    widx = np.arange(len(windows))

    grpo_cv, ltr_cv = [], []
    for fold, (tr, te) in enumerate(gkf.split(widx, groups=[groups[i] for i in widx])):
        tr_w = [windows[i] for i in tr]
        te_w = [windows[i] for i in te]
        mu, sd = standardizer(tr_w)

        gm = train_grpo(tr_w, mu, sd, epochs=args.epochs, G=args.group)
        grpo_cv.append(evaluate_policy(te_w, grpo_pick_fn(gm, mu, sd)))

        Xtr, ytr = build_xy(tr_w)
        lm = GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                       learning_rate=0.05, subsample=0.8).fit(Xtr, ytr)
        ltr_cv.append(evaluate_policy(te_w, ltr_pick_fn(lm)))
        print(f"  fold {fold}: GRPO speedup {grpo_cv[-1]['speedup_vs_top1']:+.1f}% "
              f"win {grpo_cv[-1]['win_rate']:.0f}%   |   "
              f"LTR speedup {ltr_cv[-1]['speedup_vs_top1']:+.1f}% win {ltr_cv[-1]['win_rate']:.0f}%")

    def agg(rs, k):
        return statistics.mean(r[k] for r in rs)

    print("\n=== Held-out CV (leave-prompts-out), vs proxy top-1 ===")
    for name, rs in [("GRPO", grpo_cv), ("LTR (GBR)", ltr_cv)]:
        print(f"  {name:10s}: speedup {agg(rs,'speedup_vs_top1'):+5.1f}%   "
              f"recover {agg(rs,'recovered_pct'):+6.1f}%   win {agg(rs,'win_rate'):4.0f}%")

    # final GRPO policy on all data
    mu, sd = standardizer(windows)
    final = train_grpo(windows, mu, sd, epochs=args.epochs, G=args.group)
    if args.save:
        with open(args.save, "wb") as fh:
            pickle.dump({"state_dict": final.state_dict(), "mu": mu, "sd": sd,
                         "features": FEATURES, "hidden": 16}, fh)
        print(f"\n[SAVE] {args.save}")


if __name__ == "__main__":
    main()
