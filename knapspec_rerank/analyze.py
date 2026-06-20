# analyze.py
# Turn the per-window diagnostic JSONL into the three decisive numbers:
#
#   1. HEADROOM   - oracle (best real tok/s among top-k) vs proxy top-1.
#                   If this is ~0, reranking cannot help: project is dead.
#   2. NOISE      - within-candidate tok/s coefficient of variation, and how
#                   often the oracle's lead over top-1 clears the measurement
#                   noise (a Welch-style significance check). If the lead is
#                   inside the noise, the "win" is not real.
#   3. LEARNABILITY - win-rate of top-1, plus whether trivial feature-based
#                   rules (highest alpha, lowest skip_count, ...) recover any of
#                   the oracle headroom. If only the oracle (hindsight) wins,
#                   the winner is not predictable and a reranker won't help.
#
# Usage:
#   python -m knapspec_rerank.analyze knapspec_rerank/out/diag_*.jsonl

import json
import math
import sys
import glob
import statistics
from typing import List, Dict


def load(paths: List[str]) -> List[dict]:
    rows = []
    for pat in paths:
        for path in glob.glob(pat):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
    return rows


def _proxy_top1(cands):
    for c in cands:
        if c["is_proxy_top1"]:
            return c
    return max(cands, key=lambda c: c["pred_tpt"])


def _se(c):
    """Standard error of a candidate's mean tok/s across repeats."""
    n = len(c.get("real_tps_samples", [])) or 1
    return c["real_tps_std"] / math.sqrt(n) if n > 0 else 0.0


def _pick(cands, key, reverse):
    return sorted(cands, key=lambda c: c[key], reverse=reverse)[0]


def analyze(rows: List[dict]) -> None:
    windows = [r for r in rows if r.get("num_candidates", 0) >= 2]
    if not windows:
        print("No multi-candidate windows found. (Need >=2 candidates per window "
              "to rerank — try a larger --skip-budget or different context lengths.)")
        return

    gaps, cov_all, sig_count = [], [], 0
    top1_is_oracle = 0
    # Strategy headroom recovery: real tok/s achieved by each simple rule,
    # normalized so 0 = always proxy-top1, 1 = hindsight oracle.
    strategies = {
        "proxy_top1": lambda cs: _proxy_top1(cs),
        "highest_alpha": lambda cs: _pick(cs, "alpha", True),
        "highest_cos": lambda cs: _pick(cs, "cos_avg", True),
        "most_skips": lambda cs: _pick(cs, "skip_count", True),
        "fewest_skips": lambda cs: _pick(cs, "skip_count", False),
        "highest_pred_tpt": lambda cs: _pick(cs, "pred_tpt", True),
    }
    strat_real = {k: [] for k in strategies}
    oracle_real, top1_real = [], []

    for w in windows:
        cs = w["candidates"]
        top1 = _proxy_top1(cs)
        oracle = max(cs, key=lambda c: c["real_tps_mean"])

        t1, orc = top1["real_tps_mean"], oracle["real_tps_mean"]
        top1_real.append(t1)
        oracle_real.append(orc)
        if t1 > 0:
            gaps.append((orc - t1) / t1 * 100.0)
        if oracle is top1 or oracle["budget_bin"] == top1["budget_bin"]:
            top1_is_oracle += 1

        # noise: coefficient of variation per candidate
        for c in cs:
            if c["real_tps_mean"] > 0:
                cov_all.append(c["real_tps_std"] / c["real_tps_mean"])

        # significance of oracle lead over top1 (Welch t, ~2 sigma)
        denom = math.sqrt(_se(oracle) ** 2 + _se(top1) ** 2)
        if denom > 0 and (orc - t1) / denom >= 2.0:
            sig_count += 1

        for name, fn in strategies.items():
            strat_real[name].append(fn(cs)["real_tps_mean"])

    n = len(windows)
    print(f"\n=== Reranking diagnostic over {n} re-plan windows "
          f"({len(rows)} rows, {sum(len(w['candidates']) for w in windows)} candidate evals) ===\n")

    # 1. HEADROOM
    print("[1] HEADROOM  (oracle vs proxy top-1 real tok/s)")
    print(f"    mean gap   : {statistics.mean(gaps):+.2f}%")
    print(f"    median gap : {statistics.median(gaps):+.2f}%")
    print(f"    p90 gap    : {sorted(gaps)[int(0.9 * (len(gaps) - 1))]:+.2f}%")
    print(f"    mean oracle tok/s: {statistics.mean(oracle_real):.2f}  "
          f"top1 tok/s: {statistics.mean(top1_real):.2f}")

    # 2. NOISE
    print("\n[2] NOISE")
    print(f"    mean within-candidate CoV : {statistics.mean(cov_all) * 100:.2f}%")
    print(f"    windows where oracle beats top-1 at >=2 sigma : "
          f"{sig_count}/{n} ({100 * sig_count / n:.1f}%)")

    # 3. LEARNABILITY
    print("\n[3] LEARNABILITY")
    print(f"    proxy top-1 IS the real oracle in : "
          f"{top1_is_oracle}/{n} ({100 * top1_is_oracle / n:.1f}%) of windows")
    base = statistics.mean(top1_real)
    orc = statistics.mean(oracle_real)
    span = orc - base
    print(f"    headroom recovered by simple rules (0=top1, 100=hindsight oracle):")
    for name in strategies:
        val = statistics.mean(strat_real[name])
        rec = 100.0 * (val - base) / span if span > 1e-9 else 0.0
        print(f"        {name:18s}: {val:7.2f} tok/s   ({rec:+6.1f}% of headroom)")

    # Verdict heuristic.
    print("\n=== VERDICT ===")
    mean_gap = statistics.mean(gaps)
    cov = statistics.mean(cov_all) * 100
    sig_frac = 100 * sig_count / n
    if mean_gap < 2.0:
        print("  WEAK: oracle headroom < 2%. Candidates are near-ties; reranking "
              "cannot meaningfully help. Consider widening the DP to a beam to get "
              "qualitatively diverse candidates.")
    elif sig_frac < 20.0:
        print(f"  NOISY: headroom is {mean_gap:.1f}% but only {sig_frac:.0f}% of wins "
              f"clear the {cov:.1f}% noise floor. Increase --repeats/--horizon or the "
              "signal isn't real.")
    else:
        best_rule = max(
            (k for k in strategies if k != "proxy_top1"),
            key=lambda k: statistics.mean(strat_real[k]),
        )
        best_rec = 100.0 * (statistics.mean(strat_real[best_rule]) - base) / span
        print(f"  ALIVE: {mean_gap:.1f}% mean headroom, {sig_frac:.0f}% of wins are "
              f"significant. Best simple rule '{best_rule}' already recovers "
              f"{best_rec:.0f}% of it -> a learned reranker on the full feature set "
              "should do better. Proceed to train.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python -m knapspec_rerank.analyze <diag.jsonl> [more.jsonl ...]")
        sys.exit(1)
    analyze(load(sys.argv[1:]))
