# analyze_gate.py
"""Oracle-gap analysis for the KnapSpec-R1 gate.

Reads the per-round JSONL from run_r1_collect.py and answers the make-or-break
question: is there slack a mode-selector could capture over always-A0?

Reports, as deployed throughput (sum accepted / sum latency):
  * A0 (stock KnapSpec)            -- the baseline
  * each fixed mode                -- best single static knob setting
  * per-prompt oracle              -- best mode chosen once per prompt
  * context-binned oracle          -- best mode per context-length bin (the
                                      ceiling a *contextual* bandit could reach)
All as speedup vs A0. If every ceiling ~= A0, stop: no slack to learn.
"""
import argparse
import json
from collections import defaultdict


def tps(rows):
    acc = sum(r["num_accepted_tokens"] for r in rows)
    lat = sum(r["total_latency"] for r in rows)
    return (acc / lat) if lat > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="bench_out/r1_collect.jsonl")
    ap.add_argument("--bin", type=int, default=512, help="context-length bin width")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.log) if l.strip()]
    if not rows:
        print("no rows"); return

    modes = sorted({r["mode"] for r in rows})
    prompts = sorted({r["prompt_id"] for r in rows})
    default = rows[0].get("knapspec_default_mode", "A0_default")

    # by mode (global deployed tok/s)
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    a0 = tps(by_mode[default])

    print(f"\n=== per-mode deployed throughput ({len(prompts)} prompts) ===")
    print(f"{'mode':18s} {'tok/s':>8s} {'speedup':>8s} {'mean_acc':>9s} {'acc/round':>10s}")
    for m in modes:
        rws = by_mode[m]
        mean_acc = sum(r["acceptance_rate"] for r in rws) / len(rws)
        acc_round = sum(r["num_accepted_tokens"] for r in rws) / len(rws)
        t = tps(rws)
        print(f"{m:18s} {t:8.2f} {t/a0:7.3f}x {mean_acc:9.3f} {acc_round:10.2f}")

    # per-prompt oracle: best mode per prompt
    oracle_acc = oracle_lat = 0.0
    for p in prompts:
        best = max(modes, key=lambda m: tps([r for r in by_mode[m] if r["prompt_id"] == p]))
        prs = [r for r in by_mode[best] if r["prompt_id"] == p]
        oracle_acc += sum(r["num_accepted_tokens"] for r in prs)
        oracle_lat += sum(r["total_latency"] for r in prs)
    pp_oracle = oracle_acc / oracle_lat if oracle_lat > 0 else 0.0

    # context-binned oracle: best mode per (context-length bin), pooled across prompts
    def cbin(r):
        return r["context_length"] // args.bin
    bins = defaultdict(lambda: defaultdict(list))  # bin -> mode -> rows
    for r in rows:
        bins[cbin(r)][r["mode"]].append(r)
    cb_acc = cb_lat = 0.0
    for b, mode_rows in bins.items():
        best = max(mode_rows, key=lambda m: tps(mode_rows[m]))
        cb_acc += sum(r["num_accepted_tokens"] for r in mode_rows[best])
        cb_lat += sum(r["total_latency"] for r in mode_rows[best])
    cb_oracle = cb_acc / cb_lat if cb_lat > 0 else 0.0

    print(f"\n=== oracle ceilings (vs A0={a0:.2f} tok/s) ===")
    print(f"{'per-prompt oracle':28s} {pp_oracle:8.2f} {pp_oracle/a0:7.3f}x")
    print(f"{'context-binned oracle':28s} {cb_oracle:8.2f} {cb_oracle/a0:7.3f}x  (bin={args.bin})")
    print(f"\nINTERPRETATION: context-binned oracle is the contextual-bandit ceiling.")
    print(f"If it is ~1.0x, there is no slack to learn. If >>1.0x, build the policy.")


if __name__ == "__main__":
    main()
