# analyze_detail.py - contextual breakdown of an R1 gate log
import argparse, json
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--bin", type=int, default=512)
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.log) if l.strip()]
modes = sorted({r["mode"] for r in rows})
# keep canonical order with A0 first
order = ["A0_default", "A1_aggressive", "A2_balanced", "A3_conservative", "A4_ar_fallback"]
modes = [m for m in order if m in modes] + [m for m in modes if m not in order]


def tps(rs):
    a = sum(r["num_accepted_tokens"] for r in rs)
    l = sum(r["total_latency"] for r in rs)
    return a / l if l else 0.0


a0 = tps([r for r in rows if r["mode"] == "A0_default"])

print("=== best mode by context-length bin ===")
print(f"{'ctx_bin':>12s} {'rows':>5s} " + " ".join(f"{m.split('_')[0]:>6s}" for m in modes) + "   winner(xA0)")
bins = defaultdict(lambda: defaultdict(list))
for r in rows:
    bins[r["context_length"] // args.bin][r["mode"]].append(r)
for b in sorted(bins):
    mr = bins[b]
    vals = {m: tps(mr.get(m, [])) for m in modes}
    win = max(vals, key=vals.get)
    nrows = sum(len(mr.get(m, [])) for m in modes)
    rng = f"{b*args.bin}-{b*args.bin+args.bin-1}"
    print(f"{rng:>12s} {nrows:>5d} " + " ".join(f"{vals[m]:6.1f}" for m in modes)
          + f"   {win.split('_')[0]} ({vals[win]/a0:.2f}x)")

print("\n=== per-prompt tok/s ===")
print(f"{'prompt':>7s} " + " ".join(f"{m.split('_')[0]:>6s}" for m in modes) + "   best")
for p in sorted({r["prompt_id"] for r in rows}):
    vals = {m: tps([r for r in rows if r["prompt_id"] == p and r["mode"] == m]) for m in modes}
    win = max(vals, key=vals.get)
    print(f"{p:>7d} " + " ".join(f"{vals[m]:6.1f}" for m in modes) + f"   {win.split('_')[0]}")

print("\n=== mode means ===")
for m in modes:
    rs = [r for r in rows if r["mode"] == m]
    acc = sum(r["acceptance_rate"] for r in rs) / len(rs)
    accr = sum(r["num_accepted_tokens"] for r in rs) / len(rs)
    dl = sum(r["draft_latency"] for r in rs) / len(rs) * 1000
    vl = sum(r["verify_latency"] for r in rs) / len(rs) * 1000
    print(f"{m:16s} tps={tps(rs):5.1f} acc={acc:.3f} acc/round={accr:4.2f} "
          f"draft={dl:5.1f}ms verify={vl:5.1f}ms rounds={len(rs)}")
