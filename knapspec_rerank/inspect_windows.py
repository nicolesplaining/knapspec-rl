# inspect_windows.py — per-window summary of a diagnostic JSONL.
import json, sys

for path in sys.argv[1:]:
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        w = json.loads(ln)
        cs = w["candidates"]
        t1 = [c for c in cs if c["is_proxy_top1"]][0]
        orc = max(cs, key=lambda c: c["real_tps_mean"])
        gap = (orc["real_tps_mean"] - t1["real_tps_mean"]) / t1["real_tps_mean"] * 100
        print(
            "prompt{p} step{s:3d} ctx{c:5d} ncand{n:3d} | "
            "top1 skips{ts:2d}(a{ta}/m{tm}) {tt:.1f}tps  "
            "oracle skips{os:2d}(a{oa}/m{om}) {ot:.1f}tps  gap{g:+.1f}%".format(
                p=w.get("prompt_idx"), s=w["window_id"], c=w["context_length"],
                n=w["num_candidates"], ts=t1["skip_count"], ta=t1["n_attn_skip"],
                tm=t1["n_mlp_skip"], tt=t1["real_tps_mean"], os=orc["skip_count"],
                oa=orc["n_attn_skip"], om=orc["n_mlp_skip"], ot=orc["real_tps_mean"], g=gap,
            )
        )
