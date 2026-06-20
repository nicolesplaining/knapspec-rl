# Experiment data (pulled from both H100 boxes)

`from_box192/` = SXM H100 (baseline ~19.5 tok/s), `from_box209/` = PCIe H100
(baseline ~16.5 tok/s). Absolute tok/s differ by box; only within-box relative
speedups are comparable. Logs are in `../logs/box192/` and `../logs/box209/`.

## Per-window diagnostic JSONLs (one JSON object per re-plan window)
Each window: `context_length`, `candidate_pool_size`, and a `candidates` list with
per-candidate `skip_count / n_attn_skip / n_mlp_skip / alpha / cos_avg / pred_tpt /
pred_draft_len / budget_bin / is_proxy_top1 / real_tps_mean / real_tps_std`.

| File | What | Reward horizon |
|---|---|---|
| `smoke_qwen3_4b.jsonl` | smoke test, Qwen3-4B, ctx ~195 | 24 |
| `diag_qwen3_8b_aime24.jsonl` | AIME medium-context diagnostic (4 win) | 24 |
| `diag_qwen3_8b_govreport8k.jsonl` | GovReport 8K diagnostic (12 win) | 24 |
| `train_govreport8k.jsonl` | training collection, docs 0–7 (~29 win) | 24 |
| `from_box192/train_govreport8k_b.jsonl` | training collection, docs 8–19 (~44 win) | 24 |
| `fw_192.jsonl` / `fw_209.jsonl` | **full-window bake-off** (docs 50–55, 18 win) — §8.6 | **96** |

Analyze any of these: `python -m knapspec_rerank.analyze <file...>`
Per-window detail:    `python knapspec_rerank/inspect_windows.py <file...>`

## Trained models (pickles)
| File | What |
|---|---|
| `from_box192/reranker.pkl` | LTR (GBR), trained on 20 prompt groups (offline +1.3%) |
| `from_box192/grpo.pkl` | offline GRPO policy, 20 groups (offline +2.0%) |
| `from_box209/reranker.pkl` | LTR, trained on docs 0–7 only (smaller set) |
| `from_box209/onpolicy.pkl` | on-policy GRPO policy (realized −5.6%) |

## Headline results (see ../EXPERIMENTS.md)
- Offline oracle headroom (h=24 reward): ~14%, top-1 never the per-window best.
- Full-window (h=96) bake-off: top-1 is the per-window winner in **1/18 (6%)**;
  real per-window headroom **~7.7%** (half the h=24 figure was a short-rollout artifact).
- Realized end-to-end: every reranker ≤ 0 (LTR −1.7%/−3%, on-policy GRPO −5.6%,
  margin 0.10 +0.5%@12p but −1.4%@24p). Proxy top-1 unbeaten realized.
