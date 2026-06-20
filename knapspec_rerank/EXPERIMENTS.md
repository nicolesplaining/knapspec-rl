# KnapSpec-Rerank: Experiments & Findings

Reward-based reranking of KnapSpec draft configurations. **Hypothesis:** KnapSpec's
DP already produces a *set* of near-optimal skip configurations and picks the
top-1 by a proxy metric (TPT). Because the proxy is imperfect (the paper itself
reports TPT↔throughput R²≈0.70), the proxy top-1 is often *not* the fastest
config in real wall-clock terms — so a learned model that reranks the
KnapSpec-approved candidates by measured reward can recover that gap, for free
(candidates already computed) and safely (speculative decoding is exact, so
config choice never changes the output — *exact in principle; only fp16-approximate
in practice, see §6.3*).

This doc records what we built, the diagnostic that tests whether the headroom
is real, and the reranker that tries to capture it.

---

## 1. Status at a glance

| Question | Verdict |
|---|---|
| Does proxy top-1 leave real throughput on the table? | **Yes — confirmed.** Offline oracle headroom ~13–15%. |
| Is the gap above measurement noise? | **Yes** (gap ~13–15%, fork-rollout noise ~0.2%). |
| Is the gap present in the headline long-context (8K) regime? | **Yes** (+14.5%, 11/11 windows significant). |
| Can a learned reranker recover headroom *offline* (leave-prompts-out CV)? | **Partly** — at 20 groups: GRPO +2.0%, LTR +1.3% over proxy top-1. |
| Does that translate to *realized* end-to-end speedup? | **No.** Offline LTR/GRPO are −1.7% (→ −3% over more prompts). |
| Did the margin selector or on-policy GRPO fix it? | **No.** Margin looked +0.5–0.8% on 12 prompts but **−1.4% on 24** (noise); on-policy GRPO **−5.6%**. See §8.5. |
| **Overall verdict** | **Negative result so far, but nuanced.** No reranker we built beats proxy top-1 realized (−1.7% to −5.6%). The ~14% offline headroom is ~half short-rollout artifact; with a proper full-window reward **~7.7% real per-window headroom remains** and proxy top-1 is the per-window winner only ~6% of the time (§8.6) — yet it's uncaptured end-to-end (per-window-best ≠ end-to-end-optimal). A full-window-reward oracle/reranker eval is the open test. |

---

## 2. Method

### 2.1 Where the candidates come from
`Knapspec.optimize()` runs a parallel DP that yields one near-optimal skip
configuration per discrete latency budget bin (~73–109 candidates for Qwen3-8B),
each scored by the proxy. It keeps the argmax (`is_proxy_top1`) and discards the
rest. We added **one inert, additive hook** in
`self_speculation_strategy/knapspec.py`:

- `candidate_callback` — emits the full candidate set + pre-decision features.
- `candidate_selector` — optionally overrides the proxy top-1 with a learned
  pick (returns a skip_set). Default `None` → behaviour unchanged.

Per-candidate features captured: `skip_count, n_attn_skip, n_mlp_skip, alpha`
(proxy acceptance), `cos_avg` (hidden-state cosine sim), `pred_tpt, pred_draft_len,
budget_bin`, plus window `context_length`.

> Note on candidate diversity: the candidate set is **2-D**, not just a 1-D budget
> sweep — at a *fixed* skip count there are several attn/MLP mixes (e.g. skip=3 as
> 0/3, 1/2, 2/1, 3/0). So reranking has genuine structure to exploit without
> needing to widen the DP to a beam (an earlier worry that turned out moot).

### 2.2 Measuring real reward (fork / rollback)
At every re-plan, `RerankDiagnosticGenerator` (subclasses the real
`KnapspecGenerator`, reuses its accumulate→optimize path verbatim) **forks** the
live decoding state (clones the KV cache) and runs a fixed-token rollout for each
candidate, `repeats` times, with `rollout.py`'s minimal exact spec-decoding step.
Reward = accepted tokens / wall-clock second. The fork is discarded; real
decoding then continues with the proxy top-1.

### 2.3 The three decisive numbers (`analyze.py`)
1. **Headroom** — oracle (best measured tok/s) vs proxy top-1. ~0 ⇒ dead.
2. **Noise** — within-candidate tok/s CoV + how often the oracle's lead clears a
   ~2σ significance bar. Lead inside noise ⇒ not real.
3. **Learnability** — is top-1 the oracle? do simple rules recover headroom?
   Only-hindsight-oracle-wins ⇒ not predictable.

### 2.4 Setup
- **Hardware:** 2× NVIDIA H100 (80 GB) — one PCIe, one SXM HBM3 (used in parallel
  for data collection + the two ceiling/realized diagnostics). torch 2.7.0 (CUDA),
  transformers 4.57.3, fp16. (Absolute tok/s differ across the two boxes — e.g.
  baseline ~17 tok/s on PCIe vs ~19.5 on SXM — so only *relative* speedups are
  compared within a box.)
- **Model:** Qwen3-8B (36 layers → 72 skippable attn/MLP blocks); Qwen3-4B for the smoke test.
- **Data:** AIME24 (short/medium context, long reasoning traces) and GovReport
  summarization truncated to ~8000 tokens (long context; pulled straight from HF
  via `longctx.py`, no local data files needed).
- **KnapSpec knobs:** gamma 8, skip-budget 8, sim-threshold 0.5,
  optimize-interval 32–64.
- **Diagnostic knobs:** horizon 24–32 committed tokens/rollout, repeats 2–3,
  max-candidates 20–28 at long context (subsampled to keep forking 8K caches
  tractable; the measured oracle is then a conservative *lower* bound).
- **Profiled latency coefficients** (per model, one-time): Qwen3-8B
  `c1=0.2039, c2=7.79e-5, c3=0.3482`; Qwen3-4B `c1=0.1499, c2=7.62e-5, c3=0.5695`.
  (attn latency ≫ mlp and grows with context, as expected.)

---

## 3. Results: the diagnostic

Headroom is real, consistent, and far above the noise floor in every regime.

| Regime | model | context | windows | mean headroom | median | p90 | noise (CoV) | sig (≥2σ) | top-1 = oracle |
|---|---|---|---|---|---|---|---|---|---|
| smoke | Qwen3-4B | ~195 | 1 | +25.0% | – | – | 0.89% | 1/1 | 0/1 |
| medium | Qwen3-8B (AIME) | 196–1159 | 4 | +13.6% | +14.3% | +22.8% | 0.40% | 4/4 | 0/4 |
| **long** | **Qwen3-8B (GovReport)** | **~8000** | **11** | **+14.5%** | **+11.4%** | **+26.0%** | **0.19%** | **11/11** | **0/11** |

**Proxy top-1 is never the real oracle**, and the oracle beats it by ~13–15% on
average with negligible measurement noise.

### 3.1 Mechanism — the proxy error is *bidirectional*
The oracle is usually a **more aggressive** skip config than the proxy top-1,
especially skipping more **attention** at long context (where attention latency
dominates). Representative GovReport @ 8K windows:

```
step  7 ctx 8009 | top1 skips15(a11/m4) 21.9tps  oracle skips28(a18/m10) 27.6tps  +26.0%
step 39 ctx 8126 | top1 skips12(a7/m5)  25.0tps  oracle skips29(a18/m11) 25.4tps  +1.7%
step 71 ctx 8254 | top1 skips11(a6/m5)  18.9tps  oracle skips30(a18/m12) 22.4tps  +18.7%
step103 ctx 8353 | top1 skips30(a19/m11) 21.8tps oracle skips15(a9/m6)  25.2tps  +15.6%   <-- reversal
```

Crucially the error goes **both ways**: usually TPT *under-skips*, but sometimes
it *over-skips* (step103). This is why naive heuristics fail — `most_skips`
recovers only ~24% of the headroom at long context (less at medium), and
`highest_alpha`/`highest_cos` are *worse* than top-1. A non-trivial, learned
mapping is required.

### 3.2 Why the proxy is imperfect (interpretation)
- At **short context** the profiled TPT is nearly flat across all candidates
  (`pred_tpt`≈0.038 for all 91 in the smoke window) — it cannot discriminate, so
  its top-1 is near-arbitrary while real tok/s ranges 2–3×.
- TPT uses **profiled average** latency coefficients and a **short-window** (~few
  tokens) acceptance estimate, both of which miss real kernel/cache effects and
  realized acceptance variance.

---

## 4. The reranker: offline learning-to-rank

**Design (`train_reranker.py`):** learning-to-rank over candidates. Because every
candidate's real tok/s was measured, *any* selection policy can be evaluated
offline (no new inference) via **leave-prompts-out** (GroupKFold) CV. Model:
gradient-boosted regressor; pick = argmax predicted reward within a window.

**Key modeling fix:** the first version regressed *absolute* tok/s and let
`context_length` dominate (feature importance 0.84) — useless for *within-window*
ranking. Switched to **per-window-normalized labels** (tok/s ÷ window mean) so the
model learns relative candidate quality, scale-free. After the fix the importances
are healthy: `cos_avg 0.27, pred_tpt 0.24, alpha 0.14, context_length 0.10, …`.

**Offline CV is data-limited but improves with prompt diversity:**

| Training set | prompt groups | LTR speedup vs top-1 (held-out) | LTR win-rate |
|---|---|---|---|
| 16 windows | 3 | −3.4% | — |
| ~30 windows | 5 | −1.0% (recover −55%) | 41% |
| **85 windows** | **20** | **+1.3% (recover +12%)** | **56%** |

So with ~20 prompt groups the reranker finally edges proxy top-1 *offline*. Data
is the binding constraint, as expected.

---

## 5. GRPO experiment (`train_grpo.py`)

We tested a **GRPO** variant: a softmax policy over a small MLP's per-candidate
scores, trained with group-relative policy gradient. Each window is a "group", the
candidates are the actions, and the (already-measured) real tok/s are the rewards
— so GRPO runs **offline** on the logged windows. Compared head-to-head with LTR
on **identical** leave-prompts-out folds.

| Training set | groups | GRPO speedup / win | LTR speedup / win |
|---|---|---|---|
| ~30 windows | 6 | **+0.8% / 55%** | −1.0% / 41% |
| 85 windows | 20 | **+2.0% / 52%** (recover +16.4%) | +1.3% / 56% (recover +12.0%) |

**Finding:** GRPO is **competitive-to-slightly-better than LTR offline** — which
*updates* the prior expectation that LTR strictly dominates in the full-information
regime. The reason: at small data, GRPO's selection-aligned objective + softmax +
entropy regularization generalize a bit better than a tree regressor fitting
normalized targets. But both are marginal (≈ proxy baseline), and the *same*
scorer architecture works for both — GRPO only changes the training signal. With
enumerable, fork-able candidates the "GRPO" part is largely incidental; *on-policy*
is the property that would matter (§6.2, §8).

---

## 6. Realized end-to-end results (the real test)

`eval_realized.py` decodes each *held-out* prompt twice with the real generator —
baseline (proxy top-1) vs reranker (`candidate_selector` attached) — and reports
tok/s plus speedup. Held-out split: train on GovReport docs 0–19, evaluate on docs
50+.

### 6.1 Both learners are *slower* realized, despite positive offline CV

| Model (train set) | held-out prompts | baseline → reranker | realized speedup |
|---|---|---|---|
| LTR (docs 0–7, ~40 win) | 4 | 16.95 → 16.21 | **−4.4%** |
| LTR (docs 0–19, 20 grp) | 4 | 19.47 → 19.13 | **−1.7%** |
| GRPO (docs 0–19, 20 grp) | 4 | 19.47 → 19.13 | **−1.7%** |

Per-prompt the picks differ and variance is high (LTR: +2.9/+3.7/−7.1/−5.9%;
GRPO: +5.7/+0.2/−4.0/−8.1%) — wins on ~half, big losses on the rest. More training
data moved LTR from −4.4% → −1.7%, but **neither beats the proxy realized yet**.

### 6.2 The key finding: offline (+1–2%) ≠ realized (−1.7%) → distribution shift

The offline CV says +1–2%; realized says −1.7%. The gap is **distribution shift**:
offline rewards were measured along the **baseline's** decoding trajectory (proxy
top-1 collection). Deploying a reranker changes the skip-sets → the decoding state
diverges → the policy operates **off-distribution** from its training data. GRPO
trained offline does not escape this (it's still fit to logged baseline-trajectory
windows). This is the textbook **offline→online RL gap**, and it is the principled
case for *on-policy* training (§8).

### 6.3 Exactness is only fp16-approximate

The realized A/B asserts identical output between baseline and reranker. It holds
on most prompts but **not all** (`identical_output=False` on ~half). Strict
exactness holds in *exact* arithmetic, but different skip-sets → different draft →
different parallel-verify batch shapes → fp16 rounding occasionally flips a greedy
argmax → divergence. So the "config never changes the output" claim is
**fp16-approximate**, not absolute. (Outputs remain valid model samples; this is a
numerical-determinism caveat, not a correctness bug in verification.)

---

## 7. In-flight diagnostics (decide whether on-policy is worth it)

Two cheap experiments running in parallel on the two H100s:

1. **Is −1.7% real or noise?** Realized A/B over **24** held-out prompts (vs 4),
   to get a tight estimate. With ±8% per-prompt variance, −1.7% over 4 prompts is
   within noise of break-even.
2. **Realized ceiling (`eval_ceiling.py`, oracle-in-loop):** at every re-plan,
   fork + measure *every* candidate's realized rollout and switch to the actual
   best (excluding the discovery-fork time). This gives (a) the max realized
   speedup any candidate reranker can reach and (b) whether the offline reward
   signal *transfers* to realized decoding. If the oracle gets ~+14% realized →
   offline reward transfers and the problem is "learn better / fix dist-shift"; if
   it only gets a couple % → the offline reward is a poor realized proxy and the
   true ceiling is low.

**Results:**
- **Realized over 16 prompts: mean ≈ −3.0%** (5 wins / 11 losses; range +5.5% to
  −13.1%). The 4-prompt −1.7% (§6.1) was optimistic — with more prompts the
  reranker is **definitively slower realized**, not noise.
- **Ceiling (oracle-in-loop, short-rollout reward): ≈ 0%** (+4.2 / −2.3 / +1.6 /
  −4.8% over 4 prompts). Picking the realized-best candidate *by the horizon-24
  fork-rollout reward* yields essentially nothing end-to-end — confirming the
  short-rollout reward signal **cannot identify realized-faster configs**. This is
  the direct motivation for the full-window-reward, on-policy run (§8 / running).

---

## 8. Would on-policy GRPO help? (analysis)

- **For:** it directly targets the diagnosed cause (distribution shift) and
  optimizes *realized* reward, sidestepping the question of whether fork-rollout
  reward is a valid proxy.
- **Against / risks:** (1) realized reward is noisy (±8%/prompt vs 0.2% fork CoV)
  → unstable gradients, many expensive rollouts needed; (2) headroom over an
  already-strong proxy is small (low single digits realistically), so it's a
  small-signal / high-noise / high-cost regime — the worst case for RL; (3) the
  cheap **conservative-margin** selector (deviate from top-1 only when predicted
  gain clears a margin) may capture most of the practical benefit by just capping
  the downside.
- **On-policy ≠ GRPO:** since candidates are enumerable and fork-able, on-policy
  data can be collected with *full* information → an on-policy cost-sensitive
  ranker, no sampling needed. GRPO sampling only earns its keep in true production
  logging (one config per window, partial feedback).
- **Best guess (pre-registered):** on-policy moves −1.7% → mildly positive (low
  single digits), not to the ~14% oracle.
- **Actual outcome (§8.5):** *worse* than predicted — on-policy GRPO came in at
  **−5.6%** (flat training reward, no convergence). The skeptical case won
  decisively; on-policy is not the fix here.

---

## 8.5 Final results: margin selector & on-policy GRPO

Both fixes from §8 were run (Qwen3-8B, GovReport-8K, held-out docs 50+).

**Conservative-margin selector** (deviate from proxy top-1 only when predicted gain
clears a relative margin), on the LTR model:

| margin | realized (12 prompts) | realized (24 prompts) |
|---|---|---|
| 0.05 | −1.9% | — |
| 0.10 | +0.5% | **−1.4%** |
| 0.20 | +0.8% | — |

The small positives at 12 prompts **did not survive 24 prompts** — within the
±8%/prompt noise band. The margin caps the downside (most windows abstain to
top-1) but does not produce a reliable net gain.

**On-policy GRPO** (`train_onpolicy.py`): warm-started from offline GRPO, 2 rounds,
G=4, full-window reward (horizon 64), data collected along the policy's own
trajectory. Training reward was **flat across rounds (21.0 → 20.9 tok/s)** — the
GRPO updates never found higher-reward configs — and the realized result was
**−5.6%**, *worse* than the offline reranker and the baseline. On-policy did not
fix it: small data + noisy full-window reward → no convergence, and committing
exploratory picks drifted the policy toward aggressive (low-acceptance) configs.

**Conclusion.** Across offline LTR, offline GRPO, on-policy GRPO, and the margin
selector, **nothing reliably beats KnapSpec's proxy top-1 in realized decoding.**
The offline oracle headroom (~14%) is a measurement artifact of the short
fork-rollout reward; it does not survive full-window realized decoding. For this
model/dataset, proxy top-1 is effectively optimal in practice.

---

## 8.6 Full-window per-candidate bake-off (refines the verdict)

To answer "how often is proxy top-1 the true *full-window* accepted-tok/s winner?",
we re-ran the per-candidate diagnostic with **horizon-96 rollouts** (≈ a full
re-plan window, vs the biased horizon-24 used originally), measuring every
candidate. 18 windows, GovReport docs 50–55.

| Reward | top-1 = per-window winner | per-window headroom (oracle vs top-1) |
|---|---|---|
| short rollout (h=24) | 0/15 (0%) | +14% |
| **full-window (h=96)** | **1/18 (5.6%)** | **+7.7%** (median +5.7%, p90 +17.7%) |

So: proxy top-1 is **not** the full-window winner in **~94%** of windows. Fixing
the reward **halved** the apparent headroom (14% → 7.7%) — i.e. ~half the original
"14%" was a short-rollout artifact — but **~7.7% per-window headroom is real**
(94% of windows significant, 0.05% noise).

**This softens the §8.5 "dead" verdict.** Real per-window headroom exists even with
a proper reward, yet every reranker lost realized (§6, §8.5). So the bottleneck is
*not* "no signal" — it's the gap between **per-window-isolated-best** and
**end-to-end-optimal policy**: the oracle is measured forking from the *baseline's*
trajectory (distribution shift on deployment), config switches have cross-window
effects, and the trained rerankers used the biased h=24 reward. Note the §7 ceiling
experiment that read ~0% used **horizon-16** (even more biased), so it
*under-measured* the true ceiling. **Untested:** an oracle-in-loop / reranker built
on the full-window (h≈96) reward, evaluated end-to-end — that is the open question.

---

## 9. Limitations / threats to validity

- **One main model.** Headline numbers are Qwen3-8B. Llama-3 / other sizes not run.
- **Few realized eval prompts (4).** High per-prompt variance (±8%); §7 widens this.
- **Candidate subsampling at long context** (max-candidates 20–28 of ~100): the
  measured oracle is a conservative lower bound, so offline headroom is understated.
- **Offline reward ≠ realized reward.** Fork-rollout (horizon 24, fixed skip-set)
  is not identical to realized end-to-end (config persists a whole window + dynamic
  drafting-exit). §7's ceiling experiment quantifies this.
- **Exactness is fp16-approximate** (§6.3).

---

## 10. Reproduce

```bash
# 1. Diagnostic (long context, headline regime)
python -m knapspec_rerank.run_diagnostic \
  --model Qwen/Qwen3-8B --longctx govreport --longctx-tokens 8000 \
  --num-prompts 5 --max-new-tokens 450 --optimize-interval 32 \
  --gamma 8 --skip-budget 8 --horizon 24 --repeats 3 --max-candidates 24 \
  --coeffs 0.203932 7.79477e-05 0.348216 --out knapspec_rerank/out/diag.jsonl
python -m knapspec_rerank.analyze knapspec_rerank/out/diag.jsonl
python knapspec_rerank/inspect_windows.py knapspec_rerank/out/diag.jsonl

# 2a. Train LTR reranker (offline CV + save)         2b. GRPO head-to-head + save
python -m knapspec_rerank.train_reranker knapspec_rerank/out/*.jsonl --save knapspec_rerank/out/reranker.pkl
python -m knapspec_rerank.train_grpo     knapspec_rerank/out/*.jsonl --save knapspec_rerank/out/grpo.pkl

# 3. Realized end-to-end A/B (works for either reranker.pkl or grpo.pkl)
python -m knapspec_rerank.eval_realized \
  --model Qwen/Qwen3-8B --reranker knapspec_rerank/out/reranker.pkl \
  --longctx govreport --longctx-tokens 8000 --num-prompts 24 --start-idx 50 \
  --max-new-tokens 450 --coeffs 0.203932 7.79477e-05 0.348216

# 4. Realized ceiling (oracle-in-loop)
python -m knapspec_rerank.eval_ceiling \
  --model Qwen/Qwen3-8B --longctx govreport --longctx-tokens 8000 \
  --num-prompts 6 --start-idx 50 --max-new-tokens 450 \
  --coeffs 0.203932 7.79477e-05 0.348216
```

## 11. Files

| File | Purpose |
|---|---|
| `rollout.py` | KV-cache fork + minimal exact spec-decoding rollout (reward measurement) |
| `diagnostic.py` | `RerankDiagnosticGenerator`: forks & measures all candidates at each re-plan |
| `run_diagnostic.py` | CLI to collect per-window JSONL (supports `--longctx`, `--start-idx`, `--max-candidates`) |
| `longctx.py` | HF long-context prompt loader (GovReport/PG19), no local data files |
| `analyze.py` | headroom / noise / learnability verdict |
| `inspect_windows.py` | per-window oracle-vs-top-1 detail |
| `train_reranker.py` | LTR (GBR), leave-prompts-out CV, saves model |
| `train_grpo.py` | GRPO policy (offline), head-to-head vs LTR on identical folds |
| `eval_realized.py` | end-to-end baseline-vs-reranker A/B (LTR or GRPO pickle); `--margin` for conservative selector |
| `eval_ceiling.py` | realized ceiling via oracle-in-loop forking |
| `train_onpolicy.py` | on-policy GRPO with full-window reward (warm-start from grpo.pkl) |
| core hook | `knapspec.py` `candidate_callback`/`candidate_selector` (inert by default); `knapspec_generator.py` propagates `candidate_selector` |

## 12. Next steps

The realized-speedup avenue is **closed** for this model/dataset (§8.5). If revisited:
1. **Fix the reward, not the model.** The core issue is the offline fork-rollout
   reward mis-ranking configs vs realized. A faithful per-window realized reward
   (decode the *actual* full window, measure it) collected purely on-policy might
   change the picture — but the ceiling (~0%) suggests limited upside.
2. **Different operating point.** The proxy is near-optimal at γ=8, interval=32 on
   GovReport-8K. Other regimes (smaller models, much longer context, batch>1, or
   datasets where acceptance varies more) might leave more realizable headroom.
3. **Generalize before investing more:** Llama-3-8B and PG19 to check whether the
   negative result is specific to Qwen3-8B/GovReport.

## Appendix: bugs found & fixed (dev log)

- `feat_row`/`FEATURES` dimension mismatch (10 vs 9) — broke GRPO and the LTR
  realized selector (train/serve skew). Fixed by aligning `feat_row` to `FEATURES`.
- `eval_realized` OOM at 8K — base `KnapspecGenerator.generate` isn't decorated
  with `inference_mode`, so autograd accumulated the full prefill+gen graph (~79 GB).
  Fixed by wrapping generation in `torch.inference_mode()`.
- Chain wait-loops using `while pgrep -f "run_diagnostic…"` matched their *own*
  command line → infinite loop. Fixed by waiting on a log `grep -q '[DONE]'` instead.
- Transient OOM from launching a job while a prior process was still releasing GPU
  memory — serialize / check `nvidia-smi` before launching on a box.
