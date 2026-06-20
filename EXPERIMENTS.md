# KnapSpec-R1 — Experiments & Results

Reward-adaptive draft-mode selection on top of KnapSpec. KnapSpec is already
adaptive (it re-optimizes its layer-skip set for TPT as context grows);
KnapSpec-R1 asks whether *learning* which draft mode to use under observed
acceptance/latency conditions beats KnapSpec's hardcoded defaults.

> **Bottom line (after Exp 1–7):** KnapSpec is mostly **under-tuned, not
> under-adaptive.** Both hardcoded knobs we probe have real slack over their
> defaults, capturable by one-line changes: **γ: 10→5** (+5–15%, static optimum at
> all contexts) and **optimize_interval: 64→256** (~+13%). A contextual **γ-bandit
> is NOT justified** (Exp 6). The **only** lever with a genuine context-dependent
> optimum — and thus the only foothold for a learned policy — is **re-optimization
> cadence** (optimize-once wins at short context, periodic re-opt at long context;
> Exp 5 vs Exp 7). See Conclusions.

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen3-4B` (L=36 layers → 2L=72 skippable sublayers), fp16 |
| Hardware | 2× NVIDIA H100 PCIe 80GB (parallel runs) |
| Stack | torch 2.7.0, transformers 4.57.3 |
| Decoding | greedy (temperature 0), lossless vs target |

**Candidate modes** (perturb the knobs KnapSpec computes-but-discards / hardcodes):

| mode | γ (draft len) | threshold (exit) | intent |
|---|---|---|---|
| A0_default | 10 | 0.70 | stock KnapSpec |
| A1_aggressive | 20 | 0.50 | long draft |
| A2_balanced | 12 | 0.70 | mildly longer |
| A3_conservative | 5 | 0.85 | short draft |
| A4_ar_fallback | 0 | — | no speculation |

**Methodology.** Two phases:
- **Gate** (`run_r1_collect.py`): run every mode under *reference-forcing* (all modes commit the identical AR token trajectory → lossless, no distribution shift, per-context counterfactuals). Yields the oracle ceiling. Per-round reward `accepted/total_latency` **excludes** KnapSpec's optimize() overhead.
- **Deployment eval** (`run_r1_eval.py`): trained policy vs baselines on **held-out** prompts, **end-to-end** tok/s (includes optimize overhead), paired bootstrap 95% CIs.

---

## Exp 1 — MMLU-Pro gate (oracle gap)

15 prompts × 512 tok. Metric: per-round `accepted/latency` (excludes optimize).

| mode | tok/s | vs A0 | mean acc α | acc/round |
|---|---|---|---|---|
| A0_default | 44.42 | 1.000× | 0.734 | 4.51 |
| A1_aggressive | 34.56 | 0.778× | 0.565 | 5.81 |
| A2_balanced | 44.26 | 0.996× | 0.715 | 4.55 |
| **A3_conservative** | **47.65** | **1.073×** | 0.831 | 3.58 |
| A4_ar_fallback | 42.28 | 0.952× | 0.000 | 1.00 |
| per-prompt oracle | 48.08 | 1.082× | | |
| context-binned oracle | 47.65 | 1.073× | | |

**Finding:** A3 (short draft) is the best static mode (+7.3%); the contextual
oracle ≈ best fixed mode → at short context the slack is **static, not contextual**.

---

## Exp 2 — AIME gate (oracle gap + context breakdown)

3 prompts × 2048 tok (long-context generation).

| mode | tok/s | vs A0 | mean acc α | acc/round |
|---|---|---|---|---|
| A0_default | 51.51 | 1.000× | 0.840 | 5.41 |
| A1_aggressive | 47.02 | 0.913× | 0.747 | 8.31 |
| A2_balanced | 50.60 | 0.982× | 0.793 | 5.22 |
| **A3_conservative** | **53.14** | **1.032×** | 0.838 | 3.56 |
| A4_ar_fallback | 42.66 | 0.828× | 0.000 | 1.00 |
| context-binned oracle | 53.39 | 1.036× | | |

**Best mode by context-length bin** — *appears* to grow with context
(⚠️ **SUPERSEDED by Exp 6**: this trend was undersampled noise — see below):

| context | A0 | A1 | A2 | A3 | winner |
|---|---|---|---|---|---|
| 0–511 | 43.8 | 40.6 | 46.1 | **48.9** | A3 (γ5) |
| 512–1023 | 51.9 | 44.7 | 50.9 | **52.0** | A3 |
| 1024–1535 | 54.4 | 50.7 | 50.4 | **55.1** | A3 |
| 1536–2047 | **61.0** | 60.3 | 58.3 | 59.7 | A0 (γ10) |
| 2048–2559* | 65.5 | **70.7** | 62.9 | 63.7 | A1 (γ20) |

*2048+ bin = 160 rows from 1 prompt (undersampled). Verify latency is constant
(~23 ms); draft latency scales with γ → short γ wins when verify is cheap (short
ctx), long γ wins when verify is expensive (long ctx). **Contextual structure
exists**, but net gain is small because most token-mass sits where A3≈A0.

> ⚠️ **Update (Exp 6):** the long-context part of this trend did **not** survive
> proper sampling. With 3 well-sampled prompts at 8K, A3 (γ=5) wins at *every*
> context bin and A1 (γ=20) is always worst. The "γ grows with context" signal
> here came from a single undersampled bin (160 rows, 1 prompt). Treat Exp 2's
> per-bin winners ≥1536 as noise; the γ optimum is static (A3).

---

## Exp 3 — Held-out deployment eval, MMLU (end-to-end)

8 held-out prompts (idx 15–22) × 512 tok. Policy trained on Exp 1+2 gate logs.

| policy | tok/s | speedup vs A0 |
|---|---|---|
| A0 | 36.53 | 1.000× |
| A3_fixed | 38.75 | 1.062× |
| **bandit** | **39.10** | **1.072×** |

Deviation rate 100% (bandit never chose A0). *(CI computation was buggy in this
run — fixed in Exp 4.)* Bandit ≈ fixed-A3.

---

## Exp 4 — Held-out deployment eval, AIME (end-to-end, bootstrap CI)

5 held-out prompts (idx 3–7) × 2048 tok.

| policy | tok/s | speedup vs A0 | 95% CI |
|---|---|---|---|
| A0 | 39.87 | 1.000× | — |
| **A3_fixed** | 41.86 | **1.050×** | [1.032, 1.066] |
| bandit | 41.73 | 1.047× | [1.025, 1.061] |

Deviation rate 80.9%. **Finding:** the bandit **beats A0 significantly** (CI > 1.0)
but **ties fixed-A3** (overlapping CIs, point estimate slightly behind) → the
contextual switching adds nothing measurable at ≤2048, because the long-γ region
is too small a tail of the trajectory. The win is the static γ retune.

*Note:* a few prompts flagged `!LOSSY` vs the AR reference on **all** policies
(incl. A0) — fp16 nondeterminism between AR's plain forward and KnapSpec's verify
forward, not a per-mode bug (KnapSpec output = target greedy by construction).

---

## Exp 5 — `optimize_interval` sweep (the bigger lever)

4 held-out AIME prompts (idx 11–14) × 2048 tok, γ=10. End-to-end tok/s.
KnapSpec's DP re-optimizes every `optimize_interval` steps (default 64).

| interval | tok/s | vs 64 | 95% CI | optimize overhead |
|---|---|---|---|---|
| 16 | 26.0 | 0.651× | [0.605, 0.694] | 47.9% |
| 32 | 34.0 | 0.850× | [0.824, 0.886] | 33.3% |
| 64 (default) | 40.0 | 1.000× | — | 20.1% |
| 128 | 42.5 | 1.064× | [1.027, 1.108] | 13.1% |
| 256 | 45.1 | 1.128× | [1.080, 1.170] | 6.2% |
| **never (optimize once)** | **46.0** | **1.151×** | [1.115, 1.195] | 6.2% |

**Finding:** the default cadence burns **20% of wall-clock** on re-optimization,
and that cost **isn't repaid** — optimizing once and freezing the skip-set is
**+15.1%** (significant), monotonically better as you re-optimize less. **Bigger
win than γ.** Optimum is again static (at ≤2048 context).

---

## Exp 6 — Long-context γ gate (8K)

AIME, thinking enabled, 8192 tok, modes A0/A1/A3, 3 prompts (idx 8–10). Reaches
true long context (refs of 8192/5634/8192 tok). Per-bin throughput (tok/s):

| context | A0 (γ10) | A1 (γ20) | A3 (γ5) | A3 vs bin-A0 |
|---|---|---|---|---|
| 0–1023 | 40.2 | 26.3 | **44.7** | +11% |
| 1024–2047 | 41.2 | 29.9 | **47.2** | +15% |
| 2048–3071 | 44.1 | 27.6 | **47.2** | +7% |
| 3072–4095 | 41.8 | 29.1 | **44.5** | +6% |
| 4096–5119 | 35.8 | 22.4 | **39.8** | +11% |
| 5120–6143 | 32.7 | 25.2 | **35.7** | +9% |
| 6144–7167 | 29.6 | 20.1 | **30.8** | +4% |
| 7168–8191 | 27.9 | 22.0 | **30.2** | +8% |
| 8192+ | 28.7 | 19.6 | **30.1** | +5% |

means: A0 tps=36.4 acc=0.711 draft=108ms · A1 tps=25.2 acc=0.515 draft=261ms · **A3 tps=39.7 acc=0.803 draft=63ms**

**Finding:** **A3 (short γ) wins at EVERY context length**; A1 (long γ) is always
worst (acc collapses to 0.515). This **overturns Exp 2's "optimal γ grows with
context"** — that was undersampled noise (160 rows, 1 prompt). Properly sampled,
the **γ optimum is static (A3)** → the γ-bandit is **not justified**.

---

## Exp 7 — Long-context `optimize_interval` sweep (8K)

AIME, thinking enabled, 8192 tok, intervals 64/256/never, 3 prompts (idx 15–17).

| interval | tok/s | vs 64 | 95% CI | overhead |
|---|---|---|---|---|
| 64 | 31.1 | 1.000× | — | 14.6% |
| **256** | 35.2 | **1.132×** | [1.085, 1.162] | 4.7% |
| never | 34.7 | 1.121× | [0.953, 1.215] | 0.8% |

per-prompt `never`: 31.8 / 34.6 / 37.6 (volatile — worst on P0).

**Finding:** at 8K, **256 (periodic re-opt) wins significantly**, and **"never"
becomes volatile** (CI spans 1.0). Contrast with Exp 5 (2K) where "never" won.
→ **The optimal interval IS context-dependent**: optimize-once is best at short
context, periodic re-opt is needed at long context (the skip-set goes stale).
This is the **only lever where adaptivity has a real foothold.** Robust static
compromise: **interval=256** (+13% at both 2K and 8K).

---

## Exp 8 — Combined static fix (end-to-end, held-out)

4 held-out AIME prompts (idx 18–21) × 2048 tok. Tests whether the γ and interval
fixes stack, measured **end-to-end** (includes optimize overhead).

| config | γ / interval | tok/s | vs A0 | 95% CI |
|---|---|---|---|---|
| A0_default | 10 / 64 | 41.02 | 1.000× | — |
| gamma_only | 5 / 64 | 40.68 | **0.992×** | [0.985, 0.998] |
| interval_only | 10 / 256 | 44.90 | 1.096× | [1.063, 1.128] |
| **combined** | 5 / 256 | **45.80** | **1.117×** | [1.101, 1.145] |

**Finding (corrects Exps 1–4):** measured **end-to-end**, **γ=5 alone gives nothing**
(0.992×) — shorter drafts produce more rounds → more `optimize()` calls at
interval=64 → the overhead cancels γ's benefit. The gate (Exps 1–2) and reference-
forced evals overstated γ because their per-round reward **excluded optimize
overhead**. The dominant lever is **interval=256 (+9.6%)**; γ=5 adds only **+2%**,
and *only after* the interval is fixed. **Combined static fix = +11.7%** (significant).

> **Methodological lesson:** the gate's optimize-excluding metric is fine for the
> *oracle/ceiling* question but biases *which knob* looks valuable. End-to-end
> timing is what decides deployment.

---

## Exp 9 — Drift-triggered re-optimization vs static interval (8K)

3 held-out AIME prompts (idx 22–24), thinking, 8192 tok, all γ=5. Tests the last
adaptivity foothold: re-optimize only when acceptance decays vs a fresh post-opt
baseline (`drift_acc_drop=0.08`), vs fixed cadences. Baseline = static interval 256.

| config | tok/s | vs static-256 | 95% CI | avg #re-opts |
|---|---|---|---|---|
| **static_256** | 40.82 | 1.000× | — | 6.7 |
| static_never | 38.40 | 0.947× | [0.806, 1.031] | 1.0 |
| **drift** | 34.68 | **0.861×** | [0.659, 0.970] | 21.3 |

**Finding:** the drift policy **loses significantly** (CI upper bound < 1.0). It
**over-triggers** (21 vs ~7 re-opts; one prompt fired 42), paying DP overhead that
isn't repaid → **14% slower** than a fixed interval=256. Root cause: re-optimization
is expensive, so the throughput optimum is a *sparse fixed cadence*; any
state-triggered policy that re-optimizes more loses, and triggering adaptively
reliably over-fires. **No adaptive policy beats the static retune.**

---

## Exp 10 — Generalization to Qwen3-8B (interval sweep)

Does the retune transfer to a larger model? Qwen3-8B (also 36 layers, wider).
End-to-end tok/s, held-out AIME.

**@ 2K (4 prompts, idx 11–14):**

| interval | tok/s | vs 64 | 95% CI | overhead |
|---|---|---|---|---|
| 64 (default) | 39.4 | 1.000× | — | 15.4% |
| 128 | 44.6 | 1.145× | [1.044, 1.274] | 9.7% |
| 256 | 44.7 | 1.147× | [1.070, 1.273] | 7.1% |
| 512 | 45.8 | 1.178× | [1.084, 1.324] | 5.2% |
| **never** | **46.2** | **1.185×** | [1.111, 1.321] | 4.4% |

**@ 8K** (thinking; P0 preliminary): 64=28.8, 256=32.8, never=32.5 — same shape as 4B.

**Finding:** the retune **transfers to 8B and the win is slightly larger** (+18.5%
from a sparse interval vs +15% on 4B, significant). Identical shape: default 64 is
worst, sparse wins at short context, 256 at long context. **The larger model does
NOT revive adaptivity** — consistent with the cost structure being architectural
(re-opt expensive → sparse fixed cadence optimal), not scale-dependent.

---

## Exp 11 — RL on KnapSpec's top-k DP frontier

The strongest, most-favorable shot at a learned policy: instead of γ/threshold
presets, **rerank KnapSpec's own DP candidate skip-sets**. Policy-gradient
(REINFORCE + EMA baseline), 9-weight linear policy over candidate features, trained
on **realized window throughput** (`run_topk_rl.py`, `knapspec_r1/topk_rl.py`).
15 train / 6 held-out AIME-2048 prompts, 3 epochs, γ=10, interval=64. This setup is
the best case for adaptivity: targets KnapSpec's *core* selection, decisions only at
replan time (~zero added overhead), and the per-candidate reward is unbiased (DP cost
is candidate-independent).

| cadence | policy | tok/s | vs proxy-top1 | 95% CI |
|---|---|---|---|---|
| interval=64 | proxy_top1 | 43.66 | 1.000× | — |
| interval=64 | **rl_topk** | 42.85 | **0.982×** | [0.963, 0.997] |
| interval=256 | rl_topk | 24.21 | **0.985×** | [0.933, 1.039] |

deviation 100% · per-prompt (int64): −1.4, −6.2, −2.0, −0.1, +0.7, −1.9%. **RL loses
at both re-plan cadences** (−1.8% significant @64; −1.5% @256). The policy
*confidently* learned to deviate

**Finding:** even real-reward RL, at the most favorable spot, is **significantly
worse** than the proxy (CI upper bound < 1.0). The policy *confidently* learned to
deviate (down-weighted `is_proxy_top1` to ≈−1.2, up-weighted `cos_avg`) but its
deviations lose.

**Mechanism (why the proxy is unbeatable here):**
- KnapSpec's TPT proxy is a *calibrated estimator of throughput itself*
  (acceptance estimate × profiled latency). Beating it means out-predicting a good
  model of the reward at decision time.
- The frontier candidates are **near-tied** in expected throughput; realized
  per-window throughput is **noise-dominated** (±10–20%, driven by which tokens
  happen to be accepted). SNR for ranking near-ties with ~1 sample/state is hopeless.
- The offline "oracle headroom" (top-1 never the realized-best, ~+14%) is the
  **winner's curse** — max over k noisy measurements is upward-biased; it's defined
  in hindsight and **does not transfer**.
- A copy-the-proxy policy would *tie*; a learner *deviates* toward noise-winners and
  adds variance → it loses.

**Implication:** you beat a calibrated heuristic on its **systematic waste** (the
re-optimization cadence — Exp 5/7/10), not on its **near-optimal stochastic
decisions** (candidate selection). Selection is noise; cadence is structure.

---

## Exp 12 — Auto-tuner (deliverable)

`autotune.py`: given only a model name, pick its best `(gamma, optimize_interval)`.
Design follows the central finding — the optimum is a *static* config whose reward is
*aggregate* throughput (a stable signal), so the right tool is a fast sweep, **not**
an RL policy over the noisy per-decision signal.

Pipeline: profile the model (one pass → latency coeffs + arch features: L, hidden,
heads/kv-heads, attn/mlp ratio) → micro-sweep the `(gamma, interval)` grid on 3 short
probe prompts → pick best end-to-end tok/s → record to a knowledge base
(`bench_out/autotune_kb.json`). A predict-without-sweep path (k-NN over model
features) **auto-activates once the KB has ≥6 models**; until then it micro-sweeps
(~90 s).

**Validation on Qwen3-4B** (3 probe prompts × 512 tok) — it re-derived the hand-found
retune automatically:

| config | tok/s |
|---|---|
| **γ=5, interval=256** (picked) | **42.74** |
| γ=5, interval=never | 42.23 |
| γ=10, interval=256 | 41.93 |
| γ=10, interval=never | 41.88 |
| γ=10, interval=64 (stock) | 37.24 |

→ **recommended γ=5 / interval=256, +14.8% vs stock**, no manual analysis.

**Honest status:** the profile+sweep+record path works and is the deliverable. The
*learned predictor* is scaffolded and seeded (KB = 1 model) but **not yet predictive**
— it needs ~6 diverse models tuned to populate the feature→config k-NN. So today it's
a self-calibrating sweeper that grows into a meta-learner.

---

## Running tally (speedup vs KnapSpec default A0)

| lever | best static setting | speedup (end-to-end) | optimum type |
|---|---|---|---|
| draft length γ (alone) | γ=5 | **~0%** (0.992×, Exp 8) | gate-only artifact |
| optimize_interval | 256 | **+9.6%** (Exp 8) | static (robust across context) |
| combined (γ=5 + int 256) | — | **+11.7%** (Exp 8) | static |
| contextual γ-bandit | learned | ≈ fixed (no gain) | dead (Exp 4, 6) |
| drift re-optimization | triggered | **−14%** (0.861×, Exp 9) | dead (over-triggers) |
| RL on top-k frontier | learned (REINFORCE) | **−1.8%** (0.982×, Exp 11) | dead (winner's curse) |

## Conclusions

1. **KnapSpec is under-tuned, not under-adaptive.** Measured end-to-end, the
   deployable win is **optimize_interval: 64→256 (+9.6%)**, with **γ: 10→5** adding
   ~+2% *on top of* the interval fix (nothing on its own). **Combined = +11.7%**,
   one-line changes, no learning.
2. **γ's standalone value was a measurement artifact** — the gate's per-round metric
   excluded optimize overhead, which γ=5 increases (more rounds). End-to-end it nets
   to zero at the default interval (Exp 8).
3. **The contextual γ-bandit is dead** (Exp 4 ties fixed; Exp 6 shows γ optimum is
   static across all contexts).
4. **Adaptivity is conclusively not justified — including real RL.** The
   drift-triggered re-optimization policy loses by 14% (Exp 9), and **RL on
   KnapSpec's own top-k frontier** — the strongest, most-favorable test (core
   selection, zero added overhead, unbiased reward, policy-gradient on realized
   throughput) — **loses by 1.8%, significantly** (Exp 11). The proxy is a
   calibrated throughput estimator over near-tied, noise-dominated candidates;
   the offline "oracle headroom" is winner's-curse and doesn't transfer. You beat
   this heuristic on **systematic waste** (cadence), not on its **stochastic
   near-optimal decisions** (selection).

## Final recommendation

**Retune KnapSpec's hardcoded defaults — no learning, no bandit, no RL:**
- `optimize_interval`: **64 → 256** (the dominant win, +9.6%, robust across context)
- `gamma`: **10 → 5** (adds ~+2% once the interval is fixed)
- **Combined ≈ +11.7%** end-to-end on Qwen3-4B (significant).

The KnapSpec-R1 hypothesis (a learned policy beats KnapSpec's static choices) is
**not supported** on Qwen3-4B **or Qwen3-8B**: every knob has a static optimum, and
the one genuinely context-dependent knob (re-opt cadence) still favors a fixed
sparse setting because adaptive triggering costs more than it saves. The retune
**generalizes to 8B** (Exp 10 — even larger win, +18.5%), confirming it's not a
4B-specific artifact. Remaining caveats: only AIME/MMLU (generation tasks, not
long-*input* summarization), greedy decoding, and small N (3–8 prompts; CIs are
bootstrap over few prompts).
