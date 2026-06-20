# KnapSpec reranking — diagnostic experiment

**Hypothesis.** KnapSpec's DP already produces a *set* of near-optimal draft
configurations (one per skip-budget bin) and picks the top-1 by a proxy metric
(TPT, the Tokens-per-Time objective). But the paper's own Figure 2 shows TPT
correlates with real throughput at only R²≈0.70 — so the proxy top-1 is **not
always** the fastest config in real wall-clock terms. If some top-k alternative
is reliably faster, a learned reranker over KnapSpec-approved candidates can win
*for free* (the candidates are already computed) and *safely* (speculative
decoding is exact, so config choice never changes the output).

This folder runs the **decisive diagnostic first**: does the headroom exist, is
it above the measurement-noise floor, and is the winner predictable? Only if all
three hold is it worth training a reranker.

## What it does

At every re-plan (the step where `Knapspec.optimize` fires), the diagnostic:
1. grabs the **full top-k candidate set** the DP produced (+ proxy features),
2. **forks** the live decoding state (clones the KV cache),
3. runs a fixed-token rollout for **each candidate**, `--repeats` times, measuring
   real accepted-tokens/sec,
4. records every candidate's mean/std tok/s alongside its proxy features.

`analyze.py` then reduces this to three numbers:

| # | Question | Kill criterion |
|---|----------|----------------|
| 1 HEADROOM | oracle (best real tok/s) vs proxy top-1 | gap < ~2% → candidates are near-ties, dead |
| 2 NOISE | does the oracle's lead clear the tok/s noise? | <20% of wins ≥2σ → chasing noise |
| 3 LEARNABILITY | is top-1 the oracle? do simple rules recover headroom? | only hindsight-oracle wins → not predictable |

## The one core change

The only edit outside this folder is an **inert, additive hook** in
`self_speculation_strategy/knapspec.py`: if `candidate_callback` is set on a
`Knapspec` instance, `optimize()` emits the full candidate list. It is `None` by
default and changes no decoding behavior — the deployed skip_set is still the
proxy argmax. Everything else lives here.

## Run

```bash
# GPU box (profiles latency coefficients automatically)
python -m knapspec_rerank.run_diagnostic \
    --model Qwen/Qwen3-8B --dataset aime24 --num-prompts 10 \
    --max-new-tokens 1024 --optimize-interval 64 \
    --gamma 8 --skip-budget 8 --sim-threshold 0.5 \
    --horizon 48 --repeats 3 \
    --out knapspec_rerank/out/diag_qwen3_8b_aime24.jsonl

python -m knapspec_rerank.analyze knapspec_rerank/out/diag_qwen3_8b_aime24.jsonl
```

Long-context is where TPT/throughput diverge most (attention dominates), so also
try `--dataset govreport/pg19/booksum` with a Llama-3 model — that's where the
headroom, if any, should be largest.

## Design notes / knobs

- **Each candidate is measured at its own proxy-optimal draft length**
  (`pred_draft_len` from the DP). That mirrors how KnapSpec would actually deploy
  it. To isolate the skip-set effect alone, fix gamma instead (easy tweak in
  `diagnostic._measure_window`).
- **`--repeats`/`--horizon`** trade runtime for a tighter noise estimate. If
  `analyze` reports "NOISY", raise them.
- **Candidate diversity is 1-D** here: the DP keeps one path per budget bin, so
  top-k differ by total skip count, not by attn/MLP *mix* at equal cost. If the
  diagnostic says "WEAK" only because candidates are near-ties, the next step is
  to widen the DP to a **beam** (top-b paths per cell) for qualitatively diverse
  candidates — then re-run this same diagnostic.
- **Forking cost.** One KV clone is held at a time (freed after each rollout). At
  16K context on a 70B model that clone is large; lower `--repeats` or
  `--max-windows-per-prompt` if memory is tight.

## Next step if "ALIVE"

Train a contextual reranker (learning-to-rank, since forking gives full-info
labels) mapping `(runtime features, per-candidate proxy features) → best
candidate`, and compare its realized tok/s against always-top-1 on held-out
prompts. Keep it as learning-to-rank unless you move to a large/beam candidate
space, where a bandit/GRPO formulation starts to earn its keep.
