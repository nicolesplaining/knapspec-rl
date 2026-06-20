# diagnostic.py
# RerankDiagnosticGenerator: drives real KnapSpec decoding, and at every
# re-plan (the step where Knapspec.optimize fires) forks the decoding state and
# measures the REAL throughput of each top-k candidate config.
#
# It reuses the parent's single_step_speculation verbatim, so the accumulate ->
# optimize path is identical to production. The only addition is the
# fork-and-measure block in the overridden generate() loop.

import statistics
from typing import List, Optional

import torch

from self_speculation_strategy.knapspec_generator import KnapspecGenerator
from self_speculation_strategy.knapspec import Knapspec

from .rollout import clone_kv, rollout_throughput

# Must match the constants inside single_step_speculation.
_ACCUMULATE_STEPS = 5


class RerankDiagnosticGenerator(KnapspecGenerator):
    def __init__(self, *args, horizon: int = 48, repeats: int = 3, max_windows: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.horizon = int(horizon)
        self.repeats = int(repeats)
        self.max_windows = max_windows
        self.window_records: List[dict] = []
        self._pending_candidates: Optional[list] = None

    def _capture(self, candidates):
        # Invoked from inside Knapspec.optimize via the candidate_callback hook.
        self._pending_candidates = candidates

    @torch.inference_mode()
    def _measure_window(self, candidates, input_ids, output_ids, past_kv, eos_ids):
        """Fork the current decoding state and measure real tok/s for every
        candidate config, `repeats` times each."""
        ctx_len = past_kv[0][0].shape[2]
        per_candidate = []
        for c in candidates:
            samples = []
            tok_samples = []
            for _ in range(self.repeats):
                fork_kv = clone_kv(past_kv)
                fork_input = input_ids.clone()
                tps, committed, elapsed = rollout_throughput(
                    self.model,
                    c["skip_set"],
                    fork_input,
                    fork_kv,
                    gamma=int(c["pred_draft_len"]) if c["pred_draft_len"] > 0 else self.gamma,
                    threshold=self.threshold,
                    eos_ids=eos_ids,
                    horizon=self.horizon,
                )
                samples.append(tps)
                tok_samples.append(committed)
                del fork_kv
            mean_tps = statistics.mean(samples)
            std_tps = statistics.pstdev(samples) if len(samples) > 1 else 0.0
            per_candidate.append({
                **{k: c[k] for k in (
                    "skip_count", "n_attn_skip", "n_mlp_skip", "alpha", "cos_avg",
                    "pred_tpt", "pred_draft_len", "budget_bin", "is_proxy_top1",
                )},
                "real_tps_mean": mean_tps,
                "real_tps_std": std_tps,
                "real_tps_samples": samples,
                "committed_mean": statistics.mean(tok_samples),
            })

        record = {
            "window_id": self.step_count,
            "context_length": int(ctx_len),
            "generated_length": len(output_ids),
            "num_candidates": len(per_candidate),
            "horizon": self.horizon,
            "repeats": self.repeats,
            "candidates": per_candidate,
        }
        self.window_records.append(record)

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 1024, **_) -> List[dict]:
        # Fresh optimizer with the capture hook attached.
        self.knapspec_model = Knapspec(
            L=self.L, M=int(self.M), model=self.model,
            coefficients=self.coefficients, sim_threshold=self.sim_threshold,
        )
        self.knapspec_model.candidate_callback = self._capture
        self._pending_candidates = None
        self.window_records = []

        enc = self.env.tok(prompt, return_tensors="pt")
        input_ids_list = enc["input_ids"][0].tolist()
        input_ids = torch.tensor([input_ids_list], device=self.model.device)
        eos_ids: List[int] = [self.env.eos_id] if self.env.eos_id is not None else []

        self.step_count = 0
        self.total_accepted_length = 0
        self.total_draft_time = self.total_verify_time = self.total_optimization_time = 0.0
        output_ids: List[int] = []
        past_key_values = None

        fire_step = 1 + _ACCUMULATE_STEPS  # step_count % interval where optimize runs

        while len(output_ids) < max_new_tokens:
            num_spec = min(self.gamma, max_new_tokens - len(output_ids) - 1)
            prev = len(output_ids)
            (input_ids, output_ids, past_key_values, _, _) = self.single_step_speculation(
                input_ids=input_ids,
                input_ids_list=input_ids_list,
                output_ids=output_ids,
                num_speculations=num_spec,
                past_key_values=past_key_values,
                eos_token_ids=eos_ids,
                sample=False,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                reference_output_ids=None,
            )
            if len(output_ids) == prev:
                break

            # single_step_speculation read self.step_count BEFORE we increment it
            # (same convention as the parent generate). optimize() fired this round
            # iff that pre-increment value hit the trigger.
            optimize_fired = (
                (self.step_count % self.optimize_interval) == fire_step
                and self._pending_candidates is not None
            )
            self.step_count += 1

            if optimize_fired:
                self._measure_window(
                    self._pending_candidates, input_ids, output_ids, past_key_values, eos_ids
                )
                self._pending_candidates = None
                if self.max_windows and len(self.window_records) >= self.max_windows:
                    break

            stop = False
            for eid in eos_ids:
                if eid in output_ids:
                    stop = True
                    break
            if stop:
                break

        return self.window_records
