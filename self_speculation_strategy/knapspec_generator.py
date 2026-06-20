# knapspec_generator.py
import json
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from utils import (
    Env,
    forward,
    forward_draft_divided_multi,
    forward_verify_divided_multi,
    crop_kv_cache,
    decode_next_token,
    GenerationResult,
)
from .knapspec import Knapspec

class KnapspecGenerator:
    def __init__(
        self,
        env: Env,
        gamma: int = 4,
        skip_budget_M: int = 8,
        optimize_interval: int = 64,
        coefficients: Optional[tuple] = None,
        sim_threshold: float = 0.5,
    ):
        self.env = env
        self.model = env.model
        self.gamma = int(gamma)
        self.optimize_interval = int(optimize_interval)
        self.coefficients = coefficients
        self.sim_threshold = float(sim_threshold)

        self.L = len(self.model.model.layers)
        self.M = int(skip_budget_M)
        self.step_count = 0
        self.threshold = 0.7
        
        # Timing statistics
        self.total_draft_time = 0.0
        self.total_verify_time = 0.0
        self.total_optimization_time = 0.0
        self.total_accepted_length = 0

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        sample: bool = False,
        reference_output_ids: Optional[List[int]] = None,
    ) -> GenerationResult:
        self.knapspec_model = Knapspec(L=self.L, M=int(self.M), model=self.model, coefficients=self.coefficients, sim_threshold=self.sim_threshold)
        # Optional learned reranker (inert unless attached): overrides the proxy
        # top-1 skip_set selection at each re-plan. Does not affect output.
        self.knapspec_model.candidate_selector = getattr(self, "candidate_selector", None)

        enc = self.env.tok(prompt, return_tensors="pt")
        input_ids_list = enc["input_ids"][0].tolist()
        input_ids = torch.tensor([input_ids_list], device=self.env.model.device)

        eos_token_ids: List[int] = []
        if self.env.eos_id is not None:
            eos_token_ids.append(self.env.eos_id)

        self.step_count = 0
        self.total_accepted_length = 0
        output_ids: List[int] = []
        past_key_values = None

        total_accepted = 0
        total_drafted = 0
        total_tokens = 0
        total_layers = 0
        
        # Reset timing statistics
        self.total_draft_time = 0.0
        self.total_verify_time = 0.0
        self.total_optimization_time = 0.0

        total_start_time = time.perf_counter()
        while len(output_ids) < max_new_tokens:
            # --- KnapSpec-R1 contextual mode selection (inert unless a
            # controller is attached). Picks gamma/threshold for THIS round
            # before num_speculations is computed from self.gamma. ---
            ctrl = getattr(self, "r1_controller", None)
            if ctrl is not None and past_key_values is not None:
                ctx_len = past_key_values[0][0].shape[2]
                hist = getattr(self, "_r1_hist", None)
                recent_acc = (sum(hist["acc"][-10:]) / len(hist["acc"][-10:])) if hist and hist["acc"] else 0.0
                mode = ctrl.select(context_length=ctx_len, recent_acc=recent_acc)
                self.gamma = int(mode.gamma)
                self.threshold = float(mode.threshold)

            num_speculations = min(self.gamma, max_new_tokens - len(output_ids) - 1)
            prev_len = len(output_ids)
            (
                input_ids,
                output_ids,
                past_key_values,
                number_of_matches,
                num_drafted,
            ) = self.single_step_speculation(
                input_ids=input_ids,
                input_ids_list=input_ids_list,
                output_ids=output_ids,
                num_speculations=num_speculations,
                past_key_values=past_key_values,
                eos_token_ids=eos_token_ids,
                sample=sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                reference_output_ids=reference_output_ids,
            )

            # Check for zero progress
            if len(output_ids) == prev_len:
                break

            total_accepted += number_of_matches
            total_drafted += num_drafted
            total_tokens += (number_of_matches + 1)  # accepted + correction/bonus
            skip_count = sum(self.knapspec_model.skip_set)
            total_layers += (2 * self.L - skip_count) * num_drafted + 2 * self.L
            self.step_count += 1

            # Stop if EOS appeared in committed output
            stop = False
            for eid in eos_token_ids:
                if eid in output_ids:
                    output_ids = output_ids[: output_ids.index(eid)]
                    stop = True
                    break
            if stop:
                break

        total_end_time = time.perf_counter()
        total_time = total_end_time - total_start_time

        text = self.env.tok.decode(output_ids, skip_special_tokens=True) if output_ids else ""
        acc_rate = (total_accepted / total_drafted) if total_drafted > 0 else None
        tpl = (total_tokens / total_layers) if total_layers > 0 else None
        avg_best_tpt = self.knapspec_model.sum_best_tpt / self.knapspec_model.optimize_count if self.knapspec_model.optimize_count > 0 else None
        if self.knapspec_model.optimize_count > 0:
            print("Average Skip_num", self.knapspec_model.total_skip / self.knapspec_model.optimize_count)

        # Print timing breakdown
        if self.total_draft_time + self.total_verify_time + self.total_optimization_time > 0:
            total_measured = self.total_draft_time + self.total_verify_time + self.total_optimization_time
            draft_pct = (self.total_draft_time / total_measured) * 100
            verify_pct = (self.total_verify_time / total_measured) * 100
            opt_pct = (self.total_optimization_time / total_measured) * 100
            
            print(f"[TIMING] Draft: {self.total_draft_time:.3f}s ({draft_pct:.1f}%)")
            print(f"[TIMING] Verify: {self.total_verify_time:.3f}s ({verify_pct:.1f}%)")
            print(f"[TIMING] Optimization: {self.total_optimization_time:.3f}s ({opt_pct:.1f}%)")
            print(f"[TIMING] D+V+O measured: {total_measured:.3f}s / Total: {total_time:.3f}s")

        return GenerationResult(
            text=text,
            num_output_tokens=len(output_ids),
            output_ids=output_ids,
            acceptance_rate=acc_rate,
            tokens_per_layer=tpl,
            draft_time=self.total_draft_time,
            verify_time=self.total_verify_time,
            optimization_time=self.total_optimization_time,
            total_time=total_time,
            total_accepted_length=self.total_accepted_length,
            total_steps=self.step_count,
            avg_best_tpt=avg_best_tpt
        )

    def _drift_gate(self, accumulate_steps, past_key_values):
        """Exp #2: drift-triggered re-optimization. Instead of a fixed cadence,
        re-optimize the skip-set only when acceptance has decayed since the last
        optimization (i.e. the skip-set has gone stale). Bootstraps with one
        initial optimization on the default early schedule. Inert unless
        self.drift_reopt is set. Returns (accumulate_phase, optimization_phase)."""
        st = getattr(self, "_drift_state", None)
        if st is None:
            st = self._drift_state = {"did_first": False, "accum_left": 0,
                                      "base_acc": None, "rounds_since_opt": 0}
        # bootstrap: one initial optimization on the default early schedule
        if not st["did_first"]:
            return (1 < self.step_count <= 1 + accumulate_steps), (self.step_count == 1 + accumulate_steps)
        # mid-accumulation toward a triggered re-optimization
        if st["accum_left"] > 0:
            st["accum_left"] -= 1
            return True, (st["accum_left"] == 0)
        # stable: monitor acceptance drift vs the fresh post-opt baseline
        st["rounds_since_opt"] += 1
        hist = getattr(self, "_drift_acc_hist", [])
        recent = (sum(hist[-8:]) / len(hist[-8:])) if len(hist) >= 3 else 1.0
        if st["base_acc"] is None:
            if st["rounds_since_opt"] >= 4 and len(hist) >= 4:
                st["base_acc"] = recent  # capture fresh acceptance after re-opt
            return False, False
        if recent < st["base_acc"] - getattr(self, "drift_acc_drop", 0.08):
            st["accum_left"] = accumulate_steps  # start accumulating; optimize when it hits 0
            return True, False
        return False, False

    def single_step_speculation(
        self,
        input_ids: torch.Tensor,
        input_ids_list: List[int],
        output_ids: List[int],
        num_speculations: int,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
        eos_token_ids: List[int],
        sample: bool = False,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
        reference_output_ids: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, List[int], Optional[List[Tuple[torch.Tensor, torch.Tensor]]], int, int]:
        draft_input_ids = input_ids.clone()
        draft_output_ids: List[int] = []
        draft_cache = past_key_values

        if self.step_count == 0:
            logits, past_key_values = forward(
                self.model,
                input_ids,
                past_key_values,
            )
            next_token, probabilities = decode_next_token(
                logits,
                token_idx = -1,
                sample=sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            next_token_id = int(next_token.item() if isinstance(next_token, torch.Tensor) else next_token)
            
            output_ids.append(next_token_id)
            input_ids = torch.tensor([[next_token_id]], device=input_ids.device)
            self.knapspec_model.is_prefill_stage = False
            return (
                input_ids,
                output_ids,
                past_key_values,
                0,
                0,
            )

        # --- KnapSpec-R1 per-round instrumentation (inert unless r1_log is set) ---
        r1_on = getattr(self, "r1_log", None) is not None
        if r1_on:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            r1_round_start = time.perf_counter()
            r1_ctx_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
            if not hasattr(self, "_r1_hist"):
                self._r1_hist = {"acc": [], "rew": [], "rej_streak": 0}
            hist = self._r1_hist
            K = 10
            recent_acc = (sum(hist["acc"][-K:]) / len(hist["acc"][-K:])) if hist["acc"] else 0.0
            recent_tps = (sum(hist["rew"][-K:]) / len(hist["rew"][-K:])) if hist["rew"] else 0.0
            recent_rej_streak = hist["rej_streak"]

        # accumulate_steps = 10
        accumulate_steps = 5
        if getattr(self, "drift_reopt", False):
            accumulate_phase, optimization_phase = self._drift_gate(accumulate_steps, past_key_values)
        else:
            accumulate_phase = (1 < (self.step_count % self.optimize_interval) <= (1 + accumulate_steps))
            optimization_phase = ((self.step_count % self.optimize_interval) == (1 + accumulate_steps))

        # Draft phase
        draft_start = time.perf_counter()
        for i in range(num_speculations):
            next_logits, draft_cache = forward_draft_divided_multi(
                self.model,
                draft_input_ids,
                self.knapspec_model.skip_set,
                draft_cache,
            )
            next_token, next_prob = decode_next_token(
                next_logits,
                token_idx = -1,
                sample=sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            next_id = int(next_token.item() if isinstance(next_token, torch.Tensor) else next_token)
            draft_output_ids.append(next_id)
            draft_input_ids = torch.tensor([[next_id]], device=draft_input_ids.device)
            if next_id in eos_token_ids:
                break

            draft_token_confidence_score = next_prob[0, next_token].item()
            if (not self.knapspec_model.is_prefill_stage) and draft_token_confidence_score < self.threshold:
                break

        draft_end = time.perf_counter()
        self.total_draft_time += (draft_end - draft_start)

        # Verify phase
        verify_start = time.perf_counter()
        
        # Prepare tokens for verification
        draft_tensor = torch.tensor(draft_output_ids).unsqueeze(0).to(input_ids)
        prefill_token_ids = torch.cat([input_ids, draft_tensor], dim=-1)
        
        # Run verification forward pass (always needed for state updates)
        verification_logits, past_key_values = forward_verify_divided_multi(
            self.model, prefill_token_ids, past_key_values, self.knapspec_model, accumulate_phase
        )

        # Determine verified tokens
        if reference_output_ids is not None:
             # Use reference to get ground truth tokens
            current_idx = len(output_ids)
            verified_tokens_list = []
            
            check_len = len(draft_output_ids) + 1
            for i in range(check_len):
                if current_idx + i < len(reference_output_ids):
                    verified_tokens_list.append(reference_output_ids[current_idx + i])
                else:
                    break
            
            verified_tokens = torch.tensor([verified_tokens_list], device=prefill_token_ids.device)

        else:
            # Standard decoding from logits
            # Get logits for the drafted positions + one extra token
            prompt_length = input_ids.shape[1]  # Original input length
            verification_logits = verification_logits[:, prompt_length - 1:, :]  # [1, T_d + 1, V]

            # Decode verified tokens from the verification logits
            verified_tokens, verified_probabilities = decode_next_token(
                logits=verification_logits,
                sample=sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p
            )
        
        verified_tokens = verified_tokens.to(input_ids.device)

        # Compare draft vs verified
        draft_tensor_1d = torch.tensor(draft_output_ids, device=self.model.device).unsqueeze(0)  # [1, T_d]
        
        # Handle potential shape mismatch (e.g. at the end of teacher forcing sequence)
        if verified_tokens.shape[1] > draft_tensor_1d.shape[1]:
            verified_comparison = verified_tokens[:, :-1]
        else:
            min_len = min(verified_tokens.shape[1], draft_tensor_1d.shape[1])
            verified_comparison = verified_tokens[:, :min_len]
            draft_tensor_1d = draft_tensor_1d[:, :min_len]
        
        verified = draft_tensor_1d == verified_comparison

        # Count number of matches (consecutive from the beginning)
        if not sample:
            number_of_matches = ((~verified).cumsum(dim=-1) < 1).sum().item()
        else:
            number_of_matches = 0
            for i in range(draft_tensor_1d.numel()):
                if bool(verified[0, i].item()):
                    number_of_matches += 1
                else:
                    break

        accepted_tokens = draft_output_ids[:number_of_matches]  # Matched draft tokens

        # Get the additional token (next token after matches) if available
        if number_of_matches < verified_tokens.shape[1]:
            additional_token = int(verified_tokens[0, number_of_matches].item())
            accepted_tokens.append(additional_token)

        if not accepted_tokens:
             return (
                 input_ids,
                 output_ids,
                 past_key_values,
                 number_of_matches,
                 len(draft_output_ids),
            )

        # State update
        new_token_id = accepted_tokens[-1]
        input_ids = torch.tensor([[new_token_id]], device=input_ids.device)
        output_ids.extend(accepted_tokens)

        # Crop cache to match the verified length
        new_len = len(input_ids_list) + len(output_ids) - 1
        past_key_values = crop_kv_cache(past_key_values, new_len)
        
        verify_end = time.perf_counter()
        self.total_verify_time += (verify_end - verify_start)
        self.total_accepted_length += len(accepted_tokens)

        # --- KnapSpec-R1 per-round logging ---
        if r1_on:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            round_total = time.perf_counter() - r1_round_start
            draft_dt = draft_end - draft_start
            verify_dt = verify_end - verify_start
            n_drafted = len(draft_output_ids)
            n_accepted = len(accepted_tokens)
            n_rejected = max(0, n_drafted - number_of_matches)
            acc_rate = (number_of_matches / n_drafted) if n_drafted > 0 else 0.0
            reward = (n_accepted / round_total) if round_total > 0 else 0.0
            meta = getattr(self, "r1_meta", {}) or {}
            row = {
                "prompt_id": meta.get("prompt_id"),
                "mode": meta.get("mode"),
                "knapspec_default_mode": meta.get("default_mode"),
                "window_id": self.step_count,
                # pre-decision context features
                "context_length": int(r1_ctx_len),
                "generated_length": len(output_ids),
                "recent_acceptance_rate": round(recent_acc, 4),
                "recent_tokens_per_second": round(recent_tps, 3),
                "recent_rejection_streak": recent_rej_streak,
                # action
                "draft_length": int(self.gamma),
                "exit_threshold": float(self.threshold),
                # outcome
                "num_drafted_tokens": n_drafted,
                "num_accepted_tokens": n_accepted,
                "num_rejected_tokens": n_rejected,
                "acceptance_rate": round(acc_rate, 4),
                "draft_latency": round(draft_dt, 6),
                "verify_latency": round(verify_dt, 6),
                "total_latency": round(round_total, 6),
                "accepted_tokens_per_second": round(reward, 3),
                "reward": round(reward, 3),
            }
            with open(self.r1_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            # update rolling history (post-decision)
            self._r1_hist["acc"].append(acc_rate)
            self._r1_hist["rew"].append(reward)
            self._r1_hist["rej_streak"] = (recent_rej_streak + 1) if n_rejected > 0 else 0


        if accumulate_phase:
            for i in range(2*self.L+1):
                hidden = self.knapspec_model.cached_hidden_states[i][-1]
                cropped = hidden[:, :number_of_matches + 1, :].clone()
                self.knapspec_model.cached_hidden_states[i][-1] = cropped

        # Drift bookkeeping: track per-round acceptance for the drift trigger
        if getattr(self, "drift_reopt", False):
            nd = len(draft_output_ids)
            if not hasattr(self, "_drift_acc_hist"):
                self._drift_acc_hist = []
            self._drift_acc_hist.append((number_of_matches / nd) if nd > 0 else 1.0)

        # Optimization phase with timing
        if optimization_phase:
            opt_start = time.perf_counter()
            self.knapspec_model.optimize(past_key_values=past_key_values)
            opt_end = time.perf_counter()
            self.total_optimization_time += (opt_end - opt_start)
            if getattr(self, "drift_reopt", False) and hasattr(self, "_drift_state"):
                self._drift_state["did_first"] = True
                self._drift_state["base_acc"] = None  # recapture fresh baseline
                self._drift_state["rounds_since_opt"] = 0

        # --- KnapSpec-R1 top-k RL: per-round token count for window reward.
        # Inert unless an on_round callback is attached. (The replan-time reward/
        # update is handled in the candidate_selector via wall-clock at each call.)
        if getattr(self, "on_round", None) is not None:
            self.on_round(len(accepted_tokens))

        return (
            input_ids,
            output_ids,
            past_key_values,
            number_of_matches,
            len(draft_output_ids),
        )
