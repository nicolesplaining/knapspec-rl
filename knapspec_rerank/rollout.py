# rollout.py
# Minimal, self-contained self-speculative decoding rollout used to MEASURE the
# real throughput of a fixed skip configuration from a forked decoding state.
#
# This mirrors the draft/verify/accept logic of
# KnapspecGenerator.single_step_speculation, but strips out all bookkeeping
# (hidden-state accumulation, optimize triggers, R1 logging) so that a rollout
# measures only the steady-state cost of decoding with a given skip_set.

import time
from typing import List, Optional, Tuple

import torch

from utils import (
    forward_draft_divided_multi,
    forward_verify_divided_multi,
    decode_next_token,
    crop_kv_cache,
)


def clone_kv(past_kv):
    """Deep-clone a legacy KV cache (tuple of (key, value) tensors) so a forked
    rollout can mutate/crop it without touching the caller's cache."""
    if past_kv is None:
        return None
    cloned = []
    for layer in past_kv:
        if layer is None:
            cloned.append(None)
        else:
            k, v = layer
            cloned.append((k.clone(), v.clone()))
    return tuple(cloned)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def minimal_spec_step(
    model,
    skip_set: List[int],
    input_ids: torch.Tensor,            # [1, 1] last committed token
    past_kv,                            # full legacy cache, length = current ctx
    gamma: int,
    threshold: float,
    eos_ids: List[int],
) -> Tuple[torch.Tensor, object, int, int, bool]:
    """One speculative step. Returns (next_input_ids, new_past_kv,
    num_committed_tokens, num_drafted, hit_eos)."""
    device = input_ids.device

    # --- Draft phase (skipped layers via skip_set) ---
    draft_input = input_ids.clone()
    draft_cache = past_kv
    draft_out: List[int] = []
    for _ in range(gamma):
        logits, draft_cache = forward_draft_divided_multi(
            model, draft_input, skip_set, draft_cache
        )
        nt, prob = decode_next_token(logits, token_idx=-1, sample=False)
        nid = int(nt.item())
        draft_out.append(nid)
        draft_input = torch.tensor([[nid]], device=device)
        if nid in eos_ids:
            break
        if prob[0, nt].item() < threshold:
            break

    # --- Verify phase (full model, single parallel pass) ---
    draft_tensor = torch.tensor([draft_out], device=device)
    prefill_ids = torch.cat([input_ids, draft_tensor], dim=-1)
    vlogits, past_kv = forward_verify_divided_multi(
        model, prefill_ids, past_kv, None, False
    )
    prompt_length = input_ids.shape[1]
    vlogits = vlogits[:, prompt_length - 1:, :]
    vtok, _ = decode_next_token(vlogits, sample=False)        # [1, T_d + 1]

    # --- Accept longest matching prefix + one correction/bonus token ---
    draft_1d = torch.tensor([draft_out], device=device)
    if vtok.shape[1] > draft_1d.shape[1]:
        vcmp = vtok[:, :-1]
    else:
        m = min(vtok.shape[1], draft_1d.shape[1])
        vcmp = vtok[:, :m]
        draft_1d = draft_1d[:, :m]
    matched = ((~(draft_1d == vcmp)).cumsum(dim=-1) < 1).sum().item()

    accepted = draft_out[:matched]
    if matched < vtok.shape[1]:
        accepted.append(int(vtok[0, matched].item()))

    hit_eos = any(e in accepted for e in eos_ids)
    if not accepted:
        return input_ids, past_kv, 0, len(draft_out), hit_eos

    # Crop full cache to the committed length and hand back the last token.
    base_len = past_kv[0][0].shape[2] - (1 + len(draft_out))   # ctx before this step
    new_len = base_len + len(accepted)
    past_kv = crop_kv_cache(past_kv, new_len)
    next_input = torch.tensor([[accepted[-1]]], device=device)
    return next_input, past_kv, len(accepted), len(draft_out), hit_eos


@torch.inference_mode()
def rollout_throughput(
    model,
    skip_set: List[int],
    input_ids: torch.Tensor,
    past_kv,
    gamma: int,
    threshold: float,
    eos_ids: List[int],
    horizon: int,
) -> Tuple[float, int, float]:
    """Run a fixed-token-budget rollout from a FORKED state with `skip_set` held
    constant. Returns (tokens_per_sec, committed_tokens, elapsed_seconds).

    The caller is responsible for forking (clone_kv) before calling, and for
    discarding the returned cache afterwards.
    """
    device = input_ids.device
    cur_input = input_ids.clone()
    cur_kv = past_kv
    committed = 0

    _sync(device)
    t0 = time.perf_counter()
    while committed < horizon:
        cur_input, cur_kv, n_acc, _, hit_eos = minimal_spec_step(
            model, skip_set, cur_input, cur_kv, gamma, threshold, eos_ids
        )
        if n_acc == 0 or hit_eos:
            committed += n_acc
            break
        committed += n_acc
    _sync(device)
    elapsed = time.perf_counter() - t0

    tps = (committed / elapsed) if elapsed > 0 else 0.0
    return tps, committed, elapsed
