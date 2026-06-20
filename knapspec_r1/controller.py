# knapspec_r1/controller.py
"""Contextual mode-selection policy for KnapSpec-R1.

The gate showed the dominant signal is context length: the throughput-optimal
draft mode shifts from short-gamma (A3) at short context toward longer-gamma
(A0/A1) as context grows. So the v0 policy is a context-binned argmax over the
candidate modes, trained directly from the gate logs (we already have per-mode
reward at aligned contexts thanks to reference-forced collection).

This is a contextual policy (maps a runtime feature -> action); it is "the
bandit" in deployable form. An online LinUCB variant can replace BinnedPolicy
later without touching the generator hook.
"""
import json
from collections import defaultdict

from .modes import get_candidate_modes, DEFAULT_MODE_NAME


def _tps(rows):
    a = sum(r["num_accepted_tokens"] for r in rows)
    l = sum(r["total_latency"] for r in rows)
    return a / l if l else 0.0


def train_binned_policy(log_paths, bin_width=256, min_rows=30, out_path=None):
    """Read gate JSONL logs -> {context_bin: best_mode_name}. Bins with too few
    samples fall back to the default mode (so we never act on noise)."""
    rows = []
    for p in log_paths:
        rows += [json.loads(l) for l in open(p) if l.strip()]
    by_bin = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_bin[r["context_length"] // bin_width][r["mode"]].append(r)

    table = {}
    for b, mode_rows in by_bin.items():
        total = sum(len(v) for v in mode_rows.values())
        if total < min_rows:
            table[b] = DEFAULT_MODE_NAME
            continue
        table[b] = max(mode_rows, key=lambda m: _tps(mode_rows[m]))

    policy = {"bin_width": bin_width, "default": DEFAULT_MODE_NAME,
              "table": {str(k): v for k, v in sorted(table.items())}}
    if out_path:
        json.dump(policy, open(out_path, "w"), indent=2)
    return policy


class ModeController:
    """Selects a DraftMode per decision point.

    mode='bandit'  -> use a trained binned policy (context -> mode)
    mode='fixed'   -> always one mode (e.g. A0 baseline or A3 fixed)
    mode='oracle'  -> use an oracle table {bin: mode} computed in hindsight
    """

    def __init__(self, kind="bandit", policy=None, fixed_name=None,
                 default_gamma=10, default_threshold=0.7):
        self.kind = kind
        self.modes = {m.name: m for m in
                      get_candidate_modes(default_gamma, default_threshold)}
        self.policy = policy
        self.fixed_name = fixed_name or DEFAULT_MODE_NAME
        self.bin_width = (policy or {}).get("bin_width", 256)
        self.table = (policy or {}).get("table", {})
        self.default = (policy or {}).get("default", DEFAULT_MODE_NAME)
        self.counts = defaultdict(int)  # for deviation analysis

    @classmethod
    def from_policy_file(cls, path, **kw):
        return cls(kind="bandit", policy=json.load(open(path)), **kw)

    def select(self, context_length, **feats):
        if self.kind == "fixed":
            name = self.fixed_name
        else:  # bandit / oracle: context-binned lookup
            b = str(int(context_length) // self.bin_width)
            name = self.table.get(b, self.default)
        self.counts[name] += 1
        return self.modes.get(name, self.modes[DEFAULT_MODE_NAME])

    def deviation_rate(self):
        total = sum(self.counts.values())
        if not total:
            return 0.0
        return 1.0 - self.counts.get(DEFAULT_MODE_NAME, 0) / total
