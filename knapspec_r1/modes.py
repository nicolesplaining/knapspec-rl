# knapspec_r1/modes.py
"""Candidate self-speculative draft MODES for KnapSpec-R1.

A "mode" is a small perturbation of the knobs KnapSpec leaves on the table:

  * gamma     - draft length per round. KnapSpec's stage-2 grid search computes a
                gamma* but never feeds it back into decoding (knapspec_generator
                uses the static self.gamma), so this is genuinely unoptimized.
  * threshold - the dynamic-drafting-exit confidence cutoff. Hardcoded to 0.7 in
                KnapspecGenerator; controls how eagerly a round stops drafting.

We deliberately do NOT perturb the skip-set / DP budget in v0: that races
KnapSpec's own knapsack optimizer head-on, where it is already strong. We aim at
the knobs it does not optimize.

A0 (default) reproduces stock KnapSpec exactly, so "R1 off" == "A0 always".
"""
from dataclasses import dataclass, field
from typing import Dict, List


DEFAULT_MODE_NAME = "A0_default"


@dataclass
class DraftMode:
    name: str
    gamma: int                 # draft length cap per round (0 == no speculation == AR fallback)
    threshold: float           # dynamic-exit confidence cutoff (0.0 == never early-exit)
    note: str = ""
    config: Dict = field(default_factory=dict)

    def apply(self, generator) -> None:
        """Apply this mode to a KnapspecGenerator instance (in place)."""
        generator.gamma = int(self.gamma)
        generator.threshold = float(self.threshold)

    @property
    def is_ar_fallback(self) -> bool:
        return self.gamma <= 0


def get_candidate_modes(default_gamma: int = 10,
                        default_threshold: float = 0.7) -> List[DraftMode]:
    """The R1 action menu, parameterized around KnapSpec's defaults.

    The menu spans the gamma axis (the main lever) crossed with the exit
    threshold, plus an autoregressive fallback floor.
    """
    g = int(default_gamma)
    t = float(default_threshold)
    return [
        # A0: exact stock KnapSpec. Must stay first (treated as the prior/baseline).
        DraftMode(DEFAULT_MODE_NAME, gamma=g, threshold=t,
                  note="stock KnapSpec default"),
        # A1: aggressive - draft long, exit reluctantly. Wins when acceptance is high.
        DraftMode("A1_aggressive", gamma=max(g * 2, g + 8), threshold=max(t - 0.2, 0.0),
                  note="long draft, low exit threshold"),
        # A2: balanced - slightly longer draft, default exit.
        DraftMode("A2_balanced", gamma=g + 2, threshold=t,
                  note="mildly longer draft"),
        # A3: conservative - short draft, exit eagerly. Wins when acceptance is low/volatile.
        DraftMode("A3_conservative", gamma=max(g // 2, 2), threshold=min(t + 0.15, 0.95),
                  note="short draft, high exit threshold"),
        # A4: AR fallback - no speculation. Wins when drafting never pays off.
        DraftMode("A4_ar_fallback", gamma=0, threshold=t,
                  note="autoregressive, no speculation"),
    ]
