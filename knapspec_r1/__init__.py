# KnapSpec-R1: reward-adaptive draft-mode selection on top of KnapSpec.
#
# KnapSpec already is adaptive (it re-optimizes its skip-set for TPT as context
# grows). KnapSpec-R1 adds *reward* adaptation: it learns which KnapSpec-style
# self-draft MODE (mostly: draft length gamma + dynamic-exit threshold, the two
# knobs KnapSpec computes-but-discards / hardcodes) performs best under the
# observed acceptance and latency conditions.
#
# Everything here is inert unless explicitly enabled, so stock KnapSpec runs
# unchanged when the R1 hooks are off.
from .modes import DraftMode, get_candidate_modes, DEFAULT_MODE_NAME

__all__ = ["DraftMode", "get_candidate_modes", "DEFAULT_MODE_NAME"]
