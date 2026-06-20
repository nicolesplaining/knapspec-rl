# knapspec_rerank: reward-based reranking of KnapSpec draft configurations.
#
# Diagnostic experiment: KnapSpec's DP already produces a top-k candidate set of
# skip configurations and ranks them by a proxy (TPT). This package measures the
# REAL wall-clock reward (accepted tokens/sec) of each candidate at the same
# decoding state, to test whether the proxy top-1 is actually the fastest config.
#
# Decisive numbers produced (see analyze.py):
#   1. oracle-vs-top1 throughput gap  (is there headroom at all?)
#   2. reward measurement noise        (is the signal above the noise floor?)
#   3. win-rate / learnability         (is the winner predictable from features?)
