# Ordinary sampling selection

The ordinary probability builder partitions adjusted scores with the same
strict descending-score, ascending-token-ID order, then sorts only the retained
top-k prefix. Greedy retains one entry. This replaces sorting the full target
vocabulary without changing probability arithmetic, filter order, normalization,
penalty history, or RNG draws. Every logit is still validated before selection.

The independent oracle selects leaders by ordered insertion and decodes BF16
directly into f64. Analytic and adversarial fixtures cover ties, signed zero,
penalties, nucleus/min-p boundaries, subnormal temperatures, and invalid tail
logits. The regression compares all 248,320 probabilities exactly for three
greedy/filtered requests. All 31 focused sampling tests passed locally and
natively; host/cross/native Clippy and the native release build passed.

The separate mapped-draft implementation and actual model replay have their
own evidence. The optimized real-logit replay is queued. No measured throughput
gain, complete sampling parity, or candidate promotion is claimed here.
