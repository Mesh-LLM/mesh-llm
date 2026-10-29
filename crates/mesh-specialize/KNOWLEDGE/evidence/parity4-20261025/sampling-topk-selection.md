## Exact top-k probability selection

Ordinary sampling sorted all 248,320 adjusted target scores, and mapped draft
sampling sorted all 131,072 shortlist scores, although the public contract keeps
at most twenty candidates. Both now partition using the same strict score/ID
order, truncate to the exact retained count, and sort only that prefix. Greedy
retains one candidate. Every logit and history ID is still validated before
selection. Probability arithmetic, filter thresholds, normalization order, and
random draws are unchanged.

The owning regression compares the complete 248,320-entry output against the
independent insertion-based oracle for greedy and filtered requests, including
ties and penalty history. All 31 sampling and nine mapped stochastic tests pass
natively. Host/cross/native Clippy and native release build passed. Actual model
oracle replay is queued; an observed speedup is not yet claimed. The independent
oracle does not use partitioning.
