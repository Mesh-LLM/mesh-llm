# FP8 context4096 verify quality

The default FP8 verify stack passed the complete four-domain, 49,148-target
quality comparison at context4096/stride2048. Candidate mean NLL is
1.4587967462777158, versus exact-control NLL 1.4644260935445703 and pinned
same-KV NInfer NLL 1.463974805. Relative increases are -0.3844% against control
and -0.3537% against NInfer. Every domain improves. The fraction of targets
losing more than two nats is 0.0285%, below 0.1%.

All eight established comparison gates passed. The original comparator's
historical 0.5% overall threshold remains visible in its raw report; the saved
summary additionally evaluates the requested 0.1% control ceiling, which also
passes. No threshold or test was weakened to classify this run.

The fresh-process repeat has exactly the same full-vocabulary logit hashes for
all four streams. Parent also copied and byte-compared every candidate/repeat
score file; all four `cmp` calls exited zero. Each file contains 12,287 complete
524-byte records. Actual control/candidate corpus and dispatch checks passed.

The canonical target flag was off. This result qualifies the default verify
quality slice only. Decode candidate/repeat/comparison, other KV/window rows,
canonical arithmetic, complete safety, degeneration continuations, and matched
performance remain separate. Scorer elapsed time is not model throughput.
`quality-fp8-context4096-verify-summary.json` binds raw manifests and comparison.
