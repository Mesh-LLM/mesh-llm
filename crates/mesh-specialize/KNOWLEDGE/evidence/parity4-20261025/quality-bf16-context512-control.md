# BF16 context-512 exact scoring control

The deferred quality batch completed its BF16 context512/stride256 exact
decode control with 49,148 scored targets across the four required domains.
The unchanged `score-dispatch.jq` predicate passed against the frozen control
environment and corpus contract: exact baseline projections, legacy norm,
FP64 attention, inactive canonical target, inactive optimized verify paths,
and BF16 rather than FP8 cache storage were observed in actual counters.

Mean NLL was 1.6214176456943856, versus pinned same-KV NInfer's
1.6205715252067148, a relative difference of 0.0005221124. This is baseline
scoring evidence; the manifest explicitly reports `scorer_checks_only` and a
null `model_quality_passed`. No candidate comparison or repeat pass is inferred.

The parent downloaded all four score files and checked every 524-byte record:
target IDs match the actual corpus/window positions, log probabilities and
logsumexp are finite, all 64 top IDs are unique and in vocabulary, top
probabilities are finite/nonpositive/ordered, and reconstructed per-stream NLL
matches the manifest. The reconstructed overall total differs only by
2.9e-11 from summation order. Every record-file hash and full-vocabulary logit
digest is retained in the two JSON observations.

Candidate verify, repeat, decode, repeat-decode and both independent comparisons
remain in the active long-quality batch. Its final gate still requires all
existing comparisons plus the +0.1% control-relative ceiling. This control
does not qualify canonical arithmetic, other windows, device safety, performance
or the full qualification inventory.
