# Ordinary versus speculative continuation divergence

Status: FAIL, unresolved. The original cases and their receipts are retained.

The default stack remains unresolved. A new default-off canonical target
experiment passed the exact original 8192/256-output eager retained/fused case
under both Run and Skip. Its 256 ordinary IDs match both retained pre-change
ordinary vectors byte for byte, and speculative IDs now equal those vectors.
The old first difference at100 is absent. This is a bounded arithmetic repair,
not a default promotion; broader graph/fresh/boundary, safety, quality and
performance proof is still required. See canonical-target-checkpoint.md.
This does not invalidate the observed Run-versus-Skip byte equivalence, but it
does block the broader correctness qualification that also requires ordinary
target and speculative generation to agree.

The actual FP8/graph-auto edge batch produced:

| Input rows | Placement | Outputs | Result |
| --- | --- | --- | --- |
| 1 | fresh, depth 1 | 16 | PASS |
| 2047 | retained, depth 4 | 16 | FAIL at ordinary/speculative output index 7 |
| 4096 | fused, depth 4 | 16 | PASS |
| 8192 | retained/fused, depth 4 | 256 | FAIL at ordinary/speculative output index 100 |

In both failing cases, Run and Skip have identical speculative output IDs and
the same round counts. Ordinary and speculative IDs diverge at the same index
under both policies. The 2047-row input is a truncated raw corpus prompt that
generates repeated special IDs; this cannot be used as generation-quality proof.
The 8192-row case retains the real frozen long prompt and exposes the divergence
only beyond the prior 16-output smoke budget.

The acceptance loop uses actual batched verify selections, then folds GDN to the
accepted prefix and teaches the draft. The source explicitly documents that
small-token verify projection schedules differ arithmetically from ordinary
M=1 decode. This is a hypothesis for the divergence, not its measured cause.
Stale retained state, graph rebinding and shape-dependent arithmetic must be
distinguished with the actual failed inputs before changing any behavior.

`head-divergence-cases.json` freezes fresh and retained 2047-row cases for that
first distinction. No tolerance or token-identity requirement has been relaxed.
The complete qualification matrix generator now covers every required boundary,
placement, depth, KV and graph partition; generating its cases is not executing
or passing them.

The first distinction is now measured: fresh and retained 2047-row trials fail
at the same index with identical ordinary and speculative vectors across the two
storage paths. Allocation reuse is therefore not the explanation for that
specific failure. Eager decode/verify isolation is running on the same frozen
binary and inputs; no arithmetic flag has been changed yet.

Eager execution then reproduced the same vectors and failure index for fresh and
retained storage. Decode/verify graph replay is not the cause of this 2047-row
failure. Switching only the verify projection schedule to the older `baseline`
also failed, at an earlier output; that schedule is not a correctness repair.
All three negative diagnostics retain their separate reports and control binary.

The next check-only diagnostic physically forks the actual target state before
each recorded verify, feeds exactly the same pending/proposal IDs serially through
M=1, and records those selections beside the actual batched selections. It never
substitutes serial IDs into acceptance or the output and never changes production
calls without a check context. This distinguishes a shape-dependent verify decision
from accumulated state divergence after previous folds. A source-bound host/PTX
build is running before that diagnostic is executed.

That diagnostic completed. Serial M=1 and batched verify select the same IDs from
the same pre-round state at every observed round. Comparing the accepted state
finds the first byte difference in `layers.00.gdn.history` during round zero,
and also in a full-acceptance round where no fold executes. Consequently the
evidence does not establish that rollback itself is defective. Shape-dependent
projection/history arithmetic can already differ before recovery. A second
observation now compares the complete serial and batched state immediately after
verify, before any fold, to separate those causes.

Source inspection also found `gdn_fusion_schedule::verify_rows` resolving an
absent environment value to false, while its parser and test describe true.
The explicit-on diagnostic is frozen separately; no default changes until the
actual effect and existing quality contract are checked.

Explicit fused GDN passed both 2047-row fresh/retained cases, but the 8192-row
256-output retained/fused case still diverged at index 100. Thus this fixes one
bounded cause, not the whole correctness issue. History inspection confirms
commit `3bf61a6f48` intentionally promoted the parser/default to on in October 12,
but left the absent-environment branch returning false. The process resolver now
delegates absence to that already-promoted parser, with a regression exercising
the actual environment-result path. This is restoration of that intended default,
not a claim that the longer arithmetic/state divergence is repaired.

The isolated rsqrt early performance experiment completed three alternating pairs
and demonstrated no gain (median prefill ratio 1.000771). It stays default exact.

The original 8192/256-output eager diagnostic now observes only rounds 36..38,
preserving the original verify width and output budget. It reproduces divergence
at output 100. Round 37 serial M=1 selects 1587 while batched verify selects 1292
from the same starting state. Serial top two IDs are 1587 and 9171 with identical
BF16 logit bits 16779. That proves a serial tie, not the batched ranking or a
selection defect. A check-only read of the actual retained batched logits is
implemented and compiled for the next observation; it will not substitute IDs.

That observation completed on the exact original budget. Batched top two IDs are
1292 and 1587, both with BF16 logit bits 16779. Serial top two are 1587 and 9171
at the same value. The GPU's actual selected IDs agree with an independent scan
of each complete BF16 logit row. Both use the lowest-ID maximum correctly. The
first failing decision is therefore a changed tied set after shape-dependent
arithmetic, not an incorrect argmax reduction. No tie tolerance or output-identity
criterion has been loosened.

The current-pinned W4/T16/S7 GDN projection experiment passed 24 independent
operator cases but was 3.67-3.69% slower in two paired full requests, with higher
average round cost and changed acceptance. Both schedules still diverge from
ordinary target at output 100. It stays default legacy and is not the repair.

An existing separate speculative report computed `tokens_equal_to_greedy` but
excluded it from `all_passed`, accepting only its own verify-chain and cursor
checks. That producer now also requires ordinary-token equality. This strengthens
the report instead of hiding the newly observed defect. It does not repair the
runtime divergence itself.
