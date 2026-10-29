# Shared-weight canonical FP8 experiment

All 545 actual operator cases passed every raw FP32 and BF16 bit comparison
against ordinary M1, with poison, permutation, and independent FP64 checks.
The five specializations share weight loads while retaining separate ordinary
accumulator chains. Existing ordinary kernel PTX remains unchanged after
local-label normalization.

Actual resources are 48/55/64/78/80 registers for T1 through T5. T1/T2 have no
local memory; T3/T4/T5 have 96 local bytes. The named accumulator planes alone
did not prevent compiler local storage. No zero-spill claim is made.

Seven alternating CUDA-event batches show useful T2 weight reuse on some shapes,
but T5 does not improve on the simpler token-row lift. For N10240/K5120, T2 is
13.056 us versus 19.538 us row-lift and 13.449 us sliced-W16. T5 is 46.598 us
versus 40.968 us row-lift and 15.946 us sliced. N6144/K5120 T5 is 26.858 us
versus 26.761 us row-lift and 10.594 us sliced. These are synthetic projection
costs, not request performance.

The candidate stays inactive. T2 may be useful only after safety and complete
model qualification. T3 through T5 need a materially different register/storage
strategy before another promotion trial. The current canonical target diagnostic
uses the earlier validated token-row projection, not this unqualified variant.

Generated PTX localized the 96-byte addressable depot to the shared ordinary
store helper's iterator epilogue, after the accumulation loop. A candidate-only
constant-index channel epilogue removes every `.local`, `ld.local`, and
`st.local` site at T1 through T5. Both channel reductions and rounding remain
ordinary arithmetic, and old ordinary entry PTX is unchanged. The revised
immutable bundle's actual rerun passed all 545 cases. CUDA reports zero local
bytes for every T1..5 specialization, with 48/56/69/78/93 registers respectively.
The T5 N10240/K5120 candidate improved from the prior 46.598 us to 33.890 us,
but remains slower than sliced verify at 15.913 us. At N6144/K5120, T5 is
31.199 us versus row-lift 26.827 us and sliced verify 10.599 us. Spill removal
did not fix the throughput gap. Keep this candidate inactive. These are
standalone seven-pair CUDA event measurements, not request performance.
