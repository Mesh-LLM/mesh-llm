# Shared-SwiGLU bounded model qualification

The explicit canonical shared-SwiGLU candidate passed all three bounded
45-case sanitizers and all four BF16/FP8 eager/graph boundary partitions.
Parent checked exact Run/Skip target-state, draft-state, and hidden digests,
all ordinary/speculative output IDs, complete output budgets, and actual
shared-SwiGLU application counters. Controls reported zero enqueues; candidates
reported 448 eagerly and 112 with graph capture.

Two alternating 8,192-input/256-output pairs per KV retained all IDs and per-round
acceptance. BF16 reported call-return cost ratios were 0.75855 and 0.80141;
FP8 ratios were 0.78978 and 0.78991. The differing BF16 control durations are
retained rather than replaced by a representative figure. BF16 used 84 rounds
and FP8 used 93 in both arms of each corresponding pair.

The complete batch exited zero. The JSON receipt binds all sanitizer reports,
eight boundary reports, eight request reports, and immutable launch inputs.
These observations compare against canonical token-row arithmetic, not NInfer
or the default noncanonical stack. They do not establish full affected-stack
safety, long quality, seven-pair statistical acceptance, or final parity.
The candidate remains default off. Combined shared-down/shared-SwiGLU request
and full-boundary trials are separate experiments with both counters required.
