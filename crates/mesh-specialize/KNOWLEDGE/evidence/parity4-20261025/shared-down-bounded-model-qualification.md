# Shared-down bounded model qualification

The explicit canonical shared-down candidate passed its bounded safety and model
application batch. All five capacities and valid active prefixes passed 45 cases
per sanitizer, with zero memcheck/synccheck errors and zero racecheck hazards,
errors, or warnings. Four BF16/FP8 eager/graph off/on boundary partitions passed
Run/Skip and ordinary/speculative identity at 2,049 inputs and 16 outputs.
Candidate enqueue counts were positive, while controls reported zero.

At 8,192 inputs and 256 outputs, two alternating pairs per KV retained every
generated ID and per-round acceptance. BF16 reported request costs were 4.53%
and 4.51% lower. FP8 reported costs were 4.73% and 4.81% lower. The two arms had
84 rounds for BF16 and 93 for FP8, so these within-KV comparisons do not confound
the timing with changed acceptance. They compare against canonical token rows,
not NInfer or the faster default noncanonical verify stack.

`shared-down-bounded-model-qualification.json` binds all sanitizer reports,
eight boundary reports, eight request reports, executable/PTX, prerequisite,
and launch script. Earlier invalid-filter attempts are retained separately.
The corrected batch exited zero.

This is a bounded PASS, not default promotion. Complete affected-stack safety,
all literal boundaries with the new selector, canonical long quality, seven-pair
statistics, and matched NInfer performance remain required. Older immutable
request reports have null reader/owner completion timestamps; the timing evidence
covers their reported raw call-return interval only.
