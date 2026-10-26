# Actual stochastic draft-prefix reuse

All four BF16/FP8 and depth-one/four partitions passed committed-prefix reuse
against the independent full teacher-rebuild control. Every arm completed two
106-input/32-output seeded requests. Parent checked every generated ID, full
per-round decision record, same-seed repetition, and actual rebuild/teacher counts.
The overall command exited zero.

Each candidate rebuilt once. Draft rows fell from 2,040 to 135 for BF16 depth one,
1,699 to 150 for BF16 depth four, 2,040 to 136 for FP8 depth one, and 1,569 to 150
for FP8 depth four. Positive teacher-row and reused-round counts prove the new
path executed rather than merely accepting the selector. Target draws and
verification decisions remained equal to the control for each matched sequence.

The JSON receipt binds all eight raw reports and immutable launch inputs. These
are work-count and exact behavior observations, not a paired throughput claim.
Longer prefixes, broader repeated requests, affected-stack sanitizers, independent
quality, and complete sampling/runtime parity remain required. The selector is
not promoted from this bounded result.
