# Paired FP8 verify projections (2026-10-12)

Status: Default since this commit (`MESH_SPECIALIZE_VERIFY_FP8_PAIR`, `off` restores separate launches).
Code: 3ac229470 (kernel `fp8_a16_small_t_w16s1_pair`, host `verify_schedule/fp8_pair.rs`).

GDN `qkv`+`z` and attention `k`+`v` share one input; NInfer runs one launch per layer input.
The pair entry walks both weight ranges in one grid with the same per-row arithmetic.

MTP4 OUT=256, pool on, two runs each (w21, Carrack RTX 5090):

| Arm | pg19-512 tok/s | story-128 tok/s | md5 |
| --- | --- | --- | --- |
| separate | 168.42 / 168.23 | 123.44 / 123.44 | 8c845ed3 / 498f1b82 |
| paired | 169.29 / 169.21 | 124.14 / 124.09 | 8c845ed3 / 498f1b82 |

Bit-identical, +0.5-0.6%. Evidence: KNOWLEDGE/evidence/verify-fp8-pair-20261012/.
Rule: launch merging alone recovers only ~0.1 ms of the ~0.45 ms per-shape verify FP8 gap.
