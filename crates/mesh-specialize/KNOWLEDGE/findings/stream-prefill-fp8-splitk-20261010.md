# FP8 A8 split-K prefill (2026-10-10)

`MESH_SPECIALIZE_FP8_PREFILL_SPLITK=<2..=8>` routes N=5120 FP8 A8 prefill
projections through `fp8_a8_prefill_splitk_partial` (128x128 TMA tile, FP32
partial slices `[split][m][n]`) and `fp8_a8_prefill_splitk_reduce` (sums the
slices in split order, then applies row and weight scales). Default `off`.
NInfer uses split-K "MidBulk"/"Bulk" schedules for these shapes from roughly
192 tokens.

The summation order changes, so tokens differ from the default path. That would
need a quality score before any default flip, but the kernel is slower, so no
score was run.

## Results

Carrack RTX 5090, 32 output tokens, 2 repetitions per arm
([evidence](../evidence/stream-prefill-fp8-splitk-20261010/)).

| Arm | pg19-512 prefill tok/s | story-128 prefill tok/s | Tokens |
| --- | --- | --- | --- |
| off | 8,372 / 8,375 | 3,388 / 3,376 | fc866aa3 / f85b8435 |
| off2 | 8,370 / 8,371 | 3,389 / 3,377 | fc866aa3 / f85b8435 |
| split 2 | 7,904 / 7,908 | 3,288 / 3,278 | e086dae5 / 13230aff |
| split 4 | 7,332 / 7,328 | 3,297 / 3,288 | e086dae5 / 83ec6843 |

Split 2 is 5.6% slower at 512 rows and split 4 is 12% slower. The partial kernel
writes a full FP32 slice per split and the reduce launch reads them back; at
512 rows that traffic costs more than the extra parallelism recovers. The
existing 64x128 TMA tile already fills the GPU at these sizes.

Kept opt-in, not routed.
