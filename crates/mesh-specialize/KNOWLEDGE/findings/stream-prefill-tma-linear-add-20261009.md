# TMA A4 linear+add prefill (2026-10-09)

Port of the NInfer d44ab584 TMA A4 mainloop (`src/ops/linear/nvfp4/nvfp4_a4_tma.cuh`) to the
NVFP4 down projection with residual add: `nvfp4_a4_linear_add_prefill_tma` in
`kernels/nvptx/nvfp4_a4_linear_add_tma.rs`. It reuses the TMA SwiGLU kernel's barrier, tensor-map
load and fragment code (`nvfp4_a4_swiglu_tma/{ptx,fragment}.rs`, now `pub(crate)`) and the
existing cp.async linear+add epilogue.

- Tile: 256 tokens x 128 output channels, 3 stages, 256 threads (thread 0 issues TMA), 87,104 B
  dynamic shared, 250 registers, no spills.
- Maps: activation codes `[k/2, rows]` box `[64,256]` 64B swizzle; weight codes `[k/2, n]` box
  `[64,128]` 64B swizzle; scales row-major, boxes `[16,256]` and `[16,128]`; OOB zero.
- Host: the shared `Tma` struct in `stream_forward/nvfp4_swiglu_tma.rs` now encodes four
  activation maps and six maps per layer. `MESH_SPECIALIZE_NVFP4_LINEAR_ADD_TMA_SCHEDULE`:
  `tma` (default, rows 1024..=max) or `cp-async` (control).

## Results (Carrack RTX 5090, SwiGLU TMA on in every arm)

| Prompt | cp-async | TMA linear+add | Tokens |
| --- | --- | --- | --- |
| pg19-512 (512 rows) | 7,640 tok/s | 7,350 (-3.8%) | identical |
| wiki-2k, 2048 chunks | 8,570 | 9,068 (+5.8%) | identical |
| pg19-8k, 2048 chunks | 7,880 | 8,275 (+4.9%) | identical |

Because 512 rows were slower, the kernel is admitted only from 1024 rows; NInfer also routes
linear TMA from 1024 tokens. With the new default, the chunk bench gives wiki-2k 9,053-9,069 and
pg19-8k 8,272-8,285 tok/s with unchanged tokens (`latma-def-chunk-20261009`). NInfer: 15,218 and
14,421.

## Sanitizers

- `latma-san-20261009`: invalid. `qwen-model-bench` caps prompts at 512 tokens, so the 1536-token
  request was rejected (exit 255) and the kernel never ran.
- `latma-san2-20261009`: 2048-row wiki-2k chunk through `qwen-chunked-bench`. memcheck 0,
  synccheck 0; racecheck timed out at 5400 s (exit 124).
- `latma-san3-20261009`: racecheck with `--launch-count 4` on the same chunk: exit 0, 0 hazards.

## Remaining gap

Prefill is still 1.6-1.7x behind NInfer at 2K/8K. Of the TMA schedule's features, we still lack
the producer warp with `setmaxnreg`, swizzled M128x4 weight scales and `ldmatrix` operand loads,
and the FP8 A8 projections and quantize kernels are unchanged (Batch D).
