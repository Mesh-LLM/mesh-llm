# FP8 A16 decode linear-add (stream path)

Status: default since 2026-10-04 (`MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE=separate` restores the old path). Evidence in
`evidence/portssplit-qualification-20261003` (trials `perf-ub-20261004-m`, `san-ub-20261004-a`, `score-ub-20261004-a`) and the
"Default" section of `findings/portssplit-qualification-20261003.md`: decode 59.72 -> 60.43 tok/s at 106 inputs and
59.54 -> 60.27 at 512; whole-model memcheck/synccheck clean; no standalone per-kernel check exists for
`fp8_a16_linear_add_decode`, so it has no racecheck. The epilogue uses one FMA for `total*scale + residual`, matching
nvcc's default `-fmad=true` contraction of the Ninfer source.

## Source (NInfer e31bc99b, Apache-2.0, read-only)

- `src/ops/linear_add/fp8/fp8_linear_add_decode.cu`: T=1 route, schedule
  `Fp8A16GemvSchedule<8, 2, 8, 4, Default, 2, 2>`, output and residual are both the
  `residual` tensor (in place).
- `src/ops/linear_add/fp8/fp8_linear_add_plan.cpp:32-35`: `x.ne[1] == 1` uses the
  decode launch.
- `src/ops/linear/fp8/fp8_a16_gemv.cuh:170-183`: unpaired finish,
  `total * __bfloat162float(__ldg(row_scales + row))`, then `linear_finish_row`.
- `src/ops/linear/common/epilogue.cuh:13-19,23-40`: `value + residual.load(row, 0)`,
  then `output.store` (`__float2bfloat16_rn`, `output.cuh:20-22`).
- `src/models/qwen3_5/execution/text.cpp:924,1060` and `ffn.cpp:87`: attention
  `o_proj`, GDN `out_proj`, and dense MLP `down` call `linear_add` on the residual.
  `text.cpp:1073` then runs `rmsnorm(x, post_attention_norm)` as a separate op.
  NInfer does not fuse the following RMSNorm into linear-add.

## Port

`kernels/nvptx/fp8_a16_linear_add.rs` keeps the `fp8_a16_decode` mainloop,
accumulation order, chain sum, and reduction. Lane 0 writes
`out[r] = bf16_rn(fma(total, scale[r], f32(residual[r])))`. The single FMA assumes
nvcc's default `-fmad=true` contracts NInfer's `total * scale` with the following
add. NInfer's CMake sets no `-fmad` flag. Confirm with SASS of the NInfer build if
bit-exact parity matters. The deviation from the separate path is that the
projection is no longer rounded to BF16 before the residual add.

## Stream wiring

Selector: `MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE=separate|fused`
(`src/kernels/cuda/stream_forward/fp8_residual_schedule.rs`). Admission is
`fused`, the FP8 decode schedule `select_a16` accepts `(rows, K, N)` (so rows == 1
and `K % 256 == 0`), the FP8 arithmetic, a 16-byte-aligned input, and 8-byte-aligned codes.
Otherwise the separate path runs unchanged.

| Site | Separate | Fused |
| --- | --- | --- |
| GDN `out` (FP8) | projection, `residual_norm(hidden, out) -> post.sum, post.x, raw` | linear-add `(hidden) -> post.sum`, `embedding_norm(post.sum, row_ids) -> post.sum (identical bits), post.x, raw` |
| Attention `out` (FP8) | same as GDN | same as GDN |
| FP8 MLP `down` | projection, `residual_add(post.sum, down) -> hidden` | linear-add `(post.sum) -> hidden` |
| NVFP4 MLP `down` | unchanged | unchanged (not FP8) |

The block sites remove one launch each (projection and residual_norm become
linear-add and norm). The FP8 MLP site removes one launch. `embedding_norm_bf16` with
identity row IDs is the same zero-centered RMSNorm as `residual_norm_bf16`'s second
pass. It uses the same explicit FP32 operations in the same order, starting from
`post.sum`'s BF16 bits. The skipped `*.out.values/raw` and `mlp8.down.values/raw`
buffers are left unwritten; nothing in the stream path reads them.

## Planner

`fp8_a16::prepare_selected` runs only under `fused`. For each site it widens the
input, residual, and output intervals to include the projection's template step,
the step of `<projection>.values`. Without this, `post.sum` would start one step
later than the GDN projection and could alias `gdn.gated.values` or `hidden`.
Host tests in `fp8_a16.rs` check that intervals only grow, that untouched buffers
are unchanged, and that the three buffers at each site are pairwise disjoint at
1/16/512 rows.

## Pending

Independent FP64 oracle and operator harness; PTX compile and `.local` check;
GPU cases and three sanitizers; whole-model quality gate; decode timing.
