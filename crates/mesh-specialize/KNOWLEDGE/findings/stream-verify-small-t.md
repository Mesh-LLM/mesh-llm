# Stream verify small-T projections (NInfer A16 sliced-K, opt-in)

Status: default since 2026-10-05. Built PTX 8a403edb (0 `.local` in all four kernels). On Carrack,
speculative decode with the native MTP draft keeps `verify_argmax_chain_equal` true in every run and now
beats plain decode at three of four points. Ordinary 2..=5-row forwards also take this path. NInfer's SIMT
A16 kernels for M=2..4 are not ported yet; sliced-K is used for all of 2..=5. No standalone oracle check
or sanitizer run on these kernels yet.

## GPU results (2026-10-05)

Same binary (xtask 88a78a21, PTX 8a403edb), 256 outputs, default stack otherwise, plain decode ~62.3 tok/s.

| prompt | depth | accepted/drafted | baseline verify tok/s | ninfer verify tok/s |
|---|---|---|---|---|
| story-128 | 1 | 104/151 | 36.55 | 65.95 |
| story-128 | 4 | 138/465 | 24.77 | 58.43 |
| pg19-512 | 1 | 118/136 | 38.13 | 72.85 |
| pg19-512 | 4 | 177/309 | 35.06 | 87.87 |

Evidence: `evidence/stream-verify-small-t-20261005/` (trials `spec-vt-20261005-c` ninfer,
`spec-vtbase-20261005-d` baseline, `spec-vtdefault-20261005-e` no-env confirm on xtask cadba2c5).

## What was ported

`MESH_SPECIALIZE_VERIFY_SCHEDULE=baseline|ninfer` (default `ninfer` since 2026-10-05, parsed once, unknown value is an
error; `stream_forward/verify_schedule.rs`). Under `ninfer`, stream forwards of 2..=5 rows read the BF16
activation directly (no activation quantize launch) in these projections; every other shape, row count or
misaligned operand falls back to the existing path. Rows 1 and rows >= 6 never reach it.

| Site (Qwen3.8-27B) | N x K | Kernel | NInfer source |
| --- | --- | --- | --- |
| GDN qkv, GDN z | 10240 / 6144 x 5120 | `fp8_a16_small_t_w16s1` | `Fp8A16SlicedKMmaSchedule<16, 8, 1>`: `gdn_input_proj/fp8/fp8_gdn_input_matrix.cu:30-39,63` (`launch_small_mma<8>`), also `linear/fp8/shapes/n248320_k5120.cu:11-31` |
| attention q, k, v | 12288 / 1024 x 5120 | `fp8_a16_small_t_w16s1` | not NInfer's choice (see deviations) |
| FP8 MLP gate, up | 17408 x 5120 | `fp8_a16_small_t_w16s1` | not NInfer's choice |
| GDN out, attention out | 5120 x 6144 | `fp8_a16_small_t_w8s2` | `Fp8SlicedInstance<8, 8, 2>`: `linear/fp8/shapes/n5120_k6144.cu:18-20` |
| FP8 MLP down | 5120 x 17408 | `fp8_a16_small_t_w8s2` | `Fp8SlicedInstance<8, 8, 2>`: `linear/fp8/shapes/n5120_k17408.cu:18-20` |
| NVFP4 MLP gate+up, SwiGLU fused | 17408 x 5120 each | `nvfp4_swiglu_small_t_w8s2` | `Nvfp4SlicedInstance<8, 8, 2>` + `Nvfp4SwiGluRows<8>`: `linear_swiglu/nvfp4/nvfp4_linear_swiglu_small_t.cu:55-61` |
| NVFP4 MLP down | 5120 x 17408 | `nvfp4_a16_small_t_w4s2` | `Nvfp4SlicedInstance<8, 4, 2>`: `linear/nvfp4/shapes/n5120_k17408.cu:30` (NInfer uses it for 6..8 tokens only; see deviations) |

Mainloop: `linear/fp8/fp8_a16_sliced_k_mma.cuh:23-256` and `linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh:21-250`
(16-row CTA, K split across W warps in 64-value slices, E4M3 / E2M1xE4M3 codes widened exactly to BF16
A fragments, `mma.m16n8k16` BF16 with FP32 accumulation, in-CTA pairwise split-K reduction, one scale
multiply on the complete dot). Differences from NInfer: runtime N/K/token count (8-column token tile,
inactive columns zero-filled as in the `PaddedZero` instances), row-major NVFP4 scale plane and separate
gate/up matrices instead of the M128x4 swizzle and joined parent, outputs `[token][n]` BF16 plus an FP32
pre-rounding plane, the repository's FP64-based `silu`, and exact-size static shared tiles per entry
(32,768 / 32,768 / 12,800 / 25,600 bytes, matching the upstream `kSharedBytes`, no dynamic shared).

## Deviations from NInfer's dispatch (read before trusting any speed claim)

- **Rows 2..=4 FP8 projections.** NInfer uses the A16 SIMT kernel here (`fp8_a16_simt.cuh`; `C2`/`C4` in
  every `shapes/*.cu`, and `Fp8SlicedInstance` only from 5..8 tokens, `launch_a16` in
  `n5120_k6144.cu:13-20`; the GDN input matrix uses exact-token SIMT for 2..4,
  `fp8_gdn_input_matrix.cu:60-63`). This port serves 2..=5 with the sliced-K kernel. SIMT is **not ported**.
- **FP8 attention q/k/v (M>=5) and FP8 MLP gate/up (M>=3).** NInfer uses A8 (quantize plus
  `Fp8A8T32...`) there (`ninfer-op-dispatch-e31bc99.md` B-table); this port uses A16 sliced-K because the
  stream path has no A8 route below 9 rows.
- **NVFP4 down at 2..=5 rows.** NInfer uses an exact-token SIMT kernel (`linear_add/nvfp4/
  nvfp4_linear_add_small_t.cu:18-30`, `nvfp4_linear_add_a16.cu:122`); sliced `<8, 4, 2>` is NInfer's choice
  only for 6..8 tokens. This port uses the sliced kernel for 2..=5. SIMT small-T is **not ported**.
- **NVFP4 SwiGLU at 2 rows.** NInfer uses SIMT (`nvfp4_linear_swiglu_small_t.cu:51-52`); sliced from 3..8.
- NInfer fuses the residual add into linear-add and runs A4 for NVFP4 gate/up at M=5 (not A16);
  here the add stays a separate launch and gate/up is the A16 fused SwiGLU.
- Not ported: the GDN QKVZ conv fusion (NInfer does not fuse at width 4..6 either), K-split head tiles.

## Numerics

Not bit-identical to `baseline` and not bit-identical to NInfer's SIMT paths. Sums run in BF16-MMA
fragment order with a K-warp split-K tree (the same kernel family as the opt-in
`fp8_a16_head_mma`, which produced identical tokens to the GEMV head in `perf-mg-20261004-q`). The FP8
baseline quantizes activations to E4M3 (A8-style exact integer dot); this path uses the BF16 activation,
so it is closer to the real product but differs from the baseline's rounding. The NVFP4 baseline
quantizes activations to NVFP4 (A4); the A16 path does not. Expect differences at the verify-argmax
level in near-tie positions. Because decode (M=1) uses different kernels from verify, a verify row's
selection is not guaranteed equal to the M=1 decode selection; acceptance must be judged by the
speculation check, not assumed.

## Planner lifetimes

The FP8 template already lists the BF16 input as a read of the second projection op (A16 aliasing fix).
NVFP4 down reads its BF16 input in that op, which the template models only for FP8:
`verify_schedule::extend_down_input` keeps `mlp4.act.values` live through the first write of
`mlp4.down.values`. The fused SwiGLU reuses `nvfp4_swiglu_a16::extend_lifetimes` (input and activation
disjoint). Both run only under `ninfer`; `baseline` plans are untouched. `ninfer` with
`MESH_SPECIALIZE_FP8_QUANTIZE_SCHEDULE=reuse-input` is rejected at construction.

## Reporting

`report["verify_schedule"]`: requested, env, kernel names, scope, per-kernel host selection counts
(`selected_fp8_w16s1`, `selected_fp8_w8s2`, `selected_nvfp4_down`, `selected_nvfp4_swiglu`),
`fallback_in_range` (a 2..=5-row call the admission refused; it also counts NVFP4 gate/up calls that reach
the generic NVFP4 path after the SwiGLU fuse was refused), `handles_resolved`. Counts are host decisions,
not GPU launches.

## Untested / next steps

1. Build (host and NVPTX), inspect PTX for `.local` depots and registers: W16 entry has 512 threads, so
   the JIT must stay at or below 128 registers; no `__launch_bounds__` equivalent exists.
2. Standalone check against an FP64 dot reference for rows 2..=5 (all four entries, tail columns
   zero-filled, N/K from the real shapes); no per-kernel oracle exists yet.
3. Whole-model: `MESH_SPECIALIZE_VERIFY_SCHEDULE=ninfer` verify-check for token equality, then verify-forward
   timing against the 40-60 ms baseline. No timing is claimed here.
4. If sliced-K at 2..=4 rows loses to the baseline, port NInfer's SIMT small-T kernels.
