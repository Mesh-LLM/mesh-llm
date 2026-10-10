# TMA A4 SwiGLU prefill (2026-10-09)

Port of NInfer d44ab584 `Nvfp4A4TmaMmaSchedule<256,3,1>` fused SwiGLU
(`src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4_tma.cu`,
`src/ops/linear/nvfp4/nvfp4_a4_tma.cuh`) as `nvfp4_a4_swiglu_prefill_tma`.

## What changed

- Kernel `kernels/nvptx/nvfp4_a4_swiglu_tma.rs` (+ `ptx.rs`, `fragment.rs`):
  256-token x 64-channel tiles, three K128 stages fed by
  `cp.async.bulk.tensor.2d` with full/empty mbarriers, block-scaled
  `mma` on shared operands, existing SwiGLU epilogue.
- Deviations from NInfer: no dedicated producer warp. At 255 registers a
  288-thread block exceeds the 64K register file, so consumer thread 0 also
  issues the tiles (prologue issues stages 0..3, then each stage is refilled
  after its empty barrier completes). Our layouts are kept: separate gate/up
  weights, row-major K16 E4M3 scales, row-major activation scales; no
  `setmaxnreg`; operands loaded with `ld.shared.b32` rather than `ldmatrix`.
- Host: `driver_tensor_map.rs` binds `cuTensorMapEncodeTiled` (declared from
  `driver_graph.rs`, `driver.rs` untouched). `stream_forward/nvfp4_swiglu_tma.rs`
  encodes per-layer gate/up code and scale maps plus the two activation maps
  once per `StreamForward` into one device buffer. Weight code maps use 128-byte
  L2 promotion like NInfer. `MAX_ARGS` 16 -> 20 for the 17-argument launch.
- Route: `MESH_SPECIALIZE_NVFP4_SWIGLU_TMA_SCHEDULE=tma` (default) for 256 or
  more rows; `cp-async` keeps the cooperative-copy t128/t256 kernels. Shorter
  forwards (story-128, 106 rows) are unchanged.

## Results (Carrack RTX 5090, GPU0)

Tokens identical between `cp-async` and `tma` on every prompt.

| Prompt | cp-async prefill tok/s | tma prefill tok/s | Change | NInfer |
| --- | --- | --- | --- | --- |
| pg19-512 | 7087-7089 | 7614-7639 | +7.7% | 10588 |
| wiki-2k (2048 chunks) | 7821-7830 | 8564-8578 | +9.5% | 15218 |
| pg19-8k (2048 chunks) | 7260-7269 | 7883-7898 | +8.7% | 14421 |

Prefill profile pg19-512: SwiGLU 56 launches 20.20 ms (361 us) -> 14.89 ms
(266 us). NInfer op bench at T512 is 168 us, so this kernel is still 1.6x
slower; the missing pieces are the producer warp with `setmaxnreg`,
swizzled weight scales and `ldmatrix` fragments.

Gates: sanitizers memcheck, synccheck and racecheck 0 on pg19-512 (the TMA
route needs 256 rows); `ptxas` 255 registers, 0 spill; clippy and 483 tests
pass. Decode unchanged (62.9 tok/s).

Evidence: `evidence/stream-prefill-tma-swiglu-20261009/` (`tma1/` A/B,
`tma-chunk-20261009/`, `tma-prof-20261009/`, `cp-prof-20261009/`,
`tma-san-20261009/`, scripts).

## Next

`nvfp4_a4_linear_add_prefill_t128` (~167 us at T512 vs NInfer 106 us) can
reuse the same tensor-map plumbing.
