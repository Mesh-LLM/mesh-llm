# Technique diff: FP8 A8 TMA projections and sliced-K A16 vs NInfer 2c94555b (2026-11-02)

Provenance: read-only worker st_01a19617 (claude-fable-5-1), 2026-11-02. NInfer was read from the pinned commit's raw
GitHub text (ssh was unavailable to the worker), so NInfer line numbers prefixed `~` are counted from that text and
must be re-anchored against `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b` before a delta cites them in code. Our
anchors are exact. Rows marked "unverified" were not checked at source level. Measured gaps it explains are in
[nvfp4-small-ldm-20261102](nvfp4-small-ldm-20261102.md) (FP8 +1.1 ms at 106 tokens) and
[prefill-small-rows-fp8-20261102](prefill-small-rows-fp8-20261102.md) (9-token fallback).


MMA instruction is identical in both families (A8: `kind::mxf8f6f4.block_scale.scale_vec::1X` E4M3 at UE8M0 0x7F, NInfer `src/ops/common/cuda/mma.cuh` ~63-78 vs ours `kernels/nvptx/fp8_a8_prefill/instructions.rs:123-131`; A16: `m16n8k16 bf16` ~33-39 vs `fp8_a16_head_mma/ptx.rs:128-141`). Every difference below is technique.

## Family 1: A8 TMA projections (`fp8_a8_tma_mma_kernel` vs `fp8_a8_prefill_tma*`)

| Aspect | NInfer | Ours | Consequence |
|---|---|---|---|
| Threads / producer | 288: `kProducerThreads = 32`, consumers `kWarps` (`fp8_schedule.cuh` ~158-161); producer branch waits `empty`, `arrive_expect_tx((BT+BR)*BK)`, two `tma_load_2d`, returns (`fp8_a8_tma_mma.cuh` ~141-165); consumers never wait `empty` (~170-177) | 256: thread 0 of warp 0 waits `empty` for the slowest warp, then refills inside its own K loop (`fp8_a8_prefill_tma.rs:141-146`, `fp8_a8_prefill_tma_tiles.rs:323`). Producer form exists only for 128x256, opt-in (`fp8_gemm_tail.rs:110-129`) | Warp 0's MMA stream stalls behind the refill; measured +11% on the 1036-CTA grid (`fp8-prefill-mainloop-20261030.md`). Likely the main part of 63.1 vs 58.1 us and 60.1 vs 52.0 us |
| Launch bounds / registers | `__launch_bounds__(288, kMinBlocksPerSm)` (~95-96); 166 regs for 128x256 | no directive on t64r128 entries (transform covers only `fp8_gemm_tail_partial_producer`, `ptx_launch_bounds/fp8_mainloop.rs:25`); 210 regs on 128x256 | t64r128 register count unverified |
| Shared layout / swizzle | `fp8_mma_shared_byte` with `kTmaSwizzle`: `byte ^ ((((row*BK+byte)>>7) & 7) << 4)` = `(byte/16 ^ row&7)` for BK=128 (`fp8_a8_mma_common.cuh` ~23-29); SASS: base computed once, `ldmatrix` immediates | `swizzle(row, byte) = ((byte/16) ^ (row&7))*16 + byte&15` (`instructions.rs:40`), recomputed per fragment call (`tiles.rs:56-69`) | Same permutation; 48 extra LOP3 per K128 tile in our hot loop |
| Staging copies | per K128 stage: one `[BK, BT]` activation box + one `[BK, BR]` weight box, `expect_tx (BT+BR)*BK`, SWIZZLE_128B (~146-162, `fp8_tma_map` ~54-66) | identical: `expect_tx(STAGE_BYTES)` then two `load_tile` (`fp8_a8_prefill_tma.rs:70-76`, `tiles.rs:246-258`) | matched |
| Barrier wait | `mbarrier.try_wait.parity` with suspend hint `0x989680` (`pipeline.cuh` ~95-108) | `try_wait.parity` without hint, Rust retry loop (`nvfp4_a4_swiglu_tma/ptx.rs:98-115`) | spinning waits; small |
| Operand load form | `ldmatrix_x4` A, `ldmatrix_x2` B, lane terms `a_matrix = lane>>3`, `b_row = lane&7` (~63-90) | identical mapping (`tiles.rs:56-73`) | matched |
| Inner order | PingPong: load `k_step+1` then `mma_token` outer, `mma_row` inner (~92-114) | identical source order (`fp8_a8_prefill_tma.rs:108-134`, `tiles.rs:279, 308-314`); SASS reported row-outer vs NInfer column-outer (finding, unverified at source level) | matched in source; codegen differs |
| Pipeline depth | per shape: 2 stages for N=14336/16384/34816 t64r128, 3 stages for K=6144/17408 (`shapes/*.cu` using lines ~8-12) | 3 stages everywhere for t64r128 (`fp8_a8_prefill_tma.rs:29, 247-257`); s2/s4 opt-in, s2 measured negative (`fp8-prefill-s2-20261012.md`) | neutral |
| Tile per token range (T=106) | N=14336/16384/34816: `Tma64x128`; N=5120,K=6144: `Fp8A8T64R64K128` cp.async 64x64 (`n5120_k6144.cu` ~33); N=5120,K=17408: `Small = SplitK<Tma64x128 S3, 170, 4, 8>` (`n5120_k17408.cu` ~9, ~38) | t64r128 for all (`fp8_prefill_tma.rs:189-190`); 128x256 only at >=512 rows (`:73`); split-K opt-in only (`:168-170`) | 5120-output: 72 unsplit launches vs 64 + 8 split; tail wave underfilled |
| Split-K plan | split only when `tail <= wave/2`, `parts = min(kMaxParts, k/BK)` (`fp8_a8_tma_mma.cuh` :24-49); partials raw FP32, reduce applies scales after sum (:178-204, ~212-270) | `fp8_gemm_tail` same plan but gated to 128x256 tile (`fp8_gemm_tail.rs:103`) | no split at T<512 |
| Epilogue scales | two `__ldg` activation scales per 16-token MMA, one u32 `bf16x2` weight-scale pair per column pair (`fp8_a8_mma_common.cuh` ~160-178); `acc*a*w` FP32 | row scale and two u16 weight scales reloaded per BF16 pair (`fp8_a8_prefill/epilogue.rs:41-43`, `tiles.rs:116-120`); `mul.rn` x2 same order (`:21`, `:77`) | 192 vs 16 LDG per thread (finding) |
| Epilogue store | BF16 staged at stride `BN+8`, 16-byte vector stores, `FullTokens` specialization drops guards (~200-245) | same stride (`epilogue.rs:56`, `tiles.rs:136`), same vector store; guard always (`tiles.rs:170`); optional FP32 plane, off by default | matched |
| Pairing | paired rows via `RowPolicy` half-span weight boxes + segmented output (~149-160) | pair/triple rebase block index over separate weights (`fp8_a8_prefill_tma.rs:291-321, 365-403`) | equivalent CTA count |

## Family 2: sliced-K A16 (`fp8_a16_sliced_k_mma_kernel` vs `a16_verify/fp8.rs`)

| Aspect | NInfer | Ours | Consequence |
|---|---|---|---|
| Shared layout | union: `codes[S][16][BlockK]` chunk `^ (row&7)`, `activations[S][W][T*64]` BF16 `swizzle_xor_64`; partial plane aliases (`fp8_a16_sliced_k_mma.cuh` ~46-53, ~79, ~104) | identical (`fp8.rs:20-26, 49`; `common.rs:37-44, 82-108`) | matched |
| Staging | codes: `16/W` rows per warp, `BlockK/16` 16-byte `cp.async.cg` (~96-111); activations: `kBlockTokens*8` 16-byte `cp.async.ca` zfill when `PaddedZero` (~70-94) | identical forms (`fp8.rs:36-56`, `common.rs:47-64`), but activation slot fixed at 8 tokens (`common.rs:12`) | only T=8 tiles exist in the generic module |
| Operand load form | A: scalar `ld.shared.u16` code pair + `fp8_e4m3x2_to_bf16x2_bits` = one `cvt.rn.bf16x2.e4m3x2` on CUDA>=13.2 (`quant/fp8.cuh` ~28-33); B: `ldmatrix_x2` (~140-156) | A: `code_pair` + `widen_pair` = 4 cvts via FP16 bridge (`ptx.rs:85-112`); B: `ldmatrix_x2` (`common.rs:70-74`) | 3 extra cvt per A register per k_step |
| Scale handling | one BF16 row scale per output row, `shfl` from lanes `lid<2`, applied after full reduce (~205-215) | identical (`fp8.rs:164-172`) | matched |
| Inner loop | per group: 4 k_steps x (4 A pairs, then per `token_mma`: ldmatrix + mma) (~134-157) | identical, `kTokenMmas = 1` (`fp8.rs:72-95`) | matched |
| Pipeline | S stages, `cp_wait<S-1>` else `cp_wait<0>`, `__syncthreads`, consume, `__syncthreads`, refill; group loop `#pragma unroll` on static K (~118-165) | identical scheme, runtime K `while` loop (`fp8.rs:98-121`) | unrolling unverified |
| Reduce | odd->even store, even adds partner, warp 0 adds even slots ascending (~167-200) | identical (`common.rs:82-108`) | matched |
| Epilogue | warp 0, BF16 store per element with masks (~218-245) | BF16 + unconditional FP32 plane per element (`common.rs:129-135`) | double store traffic |
| Instances T=2..32 | `Fp8SlicedInstance<T,W,S>` (`fp8_instances.cuh` ~27-30): K5120 N14336: `<16,4,1>` <=16, `<32,4,2>` <=24, `<32,4,1>` <=32; N16384: `Sliced16 = <4,16,7,..,1>` <=16, `<32,8,2>` <=24, `<32,4,1>` <=32; N34816: `<8,4,1>` <=8, `<16,2,2>` <=16, `<32,4,2>` <=24, `<32,4,1>` <=32; K6144: `<16,8,2>` <=16, `<16,4,2>` <=32; K17408: `<8,8,2>` <=8, `<16,8,2>` <=16, `<32,8,1>` <=32 (`shapes/*.cu` `launch_a16`) | `w16s1` and `w8s2` at T<=8 (`fp8.rs:209, 241, 277`); `fp8_a16_gdn_t16_w4s7` T<=16 fixed K=5120 (`fp8_t16.rs:13-15, 197`), verify only | missing: T16 `<16,2,2>`,`<16,8,2>`,`<16,4,1>` generic-K; all T32 (`<32,4,1>`,`<32,4,2>`,`<32,8,1>`,`<32,8,2>`) |
| Host routing | `launch_a16` by tokens; A8 from 17 (5 for N34816) | prefill 9..A8 threshold falls to `fp8_linear_exact4` (`ops.rs:83-93, 497`; `fp8_prefill_schedule.rs:41-44`); sliced-K admitted only at 2..5 rows in verify (`verify_schedule.rs:41-42`) | 55 ms vs 4 ms at 9 tokens |

## Ordered deltas

1. Producer warp for t64r128 (and pair/triple): 288 threads, consumers never wait `empty`, `.maxntid 288 / .maxnreg 168` as `fp8_mainloop.rs` already does for 128x256. EXACT.
2. Epilogue scale hoisting: two activation `ldg` per 16-token MMA, u32 `bf16x2` weight-scale pairs. EXACT.
3. Precomputed swizzled A/B base per lane, K32 step as `base ^ (step*32)`, MMA tiles as `ldmatrix` immediates (as the 128x256 producer already does). EXACT.
4. Sliced-K A16 instances T16 (`<16,2,2>`, `<16,8,2>`, `<16,4,1>` generic K) and T32 (`<32,4,1>`, `<32,4,2>`, `<32,8,1>`, `<32,8,2>`), with `ACTIVATION_WARP_BYTES` and `kTokenMmas` parameterized by T; route 6..A8-threshold rows per shape as `launch_a16`. CHANGED vs current `fp8_linear_exact4` (summation order; NLL gate).
5. Split-K for the N=5120 projections at the T<512 tail wave (NInfer `Small`/`Mid` plans), i.e. lift `fp8_gemm_tail` off the 128x256-only gate. CHANGED (reduce sums partials, then scales).
   Status 2026-11-02: already measured, do not retry as-is. All-CTA split-K (`MESH_SPECIALIZE_FP8_PREFILL_SPLITK`,
   `stream-prefill-fp8-splitk-20261010.md`) was 5.6-12 % slower with changed tokens; the fused Q|K|V split-K tail
   (`fp8-prefill-splitk-qkv-20261030.md`) gained 0.1-0.2 % and was REJECTED as not worth CHANGED arithmetic. The 106-token
   re-attribution puts the N=5120 grid difference at ~0.21 ms (`prefill106-reattr-f93374cf2b-20261102.md`). Only a
   tail-only plan matching NInfer's `tail <= wave/2` rule (not all-CTA) remains untested, with a ceiling near 0.2 ms.
6. Native `cvt.rn.bf16x2.e4m3x2` in `widen_pair` (needs PTX 9.2 target; unverified on our toolchain). EXACT.
7. Skip the FP32 plane in sliced-K when the host has no reader (null-pointer guard as in the A8 epilogue). EXACT.
   Status 2026-11-02: the sliced kernel writes both planes unconditionally (`common.rs::Planes::store`). The raw plane of
   the GDN QKV projection has a reader on the canonical path (`layers.rs:176-185`, `canonical_conv(g.qkv.raw, ..)`), so
   the skip needs the A8 path's host-side null pointer (`fp8_a8_prefill/epilogue.rs:83`, `MESH_SPECIALIZE_FP8_PREFILL_RAW`)
   rather than a blanket removal. Size: at 9-24 rows the raw plane is 4 B x rows x channels per projection (about 0.2-0.6
   MB per GDN QKV), small against the weight stream; deferred behind the 9-token pathology.
8. Suspend-time hint on `try_wait.parity`. EXACT; small.

## Delta 2 implemented (2026-11-02)

`fp8_a8_prefill/epilogue.rs`: `Output::scales()` loads each lane's four activation scales and four `bf16x2` weight-scale
words once per tile (before the epilogue barrier); `stage`/`pair` take them. Same values and `mul.rn` order, so
bit-identical. Applies to `fp8_a8_prefill_ninfer`, the t64r128 TMA single/pair/triple and their producer forms.
ptxas 13.4: 78-80 registers, 0 spill (unchanged). Gates: fmt, clippy -D warnings, 1885 tests. A/B: cross-bundle
against 35dd277ecc.

Delta 2 A/B (ff7738d81e vs 35dd277ecc, cross-bundle, `inputs/fp8ep-ab.sh`, `fp8ep-ab-ff7738d81e`, BF16 KV with FP8
projections, 3 pairs, last of 3 repetitions): prefill 0.9886 (0.9883-0.9889) at 106 rows, 0.9899 (0.9886-0.9913) at
192 rows, 0.9994 (0.9990-0.9995) at 512 rows; IDs 9/9, every pair faster. At 106 rows 20.63 -> 20.39 ms. The 512-row
cell is mostly the 128x256 large tile, whose epilogue (`tiles.rs`) is not changed yet.
Delta 2 sanitizers (`inputs/fp8ep-san.sh`, `fp8ep-san-ff7738d81e`, 106 rows, `kns=fp8_a8_prefill_tma_mxf8`): memcheck 0,
synccheck 0, racecheck 0 hazards; launches checked: `fp8_a8_prefill_tma_mxf8` 176, `_pair` 128 (the triple entry is not
on the default path). Delta 2 is complete.
