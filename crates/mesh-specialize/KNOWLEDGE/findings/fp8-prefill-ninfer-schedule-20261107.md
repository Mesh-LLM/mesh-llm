# FP8 short-prompt prefill vs NInfer 2c94555b schedule: diff and two opt-in candidates (2026-11-07)

Status: DISQUALIFIED on GPU (see "GPU result" below). Both candidates are nondeterministic, like the S2 producer, and
the candidate code is not committed. Base: HEAD 54c1361b2 plus the uncommitted working tree.

NInfer sources: export `ninfer-2c94555b`, `src/ops/linear/kernels/fp8/{fp8_schedule.cuh,fp8_a8_tma_mma.cuh,
fp8_a8_mma_common.cuh}`, `src/ops/common/cuda/pipeline.cuh`, and the per-shape selectors
`linear_attention/gated_delta_net/input_conv/fp8/projection_a8.cu`, `linear/split/fp8/shapes/n14336_k5120/a8.cu` and
`linear/projection/fp8/shapes/n5120_k{6144,17408}.cu`.

## What `Fp8MmaRaster 1` and the last template int mean

`enum class Fp8MmaRaster { RowFast, TokenFast, Grouped }` (`fp8_schedule.cuh:83`), so `Fp8MmaRaster 1` is
**TokenFast**: `row_tile = linear / token_tiles; token_tile = linear % token_tiles` (`fp8_a8_mma_common.cuh:44-46`).
That is exactly our raster (`fp8_a8_prefill_tma.rs` entries: `token_begin = (block % token_tiles) * 64`). The last
template int is `RasterGroupRows = 1`, which only the `Grouped` raster reads. So NInfer's CTA-to-tile mapping, and its
L2 locality, are the same as ours. No raster change can close the gap.

## (a) GDN qkv+z pair, N = 10240 + 6144, K = 5120, 106 rows

| Dimension | Ours (default `fp8_a8_prefill_tma_mxf8_pair`) | NInfer `Tma64x128` (`projection_a8.cu:8,35`) |
|---|---|---|
| Tile tokens x rows x K | 64 x 128 x 128 | 64 x 128 x 128 |
| Warps | 2 x 4 consumers, 32x32 each | 2 x 4 consumers, 32x32 each |
| Threads | 256, thread 0 issues TMA inside its consumer loop | 288, warp 8 lane 0 producer |
| Stages / dynamic shared | 3 / 74,816 (1 CTA/SM) | 2 / 49,184 (49,152 stages + 32 barriers; 2 CTAs/SM) |
| Raster | TokenFast | TokenFast (`Fp8MmaRaster 1`, group rows 1 unused) |
| Grid at 106 rows | 2 x 128 = 256 | 2 x 128 = 256 |
| Pairing | two weight maps, block index rebased at n0 | one weight map over a segmented output |
| TMA box / swizzle | [128, 64] act, [128, 128] weight, SWIZZLE_128B, L2 promotion none | identical (`fp8_tma_map`) |
| Shared swizzle | `(byte/16 ^ row&7)*16 + byte&15` | `byte ^ (((row*BK+byte)>>7)&7)<<4`, same permutation at BK=128 |
| Fragments / MMA / K order | ldmatrix x4/x2, ping-pong K32, `mxf8f6f4` unit scale | identical |
| mbarrier wait | `try_wait.parity`, no hint, Rust retry | `try_wait.parity` with suspend hint 0x989680 |
| Epilogue | `(acc*a)*w` RN, BF16 staged at stride 136, 16-B vector stores, token guard always on | identical math and stride; `FullTokens` drops the guard |
| Launch bounds | none | `__launch_bounds__(288, 1)` |

Our opt-in S2 producer pair already matches threads, stages and launch bounds (`fp8-pair-producer-s2-20261107.md`;
+0.28% at 106 rows, -2.1% at 192). The only schedule difference left in source is the suspend-time hint on every
mbarrier wait.

## (b) N = 5120 singles (K = 6144 and K = 17408), 106 rows

| Dimension | Ours `fp8_a8_prefill_tma_mxf8` | NInfer K=6144 (`n5120_k6144.cu:36`) | NInfer K=17408 (`n5120_k17408.cu:38`) |
|---|---|---|---|
| Kernel | TMA, 64x128, 3 stages, 256 threads | `fp8_a8_mma_kernel` (cp.async) `Fp8A8T64R64K128`: 64x64, 2x2 warps, 3 stages, min 2 blocks/SM | TMA split-K `Small = SplitK<Tma<64,128,128,2,4,3,1>,170,4,8>` |
| Grid | 80 | 160 | 80 tiles; tail 80 <= 170/2 so all 80 split, parts = min(4, 136) -> 170 CTAs + reduce |
| K order | full K per CTA | full K per CTA | 2 parts per tile, FP32 partial sum then scale |
| Launches per 106-row prefill (nsys) | 72 at 32.4 us | 64 at 26.4 us | 8 at 57.8 us + 8 reduce |

**T64R64 routing at 106 / 192 rows (`fp8_prefill_tma.rs` `takes_n5120`):** it routes only `channels == 5120`,
`rows in 65..=128`, and `width` in the enabled set. At **106 rows** `k6144` routes the K=6144 projections to
`fp8_a8_prefill_tma_mxf8_t64r64` (160 CTAs) and `on` also routes K=17408. At **192 rows** it routes nothing in either
mode (192 is outside 65..=128), so every N=5120 projection keeps `t64r128` (120 CTAs). The seven-pair A/B
(`optin-seven-pair-ab-20261106.md`) ran at 2048/8192 rows, where it never routes, so it measured only the control.
At 106 rows the flag is unmeasured. The K=17408 split-K gap is not bit-identical and is out of scope here.

## (c) the 192-CTA vs 224-CTA projection: attention Q|gate (+K, V), K = 5120

At 106 rows a 192-CTA t64r128 grid is `2 x 12288/128`: the attention Q|gate single (N = 12288), 16 launches, one per
full-attention layer. NInfer has no N = 12288 projection. Its fused attention split `kFp8SplitN14336K5120`
(`linear/split/fp8/shapes/n14336_k5120/shape.cpp:27`, `kSplitRows<6144,1024,6144,1024>`) runs Q, K, gate and V as one
N = 14336 GEMM, and at 97..=128 rows it takes `Tma64x128` (`a8.cu:41`): `2 x 14336/128 = 224` CTAs. NInfer launches
224 because it fuses all four outputs into one 14,336-row grid. A different tile is not the reason.

| Dimension | Ours (Q single + K/V pair) | NInfer split N14336 |
|---|---|---|
| Launches per layer | 2: 192 CTAs (Q) + 32 CTAs (K/V pair) | 1: 224 CTAs |
| Schedule | t64r128, 3 stages, 256 threads | `<64,128,128,2,4,2,1>`, 2 stages, 288 threads, hinted waits |
| Raster | TokenFast per launch | TokenFast over the fused rows |
| Output | separate Q, K, V buffers | segmented output (Q, K, gate, V row ranges) |

Our `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on` already forms the 224-CTA grid with the S3 256-thread body: identical tokens
and 1.4-2.5% faster prefill at 106 rows (`fp8-prefill-large-20261013.md` diagnostic A/B), not promoted.

## Candidates (both default off, existing entry bodies untouched)

Device: new file `kernels/nvptx/fp8_a8_prefill_tma_ninfer.rs`, a `#[path]` child of `fp8_a8_prefill_tma_producer.rs`
(one two-line `mod` addition there). It restates the S2 producer body with a hinted `wait` and adds two entries:
`fp8_a8_prefill_tma_mxf8_pair_ninfer` (pair ABI) and `fp8_a8_prefill_tma_mxf8_triple_ninfer` (triple ABI). Launch
bounds: `ptx_launch_bounds/fp8_mainloop.rs::NINFER_KERNELS` at `.maxntid 288` / `.maxnreg 96`; `TRANSFORM_VERSION`
`fp8mainloop3` -> `fp8mainloop4`.

Host: new `stream_forward/fp8_prefill_tma/ninfer_schedule.rs`; call sites in `fp8_prefill_tma.rs` are one load, one
field, one line each in `pair_tile` and `triple_tile`.

- `MESH_SPECIALIZE_FP8_PREFILL_RASTER=off|ninfer`: at 65..=128 rows `pair_tile` returns the pair-ninfer entry
  (288 threads, 49,216 B) after the unchanged large-tile check. That is NInfer's `Tma64x128` window for the GDN input. It
  needs the default pair loaded and `PAIR_PRODUCER_S2` off; otherwise startup fails. Note on the name: NInfer's raster
  is TokenFast, the same as ours, so this flag does not change the raster. It ports the remaining schedule delta
  (2 stages, producer warp, hinted waits) under the requested name.
- `MESH_SPECIALIZE_FP8_PREFILL_N_TILE=off|ninfer`: at 97..=128 rows `triple_tile` returns the triple-ninfer entry
  instead of the S3 triple. It needs `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on`, which owns the arena lifetime extension
  and the reuse-input contract. The `triple_declines` large-tile guard still applies first.
- Unset, `off`: neither entry is loaded and `pair_tile` / `triple_tile` return exactly what they did before. Any
  other value, including non-Unicode, fails startup.

Bit identity: matrix selection (`owns`), TokenFast raster, TMA boxes, K-tile order `0..k/128`, the four K32 fragment
loads, the eight `mma_mxf8` per step into the same accumulators, and the `epilogue::Output` scale / BF16 / FP32 path
are the code of the S2 producer pair. That code is the S3 pair producer with `STAGES = 2`, and it was argued
bit-identical to the 256-thread pair, single and triple. The suspend hint changes only when a waiting thread re-polls,
never which phase completes or what data is read. The triple-ninfer output for Q equals `fp8_a8_prefill_tma_mxf8` and
for K/V equals the pair: same per-element chain, different block-to-matrix rebasing only. No split-K, no reordering.

## Local evidence (macOS arm64, 2026-11-07)

- NVPTX: `nightly-2026-09-25` `cargo build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target
  nvptx64-nvidia-cuda -Zbuild-std=core --release` with `-Ctarget-cpu=sm_120a` passed, with the same 7 pre-existing
  warnings. PTX `.version 8.7`, `.target sm_120a`. Both new entries: hot K-loop block 197 PTX lines with 32
  `mma.sync`, 24 `ldmatrix` (the default pair has 195 / 32 / 24, the S2 producer 196 / 32 / 24), 8 hinted `try_wait`
  sites, 0 `.local`. No ptxas on this host, so registers and spills are unmeasured.
- Host: `cargo check -p mesh-specialize --all-targets` (macOS), `cargo clippy -p mesh-specialize --all-targets
  --target x86_64-unknown-linux-gnu -- -D warnings` (covers the Linux-gated host and check modules), `cargo check -p
  xtask`, and `cargo test -p mesh-specialize --lib` on macOS (1236 passed, 0 failed, 1 ignored) all passed. The
  `ninfer_schedule` unit tests are Linux-gated and were compiled but not run.

## Checks (Linux + SM120 only, not yet run)

`cargo xtask specialize fp8-prefill-raster-check <probe args>`: the pair-ninfer entry vs `fp8_a8_prefill_tma_mxf8_pair`
for GDN qkv+z (10240+6144) and attention k+v (1024+1024), K=5120. `cargo xtask specialize fp8-prefill-n-tile-check`: the
triple-ninfer entry vs `fp8_a8_prefill_tma_mxf8` (Q) plus `_pair` (K/V), widths 12288/1024/1024, K=5120. Rows
{1, 64, 65, 106, 128, 129, 192, 512, 2048}, each once with unit scales and null FP32 planes and once with non-unit row
and weight scales and FP32 planes on (36 cases for raster, 18 for N-tile). Each output plane is a 0xa5-poisoned buffer
with 256-byte guards. A case passes only with 0 BF16 and 0 FP32 bit mismatches on every matrix, intact guards, finite
values, untouched null planes and no FP64 oracle failure. A run passes only when the prepared header is
`.maxntid 288, 1, 1` / `.maxnreg 96` and the driver resources show `local_bytes == 0` and `registers <= 96`.

## Expected gain (hypothesis, not measured)

- (a) The S2 producer already carries everything except the hint and measured +0.28% at 106 rows. The hint can only
  save issue slots of spinning waiters (warp 8 and the consumers, which share sub-partitions). Expect at most a few
  tenths of a percent of prefill. The 312 us gap is not explained by any source-level schedule difference found
  here. Next suspects need ncu: SASS scheduling of the hot loop (NInfer's `ldmatrix` immediates vs our per-fragment
  swizzle LOP3s, technique-diff delta 3), the epilogue's always-on token guard, and two-CTA residency.
- (b) No change. T64R64 `k6144` / `on` at 106 rows is the measurement to run (it already exists).
- (c) The S3 triple already measured 1.4-2.5% faster at 106 rows. N-tile adds the two-stage/producer/hint schedule on
  the same 224-CTA grid, and the 192-row S2 pair loss (-2.1%) suggests that schedule can also lose, so it is limited
  to 97..=128 rows. Expect it near the S3 triple, within +/-0.5%.

## Not done

ptxas resources, both GPU checks, compute-sanitizer (memcheck, synccheck, racecheck, initcheck), nsys per-launch at
106 rows with 7 alternating pairs, and token identity.

## Opt-in launch bounds for the default entries (`MESH_SPECIALIZE_FP8_PREFILL_BOUNDS`, 2026-11-07)

CPU-only ptxas probe (sm_120a, -O3, current PTX; evidence root `launch-bounds-probe-swiglu-fp8-galaxy-20261107-v1`):
`fp8_a8_prefill_tma_mxf8_pair` with no header uses 78 registers with median LDSM-to-QMMA distance 5 (min 1); with
`.maxntid 256, 1, 1` and `.minnctapersm 1` injected it uses 93 registers, 0 spill, median 17 (min 5). NInfer's
equivalent kernel (288 threads, `__launch_bounds__`) measures median 14 (min 6). The entries take 74,816 B of dynamic
shared, so they already run 1 CTA/SM and the header costs no occupancy. `MESH_SPECIALIZE_FP8_PREFILL_BOUNDS=on`
(process-fixed, strict `off|on`, default `off`) makes `Module::load` insert that header into
`fp8_a8_prefill_tma_mxf8`, `_pair` and `_triple` only (`ptx_launch_bounds/fp8_prefill_bounds.rs`, transform
`...-downua-fp8bounds-v1`); with it off `prepare_ptx` is byte-identical to before, and the producer, S2 and NInfer
entries keep their own headers. `cargo xtask specialize fp8-prefill-bounds-check <probe args>` loads each entry with
and without the header and requires bitwise BF16/FP32 equality over the pair check's rows for GDN qkv+z, attention k+v,
N=5120 at K=6144/17408 and the Q/K/V triple, reporting registers, local bytes and the applied header for both.

GPU result (flag-batch-galaxy-20261107-v8, Carrack RTX 5090): `fp8-prefill-bounds-check` passed 10 of 10 plain runs and was
clean under memcheck, synccheck and racecheck. In 7 alternating, token-identical pairs per cell, the `fp8lb` prefill medians
against base were 0.9976 (7/7 faster) at bf16/106, 0.9979 (7/7) at fp8/106, 0.9999 at bf16/512 and 0.9999 at fp8/512. That is a
consistent 0.2% gain at short prompts and neutral at 512. Combined with `FP8_PREFILL_TRIPLE` (`lbcombo`, which also sets
`PREFILL_LAUNCH_BOUNDS`), the medians were 0.9797 at bf16/106 and 0.9786 at fp8/106, against 0.9816 and 0.9805 for TRIPLE
alone. Status: qualified opt-in, default off; promoting it to the default needs a policy decision and the full gates.

## Opt-in launch bounds for the default NVFP4 down and FP8 SwiGLU (`MESH_SPECIALIZE_PREFILL_LAUNCH_BOUNDS`, 2026-11-07)

CPU-only ptxas probe (sm_120a, -O3, current PTX; evidence root `launch-bounds-probe-wide-galaxy-20261107-v1`): the
default NVFP4 down `nvfp4_a4_linear_add_prefill_t32ldm_r128` has no header and uses 72 registers with median
LDSM-to-OMMA distance 6; with `.maxntid 256, 1, 1` and `.minnctapersm 1` it uses 90 registers, 0 spill, median 12,
equal to NInfer's 12 (its 40x4 grid at 106 rows is 160 CTAs, already 1 CTA/SM). `fp8_a8_swiglu_prefill_mxf8` has no
header and uses 72 registers, median 6 (min 1); with `.maxntid 256, 1, 1` and `.minnctapersm 2` it uses 95 registers,
0 spill, median 11 (min 5). It takes 49,152 B static shared, so `.minnctapersm 2` is chosen to keep 2 CTAs/SM possible
(95 x 256 x 2 = 48,640 registers). `MESH_SPECIALIZE_PREFILL_LAUNCH_BOUNDS=on` (process-fixed, strict `off|on`,
default `off`) makes `Module::load` insert those headers into these two entries only
(`ptx_launch_bounds/prefill_launch_bounds.rs`, transform `...-fp8bounds-prefillbounds-v1`); with it off
`prepare_ptx` is byte-identical to before, `MESH_SPECIALIZE_FP8_PREFILL_BOUNDS` is unchanged, and the static-K
`_k17408`/`_ua` down entries keep their `nvfp4_down_ninfer` header. `cargo xtask specialize
prefill-launch-bounds-check <probe args>` loads each entry with and without the header and requires bitwise BF16
equality: the down entry at N=5120, K=17408 over rows {1, 31, 32, 33, 64, 106, 128, 129, 192, 512, 2048} plus in-place
residual at 33/106/2048, and the SwiGLU at N=17408, K=5120 over rows {1, 64, 65, 106, 128, 129, 192, 512, 2048}. It
reports registers, local bytes and the applied header for both builds.

GPU result (flag-batch-galaxy-20261107-v8): `prefill-launch-bounds-check` passed 10 of 10 plain runs and was clean under all
three sanitizers. With the header applied, the down entry is bit-identical in all 23 cases, including in-place, at 90 registers
(72 without), 0 local and max 256 threads, and the SwiGLU `(256,2)` header is applied. The `plb` arm's prefill medians were
0.9999 at bf16/106, 1.0000 at bf16/512, 0.9996 at fp8/106 and 0.9999 at fp8/512, all token-identical. The NInfer-like
LDSM-to-MMA distance restored by the header does not change end-to-end prefill. Status: correct, neutral on speed, default off.

## GPU result (2026-11-07, flag-batch-galaxy-20261107-v8): DISQUALIFIED

`fp8-prefill-raster-check` (`fp8_a8_prefill_tma_mxf8_pair_ninfer`) failed 6 of 10 plain runs and `fp8-prefill-n-tile-check`
(`fp8_a8_prefill_tma_mxf8_triple_ninfer`) failed 7 of 10. Both fail memcheck while synccheck and racecheck pass. The S2
positive control in the same batch failed 7 of 10, which confirms that 10 repeats detect this defect. This is the same nondeterminism as the S2 pair producer
(`fp8-pair-producer-s2-20261107.md`). Both entries reuse that two-stage, 49,216 B body, which runs 2 CTAs/SM. The
mbarrier suspend hint does not change it. Neither NInfer-schedule entry should be used. A two-stage producer pair
needs a fix for the co-residency defect first (see the S2 finding's discriminating tests).
