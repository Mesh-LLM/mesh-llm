# Stream verify small-T projections (NInfer A16 sliced-K, opt-in)

Status: default since 2026-10-05. Built PTX 8a403edb (0 `.local` in all four kernels). On Carrack,
speculative decode with the native MTP draft keeps `verify_argmax_chain_equal` true in every run and now
beats plain decode at three of four points. Ordinary 2..=5-row forwards also take this path. Those results
predate the FP8 SIMT M=2..4 port (see "SIMT M=2..4 port"), which is now default and replaces sliced-K for FP8
at 2..=4 rows. No standalone oracle check or sanitizer run on these kernels yet.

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

## SIMT M=2..4 port

Default since 2026-10-05 (built, GPU-run; see "SIMT GPU results"). `kernels/nvptx/a16_verify/simt.rs` ports `fp8_a16_simt_kernel`
(`linear/fp8/fp8_a16_simt.cuh:48-250`, unpaired identity finish `:228-249`) as eight exact-token
entries. Every instance has 8 warps, one accumulator chain, phase unroll 1 and one token tile, and
`row_begin = block * 8 * R + warp * R`. Per `32 * V`-value K phase, each lane loads `V` E4M3 codes
for each of its `R` rows and `V` BF16 activations for each token. Token-packed entries load the
activations from global memory; shared-phase entries stage the phase into static shared memory
between two CTA barriers. The pair loop then decodes each row's E4M3 pair and, for each token and
row, applies `fma(w.x, a.x)` then `fma(w.y, a.y)` to the single chain. The finish adds the chain to
`0`, runs a down-shuffle warp reduction (16..1), multiplies once by the BF16 row scale, and stores
token-major BF16 plus an FP32 raw plane, the same ABI as `fp8_a16_small_t_*`. Accumulators are
`[[f32; T]; 2]` indexed only by unrolled constant-trip loops.

Host: `verify_schedule::simt_fp8` maps `(K, N, T)` to the instance NInfer runs, recognizing the
joined parent by the split matrix's channel count. `admit_fp8` tries it first for 2..=4 rows. 5 rows
and unlisted 2..=4 shapes keep the sliced-K admission, and `baseline` admits nothing.

| Stream site (N x K) | T=2 | T=3 | T=4 | NInfer source |
| --- | --- | --- | --- | --- |
| GDN qkv 10240, z 6144 (x 5120) | `r2v16s_t2` | `r2v16s_t3` | `r2v16s_t4` | `gdn_input_proj/fp8/fp8_gdn_input_matrix.cu:17-28,59-61`; same schedule as `fp8_gdn_conv_fused.cu:42-47` |
| attention q+gate 12288, k/v 1024 (x 5120) | `r2v16p_t2` | `r2v16s_t3` | `r2v16s_t4` | `attn_input_proj/fp8/fp8_attn_input_small_t.cu:21-29` (A16 path) |
| FP8 MLP gate/up 17408 (x 5120) | `r2v16s_t2` | `r2v16s_t3` | `r2v8p_t4` | `linear_swiglu/fp8/fp8_linear_swiglu_a16.cu:23-29` (A16 path) |
| attn/GDN out, FP8 MLP down (5120 x 6144 / 17408) | `r1v16p_t2` | `r1v16p_t3` | `r1v16p_t4` | `linear_add/fp8/fp8_linear_add_a16.cu:20-29`, `fp8_linear_add_plan.cpp:35` |
| head 248320 x 5120 | sliced-K | sliced-K | sliced-K | `linear/fp8/shapes/n248320_k5120.cu:22-27` (no SIMT) |

Remaining differences from NInfer: the stream computes the attention q+gate and k/v matrices
separately (NInfer runs one [14336,5120] parent). That is the same per-row arithmetic over a different
row partition. The FP8 SwiGLU here is unpaired (gate and up are separate launches followed by the
existing SiLU product launch, not `Fp8SwiGluRows`). Linear-add sites store the projection, and the
residual add stays a separate launch, so the NInfer fused epilogue `fma(total, scale, residual)` is
not reproduced. NInfer's AllowA8 policy runs A8 for attention input at T>=5 and FP8 SwiGLU at T=3..4.
The stream uses the A16 SIMT kernels there, which are NInfer's `A16Only` choice. NVFP4 is unchanged:
NInfer's NVFP4 down 2..=5 and SwiGLU T=2 SIMT (`nvfp4_linear_add_small_t.cu`,
`nvfp4_linear_swiglu_small_t.cu:26-39`) read the M128x4 scale swizzle and are not ported. Numerics
differ from sliced-K: one FP32 chain per lane in K order plus a warp tree, instead of BF16 MMA fragments
with an in-CTA split-K. Values are expected to agree within FP32 accumulation error but are not
bit-identical.

Report: `report["verify_schedule"]["selected_fp8_simt"]` holds per-entry host selection counts.

## Untested / next steps

1. Build (host and NVPTX), inspect PTX for `.local` depots and registers: W16 entry has 512 threads, so
   the JIT must stay at or below 128 registers; no `__launch_bounds__` equivalent exists.
2. Standalone check against an FP64 dot reference for rows 2..=5 (all four entries, tail columns
   zero-filled, N/K from the real shapes); no per-kernel oracle exists yet.
3. Whole-model: `MESH_SPECIALIZE_VERIFY_SCHEDULE=ninfer` verify-check for token equality, then verify-forward
   timing against the 40-60 ms baseline. No timing is claimed here.
4. If sliced-K at 2..=4 rows loses to the baseline, port NInfer's SIMT small-T kernels.

## SIMT GPU results (2026-10-05)

PTX `0cd1f4ca`, all eight SIMT entries 0 `.local` after replacing loop-indexed accumulators with
const-generic pair/token/row steps (the first build spilled 34-165 local refs per entry). xtask
`253f757b`, Carrack native tests 840+27 pass. Trial `spec-simt-20261005-l`
(`evidence/stream-verify-simt-20261005/`), no MESH_SPECIALIZE env, 256 outputs:

| Prompt | Depth | Accepted | Plain tok/s | Spec tok/s SIMT | Spec tok/s sliced-K (graph auto) |
|---|---|---|---|---|---|
| story-128 | 1 | 100/155 | 62.37 | 64.89 | 66.51 |
| story-128 | 4 | 138/465 | 62.35 | 58.55 | 58.86 |
| pg19-512 | 1 | 118/136 | 62.20 | 73.59 | 73.48 |
| pg19-512 | 4 | 177/309 | 62.21 | 88.15 | 88.52 |

`all_passed` and `verify_argmax_chain_equal` hold in every run and `selected_fp8_simt` is nonzero.
Net -2.4% to +0.1% against the sliced-K default. Kept as default because NInfer runs SIMT at
M=2..4; tuning against `fp8_a16_simt.cuh` is the next step. No oracle check or sanitizer run yet.

## Standalone oracle check `verify-small-t-check`

Status: run 2026-10-05 on Carrack (xtask 83c8f168, PTX 0cd1f4ca), trial `evidence/stream-verify-oracle-20261005/san-verify-20261005-a`. All 31 cases pass: every raw output within its bound, BF16 equals RNE(raw), guards intact, repeat launches bit-identical. Worst error-to-bound ratio is 0.51 (`nvfp4_swiglu_small_t_w8s2`, 4 tokens); every projection kernel stays well inside. compute-sanitizer memcheck and synccheck report 0 errors and racecheck 0 hazards, filtered to the small-T and SIMT kernels. Synthetic operands only; the Tensor Core error model is an assumption. No kernel or selection change.

`xtask specialize verify-small-t-check --ptx PATH --device ORDINAL --output NEW_FILE` (SM120 only)
writes report kind `verify-small-t-probe`. Code: `src/kernels/cuda/verify_small_t_trial.rs` plus
`bound.rs`, `fixture.rs`, `launch.rs`. Public entry: `kernels::stream_verify_check::verify_small_t_trial`.
Oracle: `reference/stream_verify_small_t.rs`. It decodes BF16, E4M3FN (`projection_reference::decode`),
E2M1 and row-major E4M3 K16 group scales from their fields and returns the FP64 scaled dot and the
FP64 `|scale| * sum |a_j w_j|` for each token-major output.

Cases: SplitMix64 synthetic operands with mixed signs. E4M3 weights range from zero through subnormals
to 15, BF16 row scales are nonzero and mixed-sign, and every E2M1 nibble appears. N uses several CTAs
(48 for 16-row CTAs, 24 for 8-row CTAs). Every entry requires `N % rows_per_cta == 0`, so a partial
tail CTA is not admissible. Coverage:

- `fp8_a16_small_t_w16s1`: K 5120, T 2..5.
- `fp8_a16_small_t_w8s2`: K 6144 and 17408, T 2..5.
- `nvfp4_a16_small_t_w4s2`: K 17408, T 2..5, alpha 2^-7.
- `nvfp4_swiglu_small_t_w8s2`: K 5120, 24 channels, T 2..5, alphas 2^-6 and 2^-5.
- `r2v16s_t2/t3/t4`, `r2v16p_t2`, `r2v8p_t4`: K 5120, each at its own T.
- `r1v16p_t2/t3/t4`: K 6144 and 17408, each at its own T.

Bound: every product is exact in FP32, so only the additions and the final scale multiply round. For
each output, `|raw - oracle| <= (gamma(c) + K * 2^-52) * |scale| * sum |a_j w_j|`, where
`gamma(c) = c eps / (1 - c eps)`, `eps = 2^-23` (Higham 4.2-4.3; eps rather than u covers a truncating MMA
accumulator), and `K * 2^-52` covers the FP64 oracle. The depth `c` is:

- Sliced-K: `K / W + W / 2 + 1`. Each warp's MMA chain counts one m16n8k16 as 16 additions, then the
  split-K tree, then the scale.
- SIMT: `K / 32 + 7`. That is the lane FMA chain, the add to zero, five shuffle adds, and the scale.

SwiGLU has no raw plane. Its BF16 output is checked against both projection bounds propagated through
SiLU (slope <= 1.1) and the FP32 product, plus 2^-8 relative for the BF16 store and one FP32 minimum
normal.

Other conditions: plain entries' BF16 must equal RNE(raw), and every value must be finite. Output
planes are poisoned with `0xff` (NaN); no output word may keep its poison and the 64 guard words past
the extent must stay unchanged. Two launches must be bitwise identical. The per-case report gives
kernel, n, k, tokens, c, max error, bound, error/bound, the flags and `passed`; the top level gives
`all_passed` and function resources. A failure exits nonzero through `run_probe`.

Risks: the bound for the MMA path assumes hardware accumulation error no worse than sequential FP32
additions with `eps = 2^-23`. If that model is wrong for SM120 BF16 MMA, the check reports a
spurious failure rather than a pass, and it needs a hardware-measured `c`. The SiLU bound relies on
`kernels/nvptx/silu.rs` being within 1 FP32 ulp, which its own exhaustive BF16 test covers.
