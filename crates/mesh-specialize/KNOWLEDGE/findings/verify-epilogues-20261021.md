# Default-off verify epilogues

## Source comparison and implementation

Read-only reference pin is NInfer d44ab584. The baseline linear/MLP bucket is
12.74 ms per MTP4 round, from `mtp-verify-linear-breakdown-20261016.md`.

`MESH_SPECIALIZE_VERIFY_DOWN_ADD=off|on`, default off, selects
`nvfp4_verify_down_add` for admitted NVFP4 K17408 verify rows 2..5. It uses the
exact small-T schedule in `linear_add/nvfp4/nvfp4_linear_add_small_t.cu`:
four warps, one warp per row group, two rows per warp, sixteen values per lane,
one accumulator chain, exact-token token-packed activations, direct scales,
row-contiguous grid, one phase unroll. Alpha is folded into each K16 coefficient.
The epilogue adds the BF16 residual to the FP32 reduction, then rounds once.
Expected gain is the earlier 0.15-0.16 ms/round estimate, not a measurement.

`MESH_SPECIALIZE_VERIFY_FP8_SWIGLU=off|on`, default off, selects
`fp8_verify_swiglu_w4s1` for FP8 K5120 verify rows 2..5. The most useful gap is
the fused gate/up SiLU epilogue and the four-warp, one-stage sliced-K schedule
in `linear_swiglu/fp8/fp8_linear_swiglu_a16.cu`. The existing paired entry uses
sixteen warps and writes separate gate/up BF16 and FP32 planes before a second
activation launch. The candidate loads eight gate and eight up rows together,
keeps both projections in FP32, and writes only the final BF16 activation.
At T4 NInfer also offers a token-packed SIMT variant; this candidate uses the
matrix path's sliced `<8,4,1>` schedule uniformly for admitted verify rows.
Expected gain remains 0.10-0.14 ms/round, not a measured ranking or speed claim.

The NVFP4 T3..T8 SwiGLU `<8,8,2>` schedule already matches our dominant
`nvfp4_swiglu_small_t_w8s2_ninfer_silu` path. NInfer's `linear_pair/` contains
Q8 implementations, not an FP8 small-T alternative. GDN input joined projections
and FP8 K6144/K17408 outputs remain separate candidates; they are not modified.
The combined hypothesis is roughly 0.25-0.30 ms/round, subject to paired timing.

## Arithmetic and lifetime contracts

Both candidates are **CHANGED**, requiring the NLL quality gate. C1 changes
sliced-K MMA to SIMT accumulation and removes the intermediate BF16 projection
rounding. The control does `bf16(bf16(projection)+residual)`, while C1 does
`bf16(projection+residual)`. C2 changes split-K order, removes gate/up and SiLU
BF16 roundings, and uses FP32 NInfer SiLU. Neither can claim exact tokens.

Off preserves dispatch, arithmetic, and planner intervals. On extends only the
fused input's lifetime through the template output step to prevent arena aliasing.
New selectors are process-fixed and reject empty, unknown, or non-Unicode values.
Run reports expose both selections, symbols, and dispatch counters under verify
schedule `epilogues`. Counts include capture and exclude graph replays.

## Qualification

`xtask specialize verify-down-add-check` and `verify-fp8-swiglu-check` both run
the independent FP64 decoded projection oracle and epilogue bounds for both
candidates, rows 2..5 and N8/N24/N128 at the real K values. They check signed
operands, multiple CTAs, finite outputs, guard words, poison replacement, and
two identical launches. The oracle is not derived from the device implementation.
Host tests exercise selectors, fixed failure caching, rounding, and lifetime edits.

GPU operator execution, ptxas/register/spill validation, sanitizers, model NLL,
acceptance, graph/eager token checks, paired performance, and peak memory are
NOTRUN locally. No SSH or GPU use is authorized. See the external `lanes/L4.md`
for exact local commands, exit codes, PTX counts, and Carrack qualification commands.
