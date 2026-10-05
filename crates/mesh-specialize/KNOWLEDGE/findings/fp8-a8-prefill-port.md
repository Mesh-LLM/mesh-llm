# NInfer A8 prefill port

Status: default since 2026-10-05. Built (PTX 5ab84735, 0 spills), Carrack native tests
791+27 pass, token-identical to the previous default kernel in every timing run; see
[portssplit qualification](portssplit-qualification-20261003.md) for timings. No
standalone oracle check or sanitizer run yet. The worker notes below describe the source.

Source: Apache-2.0 NInfer e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
`src/ops/linear/fp8/fp8_a8_mma.cuh`, `fp8_schedule.cuh`, `fp8_instances.cuh`,
and `shapes/`. The selected instance is `Fp8A8T64R128K128`, 64 token rows,
128 output columns, K128, two token warps and four output warps, two stages,
cg activation/weight copies, ping-pong fragments, TokenFast raster. One fixed
schedule is ported, not the pinned source's full per-row tile dispatch table.

## Entry and ABI

`fp8_a8_prefill_ninfer(a: *const u8, w: *const u8,
row_scales: *const f32, weight_scales: *const u16, out: *mut u16,
unrounded: *mut f32, m: u32, n: u32, k: u32)`.

Same argument order/types as `fp8_prefill_native`. E4M3FN A `[m,k]`, E4M3FN
row-major weight `[n,k]`, FP32 activation scales `[m]`, BF16 weight scales `[n]`,
BF16/FP32 outputs `[m,n]`. A, W, and BF16 output require 16-byte alignment.
Grid `[n/128 * ceil(m/64),1,1]`, block `[256,1,1]`, static shared 49,152 bytes,
dynamic shared zero. Two A stages use 16,384 bytes; two W stages use 32,768.
After draining and synchronizing the mainloop, BF16 epilogue reuses this storage
with stride 136 elements, consuming 17,408 bytes. Tail tokens zero-fill from an
in-bounds row-zero source and guard both scale reads and global stores.

## Selection

`MESH_SPECIALIZE_FP8_PREFILL_SCHEDULE=native` is default; `ninfer` opts in.
Empty, non-Unicode, or unknown values are errors. Handle resolution occurs only
for `ninfer`. Arithmetic compatibility is limited to `native-prefill` and
`native-prefill-audit`; exact/A16/head/short-K64 profiles keep their existing path.

Host rows are 9..2048, with the pinned shapes' A8 crossovers:

| N | K | Minimum admitted rows |
| --- | --- | --- |
| 14336 | 5120 | 12 |
| 16384 | 5120 | 11 |
| 34816 | 5120 | 9, runtime lower bound; pinned A8 crossover is 5 |
| 5120 | 17408 | 25 |
| 5120 | 6144 | 25 |

The kernel uniformly skips unsupported dimensions. Host rejects inadmissible
dimensions/alignment before launch and preserves the existing fallback schedule.
Rows 9..15 admitted above explicitly select prefill instead of the existing
Exact4/Verify branch. Rows >=16 replace native prefill GEMM only. Decode,
NVFP4, quantization, residuals, and output head N248320 remain unchanged.

## Numerics and limits

Reuse `fp8_quantize_bf16`: the format matches NInfer, contiguous E4M3 codes
and one FP32 max-abs/448 scale per token, not group scales. The quantizer is
deliberately unchanged to isolate the GEMM schedule against current native.
It is not bit-identical to NInfer's quantizer: ours uses RN value/scale and
scale one for zero rows, while NInfer uses value times reciprocal scale and
scale zero for zero rows. Both encode finite E4M3 nearest-even; reciprocal
rounding can change boundary codes, and zero-row scale metadata differs.

GEMM keeps ascending K32 MMA accumulation and `(acc*row_scale)*BF16(weight_scale)`
with explicit FP32 RN multiplies, then BF16 RNE. On identical codes/scales it
targets the current default native arithmetic. Neither bit equality nor an error
bound is established without GPU comparison. This is not the short-K64 partial
sum arithmetic profile and is not an exact integer-dot kernel.

All fragment and accumulator array indices are literal, including epilogue
stores. Check generated PTX for `.local`, `ld.local`, and `st.local`; constant
indices prevent the prior dynamic-index mechanism but do not prove no JIT spill.
Rust has no equivalent launch-bounds occupancy directive here. Parent must check
registers, static shared memory, occupancy, and pipeline scheduling, then compare
native and independent logical-dot outputs on every admitted shape with tails
9/11/12/25/63/65/127/129/2047/2048 as applicable. Run memory/race/sync sanitizers,
same-profile determinism, whole-model score gates, and matched prefill benchmarks.
No model throughput or quality claim follows from this source delivery.
