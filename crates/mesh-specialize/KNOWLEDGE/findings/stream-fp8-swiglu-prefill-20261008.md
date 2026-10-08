# NInfer FP8 A8 SwiGLU prefill for the FP8 MLP layers (2026-10-08)

Port of NInfer's fused FP8 SwiGLU (`src/ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu`,
`SwiGluTokenMajorMmaRows` and `SwiGluTokenMajorMmaEpilogue`) onto our A8 prefill GEMM as Rust NVPTX:
`kernels/nvptx/fp8_a8_swiglu.rs` and `fp8_a8_swiglu/{staging,epilogue}.rs` (`fp8_a8_swiglu_prefill`), host
`src/kernels/cuda/stream_forward/fp8_swiglu_prefill.rs`.

xtask fa88a497, PTX f2cb68bc. Carrack GPU0 (RTX 5090).
Evidence: [stream-fp8-swiglu-20261008](../evidence/stream-fp8-swiglu-20261008/).

## What changed

| Env | Default | Alternative | Applies to |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_FP8_SWIGLU_PREFILL_SCHEDULE` | `ninfer` | `split` | FP8 MLP gate/up (17408 x 5120, layers 56-63), 9 to 2048 rows |

Before, the eight FP8 layers ran two `fp8_a8_prefill_ninfer` launches (gate, up) and `mlp_silu_product`. The fused
kernel quantizes the MLP input once and reads gate and up weights from their separate tensors with NInfer's
warp-half row mapping: each warp owns 16 output channels, its first 16 local rows are gate rows and the last 16 the
matching up rows. Tile 64 tokens x 64 channels, 256 threads, 49,152 B static shared memory, grid
`[(n/64) * ceil(m/64)]`. Epilogue: gate and up scaled as in `fp8_a8_prefill_ninfer`, FP32 SiLU
(`x / (1 + 2^(-x log2 e))` with `ex2.approx`), one product, one BF16 rounding, BF16 activation only. 72 registers,
no spill, no stack.

The FP8 down projection keeps its existing path (`fp8_linear_add` when admitted, else projection plus residual add).
Conv and gated-norm schedule resolution moved into `resolve` helpers in their modules to keep the function table
under the clippy line limit; behaviour is unchanged.

## Correctness

Token trial (256 greedy outputs, forward and reverse order): `ninfer` and `split` produce identical tokens on both
prompts (story-128 `c9852b0c`, pg19-512 `1e256368`), the same as the previous default. 2048-row chunk runs are also
token-identical (wiki-2k `e37a4dd8`, pg19-8k `ed431be0`). The arithmetic still differs (no BF16 rounding of gate and
up), so the default went through the decode-mode quality gate.

Decode-mode score, control `score-decode-20261003-a/control`, two candidate records, `compare_scores.py
--decode-only --repeat --ninfer`: **PASS** ([cmp-fsw.json](../evidence/stream-fp8-swiglu-20261008/cmp-fsw.json)).

| Gate | Value | Threshold |
| --- | --- | --- |
| NLL increase overall | -0.348% | <= 0.5% |
| chinese_reference / english_long_form / english_reference / ninfer_code | -0.565% / -0.302% / -0.136% / -0.446% | <= 1.0% each |
| Targets losing > 2 nats | 0.0244% | < 0.1% |
| NLL vs NInfer BF16 KV | -0.309% | <= +0.1% |
| Full-logit determinism | identical score hashes across both records | equal |

Long window rows not run (scorer has no support).

compute-sanitizer on story-128 (kernel filter `fp8_a8_swiglu_prefill`): memcheck 0 errors, synccheck 0 errors.
racecheck 0 hazards (0 errors, 0 warnings) in the same batch.

## Performance

Prefill tok/s, 256 outputs (story-128, pg19-512) and 2048-row chunks with 32 outputs (wiki-2k, pg19-8k):

| Prompt | `split` (previous default) | `ninfer` | Change |
| --- | --- | --- | --- |
| story-128 (106 tokens) | 2188-2189 | 2241-2242 | +2% |
| pg19-512 | 5796-5835 | 6196-6224 | +7% |
| wiki-2k | 7232-7241 | 7793-7811 | +8% |
| pg19-8k | 6763-6766 | 7244-7253 | +7% |

Decode unchanged (62.2-62.3 tok/s at 256 outputs).

## Profile after the port

pg19-512 prefill: 1230 launches, 84.95 ms (was 1254 launches, 90.3 ms). `fp8_a8_swiglu_prefill` grid [2176], 8
launches, 3.71 ms; `mlp_silu_product` and the FP8 gate/up GEMMs ([1088]) are gone.
