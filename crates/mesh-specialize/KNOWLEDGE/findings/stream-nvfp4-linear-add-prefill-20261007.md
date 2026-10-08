# NInfer NVFP4 A4 linear-add prefill for the MLP down projection (2026-10-07)

Port of NInfer's residual-add epilogue (`src/ops/linear_add/nvfp4/nvfp4_linear_add_a4.cu`,
`LinearResidualAddEpilogue`) onto our A4 prefill GEMM as Rust NVPTX:
`kernels/nvptx/nvfp4_a4_linear_add.rs` and `nvfp4_a4_linear_add/epilogue.rs` (`nvfp4_a4_linear_add_prefill`), host
`src/kernels/cuda/stream_forward/nvfp4_linear_add_prefill.rs`.

xtask d33b2840, PTX 7fe94656. Carrack GPU0 (RTX 5090).
Evidence: [stream-nvfp4-linear-add-20261007](../evidence/stream-nvfp4-linear-add-20261007/).

## What changed

| Env | Default | Alternative | Applies to |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_NVFP4_LINEAR_ADD_PREFILL_SCHEDULE` | `ninfer` | `split` | NVFP4 MLP down projection (5120 x 17408) after the fused SwiGLU, 9 to 2048 rows |

Before, NVFP4 layers ran `nvfp4_a4_prefill` (BF16 values plus FP32 raw) and then `residual_add_bf16`. The fused
kernel keeps the same main loop (256 x 128 tile, cp.async staging, 82,944 B dynamic shared memory, 256 threads, grid
`[n/128, ceil(m/256)]`) and replaces the epilogue: `bf16_rne(add.rn(mul.rn(acc, global_factor), residual))`, written
straight into the hidden state. No raw output. 255 registers, no spill, no stack, same as `nvfp4_a4_prefill`.

NInfer adds the residual in FP32 and rounds once; the old path rounded the projection to BF16 before the add.
Results change, so the default went through the decode-mode quality gate.

The attention and GDN output projections already fold the residual into `residual_norm`, and FP8 layers already use
`fp8_linear_add`, so this increment only covers the 56 NVFP4 down projections.

## Correctness

Token trial (256 greedy outputs, forward and reverse order): `split` reproduces the previous default exactly
(story-128 `1bd459bd`, pg19-512 `9ef91002`). `ninfer` diverges and is deterministic across rounds (story-128
`c9852b0c`, pg19-512 `1e256368`). No degeneration.

Decode-mode score, control `score-decode-20261003-a/control`, two candidate records, `compare_scores.py
--decode-only --repeat --ninfer`: **PASS** ([cmp-linadd.json](../evidence/stream-nvfp4-linear-add-20261007/cmp-linadd.json)).

| Gate | Value | Threshold |
| --- | --- | --- |
| NLL increase overall | -0.352% | <= 0.5% |
| chinese_reference / english_long_form / english_reference / ninfer_code | -0.569% / -0.310% / -0.145% / -0.423% | <= 1.0% each |
| Targets losing > 2 nats | 0.0203% | < 0.1% |
| NLL vs NInfer BF16 KV | -0.313% | <= +0.1% |
| Full-logit determinism | identical score hashes across both records | equal |

Long window rows not run (scorer has no support).

compute-sanitizer on story-128 (kernel filter `nvfp4_a4_linear_add_prefill`): memcheck 0 errors, synccheck 0 errors.
racecheck 0 hazards (0 errors, 0 warnings) in the same batch.

## Performance

Prefill tok/s, 256 outputs (story-128, pg19-512) and 2048-row chunks with 32 outputs (wiki-2k, pg19-8k):

| Prompt | `split` (previous default) | `ninfer` | Change |
| --- | --- | --- | --- |
| story-128 (106 tokens) | 2047-2050 | 2029-2030 | -1% |
| pg19-512 | 4808-4810 | 4800-4817 | 0% |
| wiki-2k | 5691-5699 | 5742-5749 | +1% |
| pg19-8k | 5394-5397 | 5436-5439 | +1% |

Decode is unchanged. pg19-8k chunk tokens are identical between schedules; wiki-2k tokens diverge.

The port is close to perf-neutral. It removes 56 `residual_add_bf16` launches and the FP32 raw write, but the GEMM
itself dominates: `nvfp4_a4_linear_add_prefill` takes 18.1 ms over 56 launches against 17.9 ms for the
`nvfp4_a4_prefill` it replaced. It is kept as the default under the merge policy (NInfer runs it by default, gate
passes).

## Profile after the port

pg19-512: 1254 launches, 108.8 ms (1310 and 109.1 ms before). story-128: 54.3 ms.

| Kernel | Grid | Launches | ms | Share |
| --- | --- | --- | --- | --- |
| `nvfp4_a4_swiglu_prefill` | [272,2,1] | 56 | 21.2 | 19.5% |
| `nvfp4_a4_linear_add_prefill` | [40,2,1] | 56 | 18.1 | 16.7% |
| `nvfp4_quantize_bf16` (down input) | [557056] | 56 | 14.9 | 13.7% |
| `fp8_a8_prefill_ninfer` | [320] | 72 | 8.2 | 7.5% |
| `fp8_a8_prefill_ninfer` | [640] | 48 | 7.5 | 6.9% |
| `fp8_a8_prefill_ninfer` | [384] | 48 | 5.7 | 5.2% |
| `mlp_silu_product` (FP8 layers) | [34816] | 8 | 4.9 | 4.5% |

The A4 GEMMs and the down-input quantize are now about half the prefill time. The next gains are in the GEMM
schedules (NInfer uses TMA A4 at 256+ tokens and several tile shapes) and in quantizing the down input inside the
SwiGLU epilogue.
