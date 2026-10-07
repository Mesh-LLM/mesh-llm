# NInfer NVFP4 A4 SwiGLU prefill (2026-10-06)

Port of NInfer e31bc99b `src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4.cu` with
`token_major_mma_epilogue.cuh`, as Rust NVPTX `kernels/nvptx/nvfp4_a4_swiglu.rs` and
`nvfp4_a4_swiglu/{staging,epilogue}.rs`. The A4 main loop and staging helpers are shared with
`nvfp4_a4_prefill` (visibility changes only). Host wiring: `src/kernels/cuda/stream_forward/nvfp4_swiglu_prefill.rs`.

xtask e356ab87, PTX 87973e67. Carrack GPU0 (RTX 5090).
Evidence: [stream-nvfp4-swiglu-20261006](../evidence/stream-nvfp4-swiglu-20261006/).

## What changed

`MESH_SPECIALIZE_NVFP4_SWIGLU_PREFILL_SCHEDULE`, default `ninfer`, alternative `split`.

Before, each NVFP4 MLP layer quantized the input twice, ran gate and up as two `nvfp4_a4_prefill` launches with
BF16-rounded outputs, then `mlp_silu_product`. Now one `nvfp4_quantize_bf16` and one fused launch write the BF16
activation directly:

| Kernel | Grid | Threads | Shared memory | Registers |
| --- | --- | --- | --- | --- |
| `nvfp4_a4_swiglu_prefill` | [n/64, ceil(rows/256)] | 256 | 82,944 B dynamic | 255, no spill, no stack |

Row mapping follows NInfer: each CTA stages 128 weight rows as two 64-row warp blocks, the first half of each from
`gate_proj` and the second half from the matching `up_proj` rows, so a CTA produces 64 output channels. This crate
keeps gate and up as separate tensors, so staging gathers from two weight pointers instead of NInfer's fused
`[34816, 5120]` parameter.

The epilogue scales both accumulators by the global factor, computes `silu(gate) * up` in FP32 and rounds once to
BF16. `silu` is NInfer's `x / (1 + exp(-x))` with `ex2.approx.f32` for the exponential and `div.rn.f32`.

Applies to 9..=2048 rows, 17408 channels, width 5120, and only when gate and up have bitwise-equal input scale and
global factor (NInfer quantizes the shared input once). Decode, verify and FP8 layers keep their paths.

This changes arithmetic: the product uses unrounded FP32 projections and one rounding instead of three.

The first build used the crate's FP64 `silu` helper. It left a 152 B local frame (the 17-coefficient table) and ran
slower than the split path: story-128 1233 tok/s, pg19-512 2670 (`swig-tm-20261006`). The FP32 epilogue replaced it.

## Correctness

Decode-mode quality gate against control `score-decode-20261003-a/control`
(`compare_scores.py --decode-only --repeat --ninfer`, record `cmp-swig.json`): **PASS**.

| Row | Threshold | Result |
| --- | --- | --- |
| Mean NLL vs control, overall | <= +0.5% | -0.335% |
| chinese_reference / english_long_form / english_reference / ninfer_code | <= +1.0% each | -0.618% / -0.315% / -0.080% / -0.292% |
| Targets losing > 2 nats | < 0.1% | 0.0285% |
| Mean NLL vs NInfer BF16 KV | <= +0.1% | -0.296% |
| Full-logit determinism (two runs) | identical | identical |
| Long windows (4096/2048, 8192/4096) | required | NOT RUN (scorer lacks support; same precedent as chunked GDN) |

Generation (256 greedy tokens, forward and reverse order): defaults diverge from the `split` tokens on story-128 and
pg19-512, deterministic across rounds, no degeneration. `split` reproduces the previous defaults exactly.

Sanitizers on story-128 (`swig-san-20261006`, kernel `nvfp4_a4_swiglu_prefill`): memcheck 0 errors, synccheck
0 errors, racecheck 0 hazards, 0 errors, 0 warnings.

## Performance

Prefill tok/s, 256 outputs (`swig-tm-20261006-b`). Decode stays 62.2-62.3 tok/s.

| Prompt | `split` (previous defaults) | Fused (defaults) |
| --- | --- | --- |
| story-128 (106 tokens) | 1596-1597 | 1847-1848 |
| pg19-512 | 2864-2871 | 3835-3836 |

2048-row chunks, 32 outputs (`swig-chunk-20261006`):

| Prompt | `split` | Fused (defaults) | Decode |
| --- | --- | --- | --- |
| wiki-2k | 3189-3194 | 4385-4386 | 61.8-61.9 |
| pg19-8k | 3094-3096 | 4206-4208 | 59.6-59.7 |

## Profile after the port

pg19-512 (`swig-prof-20261006`): 1310 launches, 136.1 ms of GPU time (was 1478 launches, 181.1 ms).
`mlp_silu_product` remains only on the 8 FP8 layers (4.9 ms).

| Kernel | Grid | Launches | ms | Share |
| --- | --- | --- | --- | --- |
| `nvfp4_a4_swiglu_prefill` | [272,2] | 56 | 21.2 | 15.6% |
| `nvfp4_a4_prefill` | [40,2] | 56 | 17.9 | 13.2% |
| `causal_conv4_bf16` | [20480] | 48 | 17.4 | 12.8% |
| `nvfp4_quantize_bf16` | [557056] | 56 | 14.9 | 10.9% |
| `gdn_gated_rms_norm` | [24576] | 48 | 10.5 | 7.7% |

`fp8_a8_prefill_ninfer` follows at 8.2, 7.5 and 5.7 ms (grids 320, 640, 384).

Next targets: the down-projection input quantize (`nvfp4_quantize_bf16` [557056]), `causal_conv4_bf16`, and the
FP8-layer SwiGLU (NInfer `linear_swiglu/fp8`).
