# NInfer GDN causal conv and gated RMS norm prefill (2026-10-06)

Ports of two NInfer e31bc99b elementwise prefill kernels as Rust NVPTX:

- `src/ops/kernel/causal_conv1d.cuh` prefill pairs and state kernels -> `kernels/nvptx/causal_conv4_ninfer.rs`
  (`causal_conv4_ninfer_prefill`), host `src/kernels/cuda/stream_forward/conv_prefill.rs`.
- `src/ops/kernel/rmsnorm.cuh` `rmsnorm_d128_bf16x2_kernel` with the gated epilogue ->
  `kernels/nvptx/gated_rms_norm_ninfer.rs` (`gdn_gated_rms_norm_ninfer`), host
  `src/kernels/cuda/stream_forward/gated_norm_prefill.rs`.

xtask c46df0d1, PTX cd37e29a. Carrack GPU0 (RTX 5090).
Evidence: [stream-gdn-conv-norm-20261006](../evidence/stream-gdn-conv-norm-20261006/).

## What changed

| Env | Default | Alternative | Applies to |
| --- | --- | --- | --- |
| `MESH_SPECIALIZE_GDN_CONV_PREFILL_SCHEDULE` | `ninfer` | `split` | GDN forwards of 9 rows or more, even channel count |
| `MESH_SPECIALIZE_GDN_NORM_PREFILL_SCHEDULE` | `ninfer` | `split` | GDN forwards of 9 rows or more, 128-wide heads |

Decode and short forwards keep `causal_conv4_bf16` and `gdn_gated_rms_norm`.

| Kernel | Grid | Threads | Registers |
| --- | --- | --- | --- |
| `causal_conv4_ninfer_prefill` | ceil(channels/2/256) * rows | 256 | 30, no spill, no stack |
| `gdn_gated_rms_norm_ninfer` | ceil(groups/4) | 128 | 24, no spill, no stack |

The old kernels evaluated `silu` through the shared FP64 helper (`kernels/nvptx/silu.rs`), rounded to BF16 before
`silu`, and wrote FP32 debug outputs nobody reads. The ports follow NInfer:

- Conv: one thread per row and channel pair, BF16x2 loads, `fma.rn.f32` over the four taps, FP32 `silu`, one BF16
  rounding. Threads on the last row write the three-row history.
- Gated norm: one warp per 128-wide head, `shfl.sync.bfly` sum, `rsqrt.approx.f32`, `x * inv * w * silu(z)` in FP32,
  one BF16 rounding.

Both use NInfer's `silu(x) = x / (1 + exp(-x))` with `ex2.approx.f32` and `div.rn.f32`. Results change, so the
default went through the decode-mode quality gate.

## Correctness

Token trial (256 greedy outputs, forward and reverse order): `split` for both reproduces the previous default
exactly (story-128 `80c18881`, pg19-512 `d61b1a8b`). `ninfer` diverges and is deterministic across rounds
(story-128 `1bd459bd`, pg19-512 `9ef91002`). No degeneration.

Decode-mode score, control `score-decode-20261003-a/control`, two candidate records, `compare_scores.py
--decode-only --repeat --ninfer`: **PASS** ([cmp-conv.json](../evidence/stream-gdn-conv-norm-20261006/cmp-conv.json)).

| Gate | Value | Threshold |
| --- | --- | --- |
| NLL increase overall | -0.278% (1.62142 -> 1.61691) | <= 0.5% |
| chinese_reference / english_long_form / english_reference / ninfer_code | -0.463% / -0.304% / -0.060% / -0.277% | <= 1.0% each |
| Targets losing > 2 nats | 0.0285% | < 0.1% |
| NLL vs NInfer BF16 KV | -0.238% | <= +0.1% |
| Full-logit determinism | identical score hashes across both records | equal |

Reported, not gated: top-1 agreement 94.69%, mean KL 0.0161. Long window rows not run (scorer has no support, same
as earlier GDN promotions).

compute-sanitizer on story-128 (kernel filter `causal_conv4_ninfer_prefill|gdn_gated_rms_norm_ninfer`): memcheck 0
errors, synccheck 0 errors. The combined racecheck run in that trial was killed
(exit 143) without a summary, so racecheck was rerun once per kernel
(`conv-race-c-20261006`, `conv-race-n-20261006`, script `race-conv.sh`): 0 hazards,
0 errors, 0 warnings for both kernels.

## Performance

Prefill tok/s, 256 outputs (story-128, pg19-512) and 2048-row chunks with 32 outputs (wiki-2k, pg19-8k):

| Prompt | `split` (previous default) | `ninfer` | Change |
| --- | --- | --- | --- |
| story-128 (106 tokens) | 1847-1848 | 2036-2050 | +10% |
| pg19-512 | 3826-3837 | 4806 | +25% |
| wiki-2k | 4383-4386 | 5690-5698 | +30% |
| pg19-8k | 4205-4206 | 5393-5395 | +28% |

Decode is unchanged (62.2-62.3 at 256 outputs; 61.8 and 59.6 in the chunk bench).

## Profile after the port

pg19-512: 1310 launches, 109.1 ms (136.1 ms before). `causal_conv4_ninfer_prefill` takes 0.70 ms over 48 launches
(17.4 ms before) and `gdn_gated_rms_norm_ninfer` 0.28 ms (10.5 ms before).

| Kernel | Grid | Launches | ms | Share |
| --- | --- | --- | --- | --- |
| `nvfp4_a4_swiglu_prefill` | [272,2,1] | 56 | 21.2 | 19.4% |
| `nvfp4_a4_prefill` (down) | [40,2,1] | 56 | 17.9 | 16.4% |
| `nvfp4_quantize_bf16` (down input) | [557056] | 56 | 14.9 | 13.6% |
| `fp8_a8_prefill_ninfer` | [320] | 72 | 8.2 | 7.5% |
| `fp8_a8_prefill_ninfer` | [640] | 48 | 7.5 | 6.9% |
| `fp8_a8_prefill_ninfer` | [384] | 48 | 5.7 | 5.2% |
| `mlp_silu_product` (FP8 layers) | [34816] | 8 | 4.9 | 4.5% |

Remaining prefill targets, not taken in this increment: the down-projection input quantize (fold into the SwiGLU
epilogue or quantize from it), the FP8-layer SwiGLU (NInfer `linear_swiglu/fp8/fp8_linear_swiglu_a8.cu`), and the
A4/A8 GEMMs themselves (NInfer runs TMA A4 at 256+ tokens).
