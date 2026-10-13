# mxf8 FP8 SwiGLU prefill and a 512-row large-tile threshold

Status: Default (switch added in 5b4412c23; both defaults flipped in the commit that follows it). Outputs are bit-identical.
GPU: RTX 5090 (Carrack GPU0), sm_120a, driver 615.71.09. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/fp8-swiglu-mxf8-20261013/` (w73).

## SwiGLU MMA

The FP8 MLP gate/up prefill kernels (cp.async `fp8_a8_swiglu_prefill` by default, and TMA `fp8_a8_swiglu_prefill_tma`) still used the legacy `kind::f8f6f4` MMA, while the projections had moved to `kind::mxf8f6f4` at unit UE8M0 scale. `MESH_SPECIALIZE_FP8_SWIGLU_MMA=mxf8` (now the default) adds `_mxf8` entries with the same fragments, K order and epilogue. ptxas: 72 registers and 48 KiB shared for both cp.async entries; no spills.

| Prompt | legacy | mxf8 | md5 |
| --- | --- | --- | --- |
| wiki-2k (chunked, OUT=32, 2x2 reps) | 144.9 ms | 142.3 ms | f5bed0c4 |
| pg19-8k | 661.0 ms | 651.1 ms | 81a4a05a |
| wiki-32k (1 rep) | 3746 ms | 3706 ms | 58f11f25 |

## Large-tile threshold

The 128x256 tile (e7ae9b176) was first enabled from 1024 rows. At pg19-512 (512 rows, model bench, OUT=32, two arms of two repetitions), a 512-row threshold gives 44.38 ms against 44.74 ms, with identical tokens (e5ae2afa). The default is now 512.

## Defaults check

MTP4 on the w73 build (large tile from 1024 rows, legacy SwiGLU): pg19-512 1445.5 ms full sequence (183.8 tok/s steady), wiki-2k 1477.2 ms (194.6), pg19-8k 2610.8 ms (135.3). Tokens are 8c845ed3 / 4b6b19b4 / 343ccf2b and `verify_argmax_chain_equal` is true.
