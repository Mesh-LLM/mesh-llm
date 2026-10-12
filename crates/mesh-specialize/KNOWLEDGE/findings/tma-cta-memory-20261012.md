# TMA `.shared::cluster` destination reserved 3.55 GB

Status: Default (fix edeb3d6de). GPU: RTX 5090 (SM120a), driver 615.71.09, ptxas 13.4.
Evidence: `KNOWLEDGE/evidence/tma-cta-memory-20261012/` (w46-w51).

## Observation

Every run jumped from 21.86 GB (session allocated) to 25.41 GB at the first prefill and kept
~3.9 GB after model release. NInfer peaks at 23.2-23.9 GB, so this alone failed the memory gate.

Ruled out: device pool (w40), lazy module loading (w41), CUDA graphs (w42), `Buffer::new`
(w43/w44 allocation trace), JIT local memory (w48: 77/84 registers, 8 B local).

`MESH_SPECIALIZE_LAUNCH_MEM_TRACE` put the whole jump on the first launch of whichever TMA kernel ran
first (w46 FP8 pair, w47 FP8 single, w49 NVFP4 SwiGLU). With all TMA schedules on `cp-async` (w50)
the jump disappeared.

## Cause and fix

`load_tile` in `kernels/nvptx/nvfp4_a4_swiglu_tma/ptx.rs` used
`cp.async.bulk.tensor.2d.shared::cluster...`. The driver reserves cluster resources per SM on the
first launch of such a kernel. NInfer uses `.shared::cta`. Switching the destination (w51):

| | before | after |
|---|---|---|
| warmup prefill memory | 25.41 GB | 21.72 GB |
| after model release | 5.03 GB | 1.35 GB |
| decode tokens (OUT 16) | 1651a578 | 1651a578 |
| prefill pg19-512 | ~11,075 tok/s, e5ae2afa | 11,442, e5ae2afa |
| prefill story-128 | ~3,910, 83ec6843 | 3,969, 83ec6843 |

Rule: never use `.shared::cluster` addressing in non-cluster kernels.

Tooling kept (16a90332a): `MESH_SPECIALIZE_ALLOC_TRACE=<min_bytes>:<path>`,
`MESH_SPECIALIZE_LAUNCH_MEM_TRACE=<path>` (needs graphs off), and the
`fp8_prefill_tma_resources` report field.
