# NInfer GDN gating prefill and A8 split-shape admission (2026-10-06)

Two prefill ports validated together in one batch.

- GDN gating: NInfer e31bc99b `src/ops/gdn_gating_proj/bf16/{bf16_gdn_gating_proj_gemm_mma.cuh,bf16_gdn_gating_proj_kernels.cu}`,
  ported to Rust NVPTX as `kernels/nvptx/gdn_gating_ninfer.rs` and `gdn_gating_ninfer/{instructions,mainloop}.rs`.
  Host wiring: `src/kernels/cuda/stream_forward/gdn_gating_ninfer.rs`.
- A8 admission: `src/kernels/cuda/stream_forward/fp8_prefill_schedule.rs` and the shape guard in
  `kernels/nvptx/fp8_a8_prefill.rs`.

xtask d9d431b2, PTX 807baf1a. Carrack GPU0 (RTX 5090).
Evidence: [stream-gdn-gating-20261006](../evidence/stream-gdn-gating-20261006/).

## What changed

### GDN gating (`MESH_SPECIALIZE_GDN_GATING_SCHEDULE`, default `ninfer`, alternative `split`)

Before: two `bf16_linear_decode` launches for the `a` and `b` projections, rounded to BF16, then `gdn_gates_f32_params`.
Now: one BF16 MMA launch computes both projections (96 output columns, split-K partials in FP32) and one finish
launch reduces the partials in a fixed order and writes beta, g and decay from the FP32 accumulators.

| Kernel | Grid | Threads | Shared memory | Registers |
| --- | --- | --- | --- | --- |
| `gdn_gating_ninfer_partial_split8` (9..=1024 rows) | [ceil(rows/128), 3, 8] | 256 | 40,960 B static | 56, no spill |
| `gdn_gating_ninfer_partial_split4` (1025..=2048 rows) | [ceil(rows/128), 3, 4] | 512 | 40,960 B static | 40, no spill |
| `gdn_gating_ninfer_finish` | ceil(rows*48/256) | 256 | none | 40, no spill |

Applies when rows are 9..=2048, hidden 5120, 48 value heads and FP32 `A_log`/`dt_bias` (the Qwen3.8-27B artifact).
Other forwards, including decode, keep the previous path. NInfer's cooperative grid launch is replaced by the
separate finish kernel. Workspace `gdn.gating.partials` is planned for the worst split at the program's row limit:
`max(8*min(rows,1024), 4*rows) * 96 * 4` bytes.

This changes arithmetic: the gate now reads unrounded FP32 projections instead of BF16-rounded ones.

### A8 split-shape admission

NInfer fuses q/k/v, GDN qkv+z and gate+up into single GEMMs; this crate runs them as separate projections sharing
one FP8 input. The split shapes previously fell back to `fp8_prefill_native`. They now use `fp8_a8_prefill_ninfer`
with the crossover row count of their NInfer fused parent:

| Projection | N (K=5120) | Fused parent | A8 from rows |
| --- | --- | --- | --- |
| attention q / k,v | 12288 / 1024 | 14336 | 12 |
| GDN qkv / z | 10240 / 6144 | 16384 | 11 |
| MLP gate, up | 17408 | 34816 | 9 |

The first run returned non-finite logits: the device kernel early-returned for shapes outside its original list,
leaving outputs unwritten. The guard now lists the split shapes. The A8 kernel is otherwise unchanged
(79 registers, 49,152 B shared, no spill). Tokens with admission alone match the previous defaults exactly.

## Correctness

Decode-mode quality gate against control `score-decode-20261003-a/control`
(`compare_scores.py --decode-only --repeat --ninfer`, record `cmp-gating.json`): **PASS**.

| Row | Threshold | Result |
| --- | --- | --- |
| Mean NLL vs control, overall | <= +0.5% | -0.264% |
| chinese_reference / english_long_form / english_reference / ninfer_code | <= +1.0% each | -0.378% / -0.317% / -0.052% / -0.373% |
| Targets losing > 2 nats | < 0.1% | 0.0366% |
| Mean NLL vs NInfer BF16 KV | <= +0.1% | -0.225% |
| Full-logit determinism (two runs) | identical | identical |
| Long windows (4096/2048, 8192/4096) | required | NOT RUN (scorer lacks support; same precedent as chunked GDN) |

Generation (256 greedy tokens, forward and reverse order): defaults diverge from the post-2b.1 tokens on story-128
and pg19-512, deterministic across rounds, no degeneration. With `split` gating the tokens equal the post-2b.1
defaults, so the divergence comes from the gating arithmetic and not from A8 admission.

Sanitizers on story-128 (`gating-san-20261006`): memcheck 0 errors, synccheck 0 errors on both kernel families.
Racecheck on the gating kernels alone (`gating-race-g-20261006`): 0 hazards, 0 errors, 0 warnings. Racecheck on
`fp8_a8_prefill_ninfer` did not finish: the run with both families exited 143 and the A8-only run
(`gating-race-a8-20261006`) exited 137, both killed at the 48G memory cap before a summary. The A8 kernel body is
unchanged apart from the shape guard, so this increment adds no new shared-memory code there, but A8 racecheck is
not covered.

## Performance

Prefill tok/s, 256 outputs (`gating-tm-20261006-b`). Decode stays 62.2-62.3 tok/s.

| Prompt | post-2b.1 defaults | A8 admission only (`split` gating) | Both (defaults) |
| --- | --- | --- | --- |
| story-128 (106 tokens) | 1045-1050 | 1336-1342 | 1589-1597 |
| pg19-512 | 1612-1614 | 2154-2157 | 2862-2871 |

2048-row chunks, 32 outputs (`gating-chunk-20261006`):

| Prompt | post-2b.1 defaults | `split` gating | Both (defaults) | Decode |
| --- | --- | --- | --- | --- |
| wiki-2k | 1737-1742 | 2351-2352 | 3197-3201 | 61.9 |
| pg19-8k | 1709-1711 | 2296-2299 | 3095-3097 | 59.6-59.7 |

On wiki-2k all three produce the same tokens; on pg19-8k the defaults diverge from `split` gating.

## Profile after the ports

pg19-512 (`gating-prof-20261006`): 1478 launches, 181.1 ms of GPU time (was 1526 launches, 319.9 ms after 2b.1).
`bf16_linear_decode` is gone from prefill; the gating pair costs 0.67 ms per prompt (partial 0.48, finish 0.19).
`fp8_prefill_native` no longer appears.

| Kernel | Grid | Launches | ms | Share |
| --- | --- | --- | --- | --- |
| `mlp_silu_product` | [34816] | 64 | 38.9 | 21.5% |
| `nvfp4_a4_prefill` | [136,2] | 112 | 27.7 | 15.3% |
| `nvfp4_a4_prefill` | [40,2] | 56 | 18.1 | 10.0% |
| `causal_conv4_bf16` | [20480] | 48 | 17.4 | 9.6% |
| `nvfp4_quantize_bf16` | [557056] | 56 | 14.9 | 8.2% |
| `gdn_gated_rms_norm` | [24576] | 48 | 10.5 | 5.8% |
| `nvfp4_quantize_bf16` | [163840] | 112 | 8.9 | 4.9% |
| `fp8_a8_prefill_ninfer` | [320] | 72 | 8.2 | 4.5% |
| `fp8_a8_prefill_ninfer` | [640] | 48 | 7.5 | 4.1% |
| `fp8_a8_prefill_ninfer` | [384] | 48 | 5.7 | 3.1% |

Next target: `mlp_silu_product` (2b.3, fuse SwiGLU into the gate/up epilogue).
