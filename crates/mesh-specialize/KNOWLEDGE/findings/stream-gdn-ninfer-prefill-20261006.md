# NInfer chunked GDN prefill port (2026-10-06)

Source: NInfer e31bc99b `src/ops/linear_attention/gated_delta_net/chunked/{launch.h,prepare.cu,recurrence.cu}`,
ported to Rust NVPTX as `kernels/nvptx/gdn_chunked_ninfer.rs` and `gdn_chunked_ninfer/{instructions,prepare,recurrence}.rs`.
Host wiring: `src/kernels/cuda/stream_forward/gdn_chunked_ninfer.rs`, schedule `ninfer` in
`src/kernels/gdn_prefill_schedule.rs`. xtask e443e0bd (default flipped), PTX 85790e22. Carrack GPU0 (RTX 5090).
Evidence: [stream-gdn-ninfer-20261006](../evidence/stream-gdn-ninfer-20261006/).

## What changed

`MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE` now accepts `recurrent`, `chunked` and `ninfer`; `ninfer` is the default.
It applies to forwards of 16 rows or more (NInfer `kMinTokens`); shorter forwards use the serial recurrence.
An explicit `chunked` still covers every forward of more than one row.

The old `chunked` schedule launched prepare, solve and finish once per 16-row chunk per layer (96 launches per
layer at 512 rows). The port launches twice per layer for the whole prompt:

| Kernel | Grid (Qwen3.8-27B, 512 rows) | Threads | Shared memory | Registers |
| --- | --- | --- | --- | --- |
| `gdn_chunk_ninfer_prepare` | value_heads x chunks = 1536 | 256 | 11,648 B static | 38, no spill |
| `gdn_chunk_ninfer_recurrence` (DV=64) | value_heads x 2 = 96 | 256 | 61,952 B dynamic | 127, no spill |

Prepare builds per-chunk BF16 Q/K tiles, the gate prefix scan, KK^T and QK^T with BF16 MMA, and the
forward-substitution solve `(I+L)^-1 diag(beta)`. Recurrence keeps the state tile in registers across all chunks
and uses TF32 MMA for the K·S prediction and the delta solve, BF16 MMA for the Q·S history and the state update,
with double-buffered `cp.async` stages. Value tile 64 follows NInfer's wave heuristic for 48 value heads on 170 SMs.

Adaptations to this crate: Q/K come from `gdn_qk_norm` already L2-normalized in FP32, with Q already scaled by
1/sqrt(128), so the port skips NInfer's in-kernel normalization and scale. G is the FP32 log decay (`gdn.g`),
beta is BF16. The persistent state keeps this crate's `[value_head][key][value]` FP32 layout and is updated in
place. Only the BF16 output is written; the FP32 unrounded output had no consumer.

## Correctness

Not bit-identical to `chunked` (BF16/TF32 MMA instead of FP32 matrix form). Greedy tokens diverge from the old
default at generated index 29 on story-128, 8 on pg19-512 and 13 on wiki-2k; pg19-8k matched for 32 tokens.
Each schedule is deterministic across rounds.

Decode-mode quality gate (`compare_scores.py --decode-only --repeat --ninfer`, control
`score-decode-20261003-a/control`, candidate = previous promoted stack with `ninfer`): **PASS**.

| Row | Result | Limit |
| --- | --- | --- |
| Mean NLL vs control, overall | -0.353% (1.62142 -> 1.61570) | <= +0.5% |
| Per domain | chinese_reference -0.624%, english_long_form -0.272%, english_reference -0.119%, ninfer_code -0.451% | <= +1.0% |
| Targets losing > 2 nats | 0.0163% | < 0.1% |
| Mean NLL vs NInfer BF16 KV | -0.313% | <= +0.1% |
| Full-logit determinism (two runs) | identical hashes | required |
| Top-1 agreement / mean KL (reported) | 94.71% / 0.01556 | not gated |

Long-window rows not run (scorer does not support them; same as the earlier chunked GDN promotion).
Generated outputs show no degeneration.

compute-sanitizer on story-128 (106 prompt rows, `ninfer` selected), kernel filter
`regex=gdn_chunk_ninfer_` (`gdnn-san-20261006`): memcheck 0 errors, racecheck 0 hazards,
synccheck 0 errors. ptxas: prepare 38 registers, 0 spill, 11,648 B static shared; recurrence
127 registers, 0 spill, 61,952 B dynamic shared.

## Performance

Paired runs, 256 outputs, forward and reverse order (`gdnninfer-tm-20261006`):

| Prompt | Old default prefill tok/s | `ninfer` prefill tok/s | Decode tok/s |
| --- | --- | --- | --- |
| story-128 (106 tokens) | 826-828 | 1045-1050 (+26%) | 62.3 / 62.3 |
| pg19-512 | 1141 | 1612-1614 (+41%) | 62.2 / 62.2 |

2048-row chunks, 32 outputs (`gdnn-chunk-20261006`):

| Prompt | `chunked` prefill tok/s | `ninfer` prefill tok/s | Decode tok/s |
| --- | --- | --- | --- |
| wiki-2k | 1204-1205 | 1737-1742 (+44%) | 61.9 / 61.9 |
| pg19-8k | 1188-1190 | 1709-1711 (+44%) | 59.7 / 59.7 |

NInfer reaches 10,590-15,200 prefill tok/s on the same model, so prefill is still roughly 7-9x behind.

## Profile after the port (pg19-512)

Launches 6038 -> 1526, GPU time 458.6 ms -> 319.9 ms. GDN chunk work is now 2.95 ms
(recurrence 2.36 ms, prepare 0.59 ms) against the old `gdn_chunk_finish` that led the previous ranking.

| Kernel | Grid | Count | ms | % |
| --- | --- | --- | --- | --- |
| bf16_linear_decode | [12,512,1] | 96 | 59.5 | 18.6 |
| mlp_silu_product | [34816] | 64 | 38.9 | 12.2 |
| fp8_prefill_native | [160,16] | 48 | 38.1 | 11.9 |
| nvfp4_a4_prefill | [136,2] | 112 | 27.8 | 8.7 |
| fp8_prefill_native | [96,16] | 48 | 24.2 | 7.6 |
| fp8_prefill_native | [272,16] | 16 | 20.7 | 6.5 |
| nvfp4_a4_prefill | [40,2] | 56 | 18.0 | 5.6 |
| causal_conv4_bf16 | [20480] | 48 | 17.3 | 5.4 |

Next prefill targets in order: GDN a/b projections (`bf16_linear_decode`), SwiGLU product fusion, remaining
`fp8_prefill_native` shapes.
