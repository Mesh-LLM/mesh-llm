# Stream verify per-kernel profile (2026-10-08)

`MESH_SPECIALIZE_STREAM_PROFILE=verify` profiles one 2-row and one 5-row
verify forward (the widths of `mtp1` and `mtp4` rounds) after an unprofiled
prefill. It needs `MESH_SPECIALIZE_DECODE_GRAPH=off` and
`MESH_SPECIALIZE_VERIFY_GRAPH=off` so every launch runs eagerly and can be
timed; each launch is followed by an event sync, so totals rank kernels rather
than reproduce graph wall time. The bench `--output-tokens` must cover the
extra positions (16 was used).

xtask a252344d546e64c6ec9e7ab8a651f49149bf0c8e610350425d9dda07fb724780, PTX
f2cb68bcd6ea6ad5bdb5a07ad73169590afc610ef44d75512ad4dab45dd61465. Carrack GPU0
(RTX 5090). Evidence: [stream-verify-profile-20261008](../evidence/stream-verify-profile-20261008/).

## Why

Current-default speculation (spec-cur-20261008, 256 outputs) spends most of
each round in the verify forward, which already replays a CUDA graph:

| Mode | Prompt | tok/s | Accept | Verify ms/round | Draft + teacher ms/round |
| --- | --- | ---: | ---: | ---: | ---: |
| mtp1 | pg19-512 | 69.6 | 0.861 | 24.2 | 2.5 |
| mtp4 | pg19-512 | 82.3 | 0.564 | 31.8 | 7.3 |
| mtp4 | story-128 | 62.4 | 0.372 | 31.7 | 7.9 |

A single-token graph decode costs about 16.2 ms. Setting
`NVFP4_QUANTIZE_SCHEDULE=warp` left mtp4 unchanged (82.3 / 62.4 tok/s), so the
activation quantize port is not the cause of the drop from 88.9 tok/s measured
on 2026-10-05; that regression is still unexplained.

## Totals

| Forward | Launches | Eager GPU ms |
| --- | ---: | ---: |
| Decode, 1 row (per token) | 790 | 17.7 |
| Verify, 2 rows | 986 | 24.1 |
| Verify, 5 rows | 998 | 30.3 |

## Ranking (pg19-512)

| Kernel | 2 rows ms | 5 rows ms | Decode equivalent |
| --- | ---: | ---: | --- |
| `gdn_recurrent` [48] x48 | 2.94 | 4.32 | `gdn_recurrent_ninfer` 0.38 |
| `nvfp4_swiglu_small_t_w8s2` x56 | 3.95 | 3.92 | |
| `fp8_a16_head_mma` | 1.51 (x2) | 3.77 (x5) | 0.75 per row |
| `attention_split_bf16` x16 | 0.65 | 2.76 | |
| `bf16_linear_decode` (GDN a/b) x96 | 2.71 | 2.66 | fused `gdn_norm_gating_ninfer` 0.20 |
| `nvfp4_a16_small_t_w4s2` x56 | 2.50 | 2.52 | |
| FP8 small-T projections | 6.2 | 6.3 | |
| `residual_norm_bf16` | 0.99 | 1.00 | |
| `embedding_norm_bf16` | 0.87 | 0.86 | |

story-128 matches except attention (0.62 / 2.68 ms).

## Next verify targets

1. GDN recurrence: verify rows fall back to the serial `gdn_recurrent`. NInfer
   runs its recurrent kernel for every forward below `kMinTokens` (16), so the
   NInfer recurrent port should admit 2..=15 rows. Saves about 2.5-3.9 ms.
2. GDN gating: two `bf16_linear_decode` launches plus gates per layer. NInfer
   routes 2-8 tokens to a small-T split gating kernel.
3. Head: one MMA head launch per verify row; NInfer fuses head and top-k
   (`linear_topk`).
4. Attention at 5 rows: `attention_split_bf16` grows from 0.65 to 2.76 ms.
