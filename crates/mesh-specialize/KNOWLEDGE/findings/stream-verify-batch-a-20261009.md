# Stream verify Batch A: batched head, small-row gating, fine attention splits

Date: 2026-10-09. Evidence: [stream-verify-batcha-20261009](../evidence/stream-verify-batcha-20261009/).
Reference: [NInfer d44ab584 reference bench](ninfer-reference-bench-20261009.md).

## Changes

| Id | Change | Switch | Default |
| --- | --- | --- | --- |
| V1 | `fp8_a16_head_mma_rows`: the sliced-K FP8 head for 1..=8 token columns in one launch. Verify runs one final norm over all rows, one head launch, then greedy per row. Mirrors NInfer `target_verify_batch` (`execution/text.cpp`). | `MESH_SPECIALIZE_HEAD_SCHEDULE=batched\|mma\|gemv` | `batched` (bit-identical to `mma`) |
| V2 | `gdn_gating_small_t_partial`: NInfer small-T split-10 a/b gating partials for 2..=8 rows, reduced by the existing `gdn_gating_ninfer_finish`. Replaces two `bf16_linear_decode` launches plus `gdn_gates` per GDN layer. | `MESH_SPECIALIZE_GDN_GATING_SCHEDULE=ninfer\|prefill\|split` | `ninfer` (`prefill` = old 9..=2048-row admission) |
| V3 | `attention_split_fine_bf16[_position]`: verify rows > 1 split KV into one 16-key tile per split (up to 85) instead of 64 keys. M=1 decode keeps 64. | `MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE=fine\|split` | `fine` |

V2 changes arithmetic (FP32 a/b reach the gate unrounded). V3 changes the split merge order. Both stayed opt-in until the Batch A gate passed, then defaults flipped in 30e036c58.

## Results (Carrack RTX 5090, GPU0)

Old control is `HEAD_SCHEDULE=mma` with the prior gating and attention defaults.

| Trial | Old | Batch A | Notes |
| --- | --- | --- | --- |
| Plain decode, 256 tokens, story-128 / pg19-512 | 62.5 tok/s | 62.3 tok/s | tokens identical (c9852b0c / 1e256368) |
| mtp4, 256 tokens, pg19-512 | 89.8-90.2 | 109.1-109.8 (+22%) | chain equal |
| mtp4, 256 tokens, story-128 | 68.5-68.6 | 84.6-84.9 (+24%) | chain equal |
| mtp1, 256 tokens, pg19-512 / story-128 | 76.3 / 70.9 (2026-10-08) | 88.8 / 82.7 | chain equal |
| Chunked prefill, 2048 chunks, wiki-2k / pg19-8k | ~7.8K / ~7.25K | 7811-7825 / 7258-7262 | prefill untouched |
| Verify forward, 5 rows, eager | 30.3 ms | 19.2 ms | 2 rows 24.1 -> 17.9 ms |

Quick checks per increment (64 tokens, mtp4, pg19-512 / story-128): V1 103.8 -> 113.7 / 70.5 -> 76.4, tokens identical; V2+V3 stacked 112.8 -> 130.5 / 76.5 -> 87.9.

Verify 5-row profile after Batch A: `nvfp4_swiglu_small_t_w8s2` 3.97 ms, `nvfp4_a16_small_t_w4s2` 2.57, FP8 small-T projections ~6.3 total, `residual_norm_bf16` 1.00, `embedding_norm_bf16` 0.87, `attention_split_fine_bf16` 0.84 (was 2.76), `fp8_a16_head_mma_rows` 0.76 (was 3.77 over 5 launches). GDN gating left the top 16.

## Gates

- Verify-mode score (context 512, stride 256) vs `score-decode-20261003-a/control`: PASS. NLL overall -0.0046, worst stream -0.0070 (chinese), targets losing >2 nats 0.014%, vs NInfer -0.0042, full-logit determinism true. Vs the old-env verify score: -0.000136.
- compute-sanitizer memcheck, synccheck, racecheck on the new kernels (mtp4, graphs off): exit 0.
- Local clippy and 483 tests pass.

## Remaining MTP gap

NInfer mtp4 is 195.9 / 150.0 tok/s on the same prompts with equal acceptance. Its whole round costs ~16 ms; our 5-row verify alone is 19.2 ms, plus host-synced draft and teacher steps. The NVFP4 small-T SwiGLU (71 us/launch) and linear (46 us) are already near NInfer's T=5 op bench (67.6 / 45.0 us), so the remaining verify cost is in FP8 small-T projections, per-row norms and launch count (942 launches). Drafts and teacher steps (~7 ms, host-synced) are the other half: in-graph drafts (V4).
