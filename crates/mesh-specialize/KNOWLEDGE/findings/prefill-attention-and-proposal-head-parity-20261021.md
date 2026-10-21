# Prompt attention and proposal head: no NInfer mechanism left to port (2026-10-21)

Status: source comparison only. No code, flag, GPU run, or speed claim.
Reference: NInfer `d44ab58408aa389728cd8b1ee50179527e1f3e0d` (pinned) and current
Carrack HEAD `64d10fbf`, read-only. Lane reports: L3 and L5 of the 2026-10-21
batched-flag continuation.

## Prompt attention (target prefill 8K/32K gap)

NInfer's Qwen3.5 prefill reaches `causal_softmax_attention`
(`execution/text.cpp:904-921`). `bf16/plan.cpp:22-29` selects Tiled64 for this
model's 24 heads; Tiled128 needs 16 heads, width >= 1024 and past >= 8192, so it
is not this model's path. `bf16/instances.h` binds Tiled64 to
`Bf16KvTiledMmaSchedule<64,64>`.

Our default `attention_prompt_tiled.rs` (promoted 2026-10-16) matches it on
every schedule mechanism: BLOCK_M/BLOCK_N/D 64/64/256, 4 warps and 128 threads,
96 KiB shared Q/K/V, single-buffer cp.async K/V with the same wait and issue
order, next-fragment register prefetch, causal stop at the diagonal block, one
CTA per query tile and head without split-KV, and a rescale every 64 keys with
the sum reduction deferred to the epilogue. MMA counts per warp and key block
(128 QK plus 128 PV m16n8k16) are identical.

Remaining differences:

1. KV physical layout. NInfer stores per-head contiguous rows (stride D); ours
   is token-major `[capacity, 4, 256]` (stride 4D). Per-warp copies are still
   aligned 512-byte rows with no byte amplification. Whether the stride costs
   L2/DRAM efficiency is unmeasured. Changing it touches KV append and every
   attention reader, so it is not a one-kernel flag.
2. V BF16-to-FP16 conversion in our tile. Item 2 already measured FP16 vs BF16
   V storage at operator ratios 0.99926 (8192 keys) and 0.99965 (32767 keys).

Consequence: the 8K/32K prefill gap (about +10%) is not explained by a missing
NInfer attention mechanism. The item-1 attribution predates the tiled default,
so the batched Carrack run adds a current-default `STREAM_PROFILE=prefill`
pass at 8K and 32K before any further prefill candidate is chosen.

## Draft proposal head (`--lm-head-draft`)

`serve_options.cpp:288-289` maps `--lm-head-draft` to `ProposalHead::Optimized`.
`load.cpp:64-80` and `load/text.cpp:119-144` substitute the draft output head
with the artifact's `proposal/head` (Q4, `[131072, 5120]`) and, for an indexed
domain, `proposal/token_ids`. `execution/text.cpp:563-591` projects to BF16
logits, runs a separate atomic argmax (`ops/launcher/argmax.cu:40-80`) and
remaps the winning index. There is no fused argmax or top-k on this path.

Ours already does this: `native_mtp_views/selection/proposal.rs:13-58` requires
the same Q4 `proposal/head`, `resident_native_mtp_forward/execution/proposal.rs`
projects it and maps through `proposal_tokens`. A
`current|optimized` selector would be a no-op, so none was added.

Consequence: the item-26 `fastest` mapping (ours MTP4 against NInfer FP8 MTP4
with `--lm-head-draft`) is proposal-head matched. Its remaining gap is in
verify and round cost, not the draft head.

kb: this entry.
