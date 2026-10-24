# Draft-layer FP8 KV, 2026-10-24

Opt-in `MESH_SPECIALIZE_MTP_DRAFT_FP8_KV=off|on` (default off, OnceLock, invalid values fail
startup). Class CHANGED: draft K/V rounding changes draft logits only; target logits are
untouched, so tokens change only through acceptance. **GPU NOT RUN.**

## Motivation

Round attribution (RTX 5090, MTP4, FP8 KV, `evidence/stage3-20261024/round-attribution.md`):
draft attention costs 0.796 ms/round at 32K (`attention_split_decode_bf16` 0.564 +
`attention_split_fine_bf16_v2` 0.151 + `attention_split_reduce_bf16` 0.076; 0.296 at 8K).
NInfer runs the same attention through `fp8_kv_grouped_mma_kernel` at 0.184 ms/round.
NInfer's MTP attention calls `ops::causal_softmax_attention` on the draft cache in the
model's KV dtype (`models/qwen3_5/execution/mtp.cpp:204-218`; cache owner
`program/mtp.cpp:34-38`, `program/resources.cpp:75`).

## Design

- Layout (`kernels/mtp_draft_fp8_kv.rs`): `mtp.attention.{k,v}` become E4M3FN codes
  `[capacity, 4, 256]` plus `_scale` (FP16) and `_status` (u32) per row, the target's format.
  Per cache 1024 + 8 + 16 bytes per token, so 2096 B/token for K and V against 4096 B BF16.
  `mtp_state_layout` chooses the layout; every consumer keys off the layout
  (`mtp.attention.k_scale` present), so allocation and use cannot disagree.
- The session format is built with `KvDtype::Fp8`, which admits the FP8 accesses.
- Writes (eager chunks, KV-only wide prefill, fused prefill, which all end in
  `resident_attention_core::{run,append_kv}`): `attention_kv_append_fp8_hadamard` (K rotated,
  V plain), the same kernel as the target with the grouped cache. Graph: `..._position`.
- Reads: `fp8_kv_grouped_mma_kernel` (rows 2..5) / `fp8_kv_grouped_mma_decode` (row 1) then
  unchanged `attention_split_reduce_bf16`. Graph rounds use the `_position` forms with the
  fixed `[4, 85]` grid (`native_draft_graph/attention.rs::core_fp8`), dynamic shared raised
  before capture (`Program::bind_shared`). No allocation or host sync in a round.
- Prompt attention (`run_prompt`, hidden-only wide prefill) cannot read FP8 and is rejected;
  KV-only draft prefill (default) never calls it.
- Prerequisites: `MESH_SPECIALIZE_KV_DTYPE=fp8` and split-decode attention profile.
  The target's `MESH_SPECIALIZE_KV_FP8_GROUPED` is not required (the draft uses the kernel
  handles directly; the target Hadamard encode is unrelated to the draft cache).
- Off: layout, entries, grids and ordering are byte-for-byte unchanged (`bind` delegates to
  `bind_shared` with shared 0 and the same arguments).

## Expected effect

Draft attention 0.796 -> about 0.18 ms/round at 32K (NInfer's kernel time), saving about
0.6 ms of the +0.61 ms gap at 32K and about 0.2 ms at 8K, before the kernel's rows=1 versus
NInfer tiling differences. Draft K/V memory halves. Acceptance may move slightly.

## Op check

`xtask specialize mtp-draft-fp8-kv-check --ptx PATH --device 0 --output NEW_FILE`: rows 1..4 at
past {0, 2047, 8191, 32766}. Per case: BF16 path vs host FP64 (original K/V), FP8 path vs FP64 over
the dequantized planes (K inverse-rotated; the `kv-fp8-grouped-check` bound 2e-2 / 2e-3), FP8
path vs BF16 path and vs original K/V (quantization bound 8e-2 / 2e-2). Cache planes are
poisoned (0xa5), statuses must be zero, outputs finite, and local memory of the five kernels
must be 0 (reported as `resources`). Host tests cover the reference and the layout.

## Limits

Bounds, especially the quantization bound, are first guesses until a GPU run. Rows 1..=5 only
(draft forward rows <= 5; wide prefill is KV-only). Sanitizers, graph exactness against eager FP8 and acceptance impact
are NOT RUN.
