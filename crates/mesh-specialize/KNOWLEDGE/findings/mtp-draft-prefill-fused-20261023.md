# Interleave draft K/V with target prefill

Lane F3, base 1b7948d4c. Flag: MESH_SPECIALIZE_MTP_DRAFT_PREFILL_FUSED=off|on,
default off. Target-token class EXACT; cache comparison requires bit equality.
GPU qualification and paired timing are pending on Carrack; this Mac has no CUDA GPU.

## Design

NInfer 64d10fbf builds MTP K/V inside its target chunk loop
(N:models/qwen3_5/execution/text.cpp:431-570,1396,1418). Its stem normalizes
embedding and target hidden, concatenates, projects FC, and normalizes again
(:285-317). Its non-final path projects only K/V, prepares K, and appends.
Our existing window Q8 KV-only path already implements that arithmetic.

ON allocates or resets the draft alongside the target before timing prefill.
After each completed target chunk is exported, it flushes every original draft
chunk whose hidden rows are now available. With the default 2048-row target and
draft chunks this is one bulk draft chunk per target chunk (except the final
1..5-row tail). A smaller target chunk can leave a partial draft chunk pending
until the next target export. We deliberately retain the original draft partition:
splitting a chunk into fewer than five rows switches FC and K/V from C8 to C4
and can change reduction rounding. No wide M5 kernel is used.

The input at absolute row r is raw target hidden[r] with token prompt[r+1].
Bulk stops before the tail; only the final tail needs the target-generated token.
The tail uses shifted_prompt and the existing draft_prefill_batched function on
the same final 1..5 rows, at the same absolute cursor, producing the proposal and
last hidden exactly as before. The retained whole-prompt hidden buffer also lets
draft chunks span target boundaries without re-running target work.

Fresh draft ownership travels through Prefilled. Reused ownership follows the
existing storage reset, cache invalidation, token-chain reuse, and request drain.
A completion guard drains pending prefill work on error before local owners drop.
OFF follows the original fresh/reused target prefill and separate draft prefill.

ON requires native MTP, batched draft prefill, KV-only enabled, draft chunk width
6..2048, and window Q8 selectors with M5 off. Conflicting selectors fail explicitly.
These restrictions make the unchanged separate window path the exact control.

## Timing and resources

No PTX or launch geometry changes. Registers and static/dynamic shared memory are
unchanged for every entry. The whole-prompt export remains allocated as before.
The draft session is allocated earlier, outside both phase timers as before.
Prefill time now includes bulk draft work and its completion; draft_prefill_seconds
measures only the original final tail and completion. This is interleaving, not
GPU overlap, and moving work between timers is not a throughput improvement.
Compare full-request latency and prefill + draft-prefill together.

## Operator check

xtask specialize mtp-draft-prefill-fused-check --artifact PATH --ptx PATH --device 0 --output NEW_FILE

The reference independently repeats the old whole-prompt KV loop with
shifted_prompt. The candidate uses the production ready-chunk appender while
exporting hidden chunks into a poison-filled buffer. Both use identical seeded
random hidden rows and tokens, real model weights, and the same final full forward.
Cases cover prompts 1,2,3,4,5,6,512,2048,2049,2051,4093; target chunks 127,512,2048;
and a differently seeded second request after cursor reset without zeroing old draft K/V. Full live
K/V bytes, tail hidden, and proposal must match exactly (tolerance zero).
The command retains all_passed JSON and fails on any mismatch. It does not prove
full-model target-token identity; run paired qwen-model-bench requests for that.

## Local validation

Required host/Linux Clippy, host unit tests, xtask Clippy and formatting receipts
are recorded in the lane handoff. No device code changed, so no PTX rebuild is
required. No GPU result or speedup is claimed.
