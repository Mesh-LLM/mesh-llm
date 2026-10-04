# NInfer BF16 prompt attention port (unqualified opt-in)

Status: default since 2026-10-04 for rows >= 9 (`MESH_SPECIALIZE_PROMPT_ATTENTION=baseline` restores the old kernel).
`attention-prompt-check` passes normal, memcheck, synccheck and racecheck (0 hazards); whole-model memcheck/synccheck
clean; prefill 601 -> 646 tok/s at 106 inputs and 580 -> 799 at 512. V staged as FP16 matches the Ninfer source,
which also reads V as `__half`. Evidence: `evidence/portssplit-qualification-20261003` and the "Default" section of
`findings/portssplit-qualification-20261003.md`.

## Motivation

Prefill is the largest gap (603/579 tok/s at 106/512-token prompts vs NInfer
3,378/8,563). At 512 rows `causal_attention_bf16` was ~15.6% of prefill and grows
quadratically: it runs one CTA per (row, head) with FP64 scalar arithmetic.

## Source

NInfer e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d (Apache-2.0):
`src/ops/softmax_attention/dense/causal_cache/prompt_bf16.cuh` (whole kernel and
`causal_prompt_stage_kv`), `prompt_common.cuh` (tile constants, swizzle),
`prompt.cu` (`causal_attention_prompt_attention_launch_for`, CausalD256H24Kv4),
`src/ops/common/{mma,memory,math,warp}.cuh` leaf helpers. NInfer has a dedicated
BF16-K / FP16-V cache prompt kernel; that is the one ported (not FP8/INT8/NVFP4).
In NInfer's routing (`causal_attention_resolve_route`) the prompt route is used
for Qwen3.5 (24 heads) BF16 caches whenever visible keys exceed the small-T
limits; this port is selected for rows >= 9.

The existing `kernels/nvptx/attention_online.rs` (one CTA per row/head, 8-key
scalar tiles, block reductions) is not NInfer's schedule and is left untouched.

## Kernel

`attention_prompt_bf16(q, k, v, out_bf16, out_raw, rows, past, capacity, scale)`.
Grid `[ceil(rows/64), 24, 1]`, block `[128,1,1]`, dynamic shared 98,304 B
(Q/K/V three swizzled [64,256] two-byte tiles). Host raises the function's
`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` once at construction.

Schedule (unchanged from source): 4 warps x 16 query rows; per 64-key tile:
wait K, barrier, issue V cp.async, QK = 16 k-steps x 8 n-tiles of BF16 m16n8k16
with double-buffered ldmatrix, mask (only on partial tiles), quad row max,
exp2 with folded scale, deferred row sum, O rescale, wait V, barrier, prefetch next
K, PV = 64 pipelined `ldmatrix.x4.trans` + 128 FP16 MMAs. Epilogue: quad row-sum,
`rcp.rn`, BF16x2 RNE store.

Deviations: (1) our state is contiguous `[capacity, 4, 256]` BF16 for both K and
V; NInfer's is paged and stores V as FP16 at append. Each thread rounds its own
staged V chunks BF16->FP16 (RN) in shared memory after `cp.async.wait_group`,
before the barrier that publishes V; same arithmetic, moved from append to stage.
(2) `past` is by value, not `positions[0]`. (3) append is not fused; the existing
`attention_kv_append` precedes the launch. (4) FP32 output is also stored into
the existing `attn.o.raw` slot. (5) no zero-padding rows (grid covers exactly rows).
V values outside FP16 range overflow, as in NInfer.

past>0: query row r has absolute position `past + r` and attends keys
`0..=past + r` (bottom-right alignment); key tiles past `past + q0 + tile_rows - 1`
are not visited and keys beyond it in the last tile are zero-filled (never read
from the NaN-poisoned tail). GQA: head h reads KV head h/6.

## Wiring

`src/kernels/cuda/stream_forward/prompt_attention_schedule.rs` (env + parse
tests), `prompt_attention.rs` (handle, admission, launch, report).
`layers::attention`: staged (M=1) and split (M<=8) keep priority; then prompt for
rows >= 9 when selected; otherwise the baseline kernel. Admission is checked before
the first enqueue. Graph position path rejects it (decode graphs are M=1 anyway).
Planner: unchanged; the existing attention op already reads `attn.qp.values`
and writes `attn.o.values`/`attn.o.raw`; K/V are session state (or FP8 BF16 scratch),
not arena buffers.

## Check

`xtask specialize attention-prompt-check --ptx P --device N --output F`: ten
synthetic cases (9..512 rows, past 0..1001, unaligned tiles, NaN-poisoned tail,
magnitude 8), guard bytes, input immutability, event timing. Expected values from
the existing FP64 oracle; gates in `reference/attention_prompt.rs`
(abs 1e-5 + 2e-3 x visible |V| bound per component, per-head raw L2 2e-3, BF16 ==
RNE(raw)). Budgets derive from FP16 probability rounding (2^-11 relative).

## Pending

Host build/clippy, NVPTX build and PTX inspection (no `.local` depot; register
count near 255 is the main spill risk), GPU check, three sanitizers, stream
model comparison, quality gate, prefill timing.
