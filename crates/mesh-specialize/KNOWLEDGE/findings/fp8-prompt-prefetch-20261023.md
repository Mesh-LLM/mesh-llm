# FP8 prompt MMA prefetch and register lifetimes

Status: implemented on base 1b7948d4c, required local checks pass. GPU arithmetic,
sanitizers, ptxas register/spill counts and model timing are not measured here.
The lane runs on an Apple M4 Max without CUDA; the lead qualifies SM120a on Carrack.
Flag remains `MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=off|on`, default off, CHANGED.
The grouped rotated-K prerequisite and all host dispatch/launch code are unchanged.

## Measured motivation

The October 22 qualification measured 97.1 ms versus 78.1 ms for BF16 tiled
prompt attention at 8K, and 1233.9 versus 1193.3 ms at 32K. The old prompt MMA
kernel used 255 registers, 260 bytes spill stores, 244 bytes spill loads and a
232-byte stack. Those are baseline measurements, not results for this revision.

## Schedule and memory ownership

Reference: NInfer 64d10fbf, `N:ops/softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh`:
184-199 (issue/prologue), 220-231 (V expansion before QK), 294-297 (release
codes/scales and prefetch), and 437-438 (wait and publish at the loop end).

The first tile is issued, committed, waited and published once. Each iteration
converts V into its separate FP16 arena, computes QK and applies K/Q scales,
then barriers. All readers of K/KS and VC/VS have now finished. The next tile's
code copies and scale stores may overwrite those buffers while current-tile
softmax and PV use only registers and the FP16 V arena. At the loop end each
thread waits for its outstanding copies; a CTA barrier publishes the next tile
and prevents next-tile V conversion from racing another warp's current PV.
The final tile issues nothing and needs no copy wait. Empty partitions issue
nothing, keep the existing zero partials, and take only uniform barriers.

Shared offsets remain Q=0, K=32768, VC=49152, V=65536, QS=98304,
KS=98816 and VS=99072. Total dynamic shared stays 99,328 bytes; no static
shared storage is added. Double-buffering codes and FP32 scales would add
33,280 bytes, reaching 132,608 bytes, beyond the SM120 99 KiB per-block
opt-in shared limit. Single buffering therefore follows the reference order
rather than changing launch geometry or adding an unlaunchable buffer.

## Register lifetime changes

V expansion now runs before the 32 score registers exist. Softmax rescales
the output accumulator and previous row sums before generating probabilities,
so alpha/previous-state temporaries die before P is packed. Each FP16 pair is
bit-packed into already-consumed score slots; no separate 16-word P array is
materialized. For score fragment N and half H, the source slots are 4N+2H
and 4N+2H+1 and the destination is 2N+H, never an unread source slot. PV reads
only the first 16 packed words, four per K step, preserving K/N MMA order.
The output accumulator remains 128 FP32 registers per thread.

Expected effect: lower peak live ranges during V conversion and softmax/PV
transition, aiming to remove the measured spills without shrinking the tile.
Physical register allocation and spill elimination require ptxas; Rust PTX
compilation alone cannot establish them. Arithmetic expressions, reduction
order, quantization, causal bounds, split selection and partial format remain
unchanged; the feature remains CHANGED relative to the OFF attention path.

## Qualification

Keep `xtask specialize kv-fp8-prompt-mma-check` unchanged. It compares raw
and BF16 results against independent host FP64 dot/softmax/PV on decoded,
inverse-rotated K. Shapes are rows 64/512/2048/513 and past 0/2048/30719,
with splits 1/selected/8, sampled query edges/stride points, every head/channel,
guard bytes, repeat stability and null-raw output checks. Existing maximum
absolute 2e-2 and mean absolute 2e-3 limits remain intact; failure exits nonzero.

For model timing set `MESH_SPECIALIZE_KV_DTYPE=fp8`,
`MESH_SPECIALIZE_KV_FP8_GROUPED=on`,
`MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on`,
`MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT=off` and retain the ninfer/tiled prompt
schedule. Compare against M3 alone with all other controls fixed. Expect
prompt-attention and target-prefill time to fall; no speedup is claimed until
paired model measurements and the unchanged operator check pass.

Local checks (2026-10-23, serialized cargo-slot): mesh-specialize formatting,
native and x86_64-unknown-linux-gnu Clippy with warnings denied, 926 library
tests, native xtask Clippy and nightly-2026-09-25 SM120a NVPTX build all exit 0.
The separate device-source rustfmt check initially found wrapping in stage_kv;
after formatting it exits 0 and the rebuilt PTX is byte-identical. The emitted
prompt kernel has no explicit local storage, but ptxas may still introduce spills.
All 109 shared declarations are unique within their module/function scope;
attention_prompt_shared is declared once at module scope and both prompt entries
appear once. The build retains seven unrelated warnings in
fp8_a8_prefill_tma_tiles.rs and native_mtp_q8_projection/instructions.rs.

Supplemental no-console-print exits 1 on unchanged retained evidence:
KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs
lines 78, 266 and 284. It also reports an unrelated aws-lc macOS deployment-target
linker warning. No product print calls were added and those evidence files were
not modified. NVPTX inline assembly cannot be exercised by host Miri; real GPU
operator and sanitizer checks remain with the lead, as required by this lane.

Durable rule: single-buffer asynchronous prefetch is safe only after every
reader of both codes and scales finishes, and the next conversion must wait
until every warp has finished consuming the current converted V tile.
