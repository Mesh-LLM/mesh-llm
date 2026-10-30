# BF16 grouped verify attention repair

Base revision `e69375f63c3866d512578454e209220294c3e86f`, 2026-10-30.
The existing `MESH_SPECIALIZE_VERIFY_ATTENTION_MMA=off|on` selector remains
default off. `on` now reports `grouped_mma_v2`, arithmetic `CHANGED`, the
natural merge entry, split target and actual reserved slots. FP8 is rejected
as before; this repair does not change the FP8 path.

## Cause and change

The October 17 candidate was already correct against the independent
operator oracle and 0.664x v2 operator time at 8192 keys, but not promoted.
Its model IDs diverged, verify NLL was unmeasured (decode NLL exercised the
wrong path), and graph synccheck exited 11. These limitations remain until
the parent runs the new candidate's GPU and quality checks.

The old 128-thread candidate recomputed QK for two channel-half warps and
reloaded Q for each tile. The new 128-thread candidate computes QK only in
the first two warps, sharing scores with the two channel-half partners
through the retired K tile. It retains Q in shared memory. Five rows times
six grouped query heads occupy 30 of 32 packed
rows. K, V and Q each occupy a 16 KiB tile, 48 KiB static shared.
High+low BF16 probabilities preserve the existing oracle budget; V remains
BF16, unlike NInfer's FP16 V cache. This is a schedule repair, not an FP16
cache conversion or a relaxed accuracy gate.

The first resident-register Q attempt spilled at 255 registers (316-byte
spill stores, 344-byte spill loads, 288-byte stack). Shared-resident Q and
single-buffer K/V replace that rejected resource variant. The old attempt's
ptxas log is preserved in the helper delivery evidence. Shared Q alone and
channel-major PV still spilled 100-byte loads/stores. Bounding QK/PV loads,
rescale and epilogue addresses in assembly did not remove those spills;
those attempted helpers were removed. The retained design keeps four
channel-half warps, exchanges scores with two CTA barriers, and avoids
duplicated QK without the two-warp accumulator pressure. Intermediate
resource attempts are retained, not treated as correctness or timings.

NInfer reference: `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b` revision
`2c94555b8a74c3feff25df8a50b767c22961e559`, files under
`src/ops/softmax_attention/`:

- `dense/causal_cache/bf16/instances.h:24` selects
  `Bf16KvGroupedMmaSchedule<32,32,1,2,0>`; schedule.cuh gives 64 threads.
- `kernels/causal/bf16/grouped_mma.cuh:145-289`: resident Q, BF16 QK,
  FP16 PV, raw maxima, FMA exponent and exported log2 maxima.
- `dense/causal_cache/bf16/plan.cpp:30-52`: single-batch five-row target
  `2 * SM_count / 4`; on RTX 5090, 85. Its longer-context extra-CTA rule
  does not apply to a single packed query tile.
- `kernels/causal/bf16/partition.h:22-26`: minimum 64 keys per split,
  rounded to 32-key tiles. This candidate uses the same live rule:
  `max(64, ceil(ceil(live / 85) / 32) * 32)`, then ceiling-divides live.
  512/8192/32767 keys give 8/64/79 active splits. Capture reserves
  `min(ceil(capacity/64),85)` slots, a tested envelope for all replay lengths.
- `kernels/causal/bf16/merge.cuh:15-48,112-132`: parallel max/denominator
  and per-channel weighted sum. We reuse `fp8_kv_verify_v2_merge`, which
  accepts our natural-unit maxima and existing interleaved partial layout.

## Arithmetic and gates

CHANGED versus default split and previous MMA due to partition and reduction
order. NLL <= +0.1% on the verify path and determinism are required before
promotion. Synthetic exact repeated outputs alone are not model determinism.

`verify-attention-mma-check` adds five-row FP64 comparisons at exactly
512, 8192 and 32767 visible keys, plus a repeat-eager bitwise check. It keeps
the established component budget `5e-6 + 3e-5 * max_abs(V)` and head-relative
L2 `1e-3`, exact BF16 RNE of raw output, poisoned tails, guards and input
immutability. Position-entry equality is not claimed as graph replay testing.

Host/PTX resource results are recorded in the delivery report and gate logs.
On Carrack, rustc 1.100.0-nightly (2026-09-24), CUDA 13.4.92 ptxas SM120a:
both partial entries use 207 registers, 49152 shared bytes, zero stack and
zero spills. The reused natural merge uses 40 registers, 2048 shared bytes,
zero stack and spills. Formatting, 1830 library tests (one existing ignored),
warning-denying mesh-specialize/xtask Clippy, Cargo check, release xtask build,
PTX build and ptxas pass. The supplemental no-console scan fails on existing
archived `selected-recurrence-reference-20261017/originals/main.rs` prints.
GPU operator, sanitizer, model NLL, determinism and performance are NOT RUN
by the helper because GPU0 is reserved for the parent. The run script gates
the operator before alternating seven pairs of BF16 MTP4 pg19-8k requests.

## Divergent-barrier repair (2026-10-30)

Graph synccheck of the first revision (BF16 KV, MTP4, 2049-token prompt,
16 outputs, `qwen-prefill-boundary-check`) reported 6016 "Barrier error
detected. Divergent thread(s) in block" at
`attention_split_fine_bf16_mma_position+0x2d30`, launched by
`forward_verify_graph`. In that cubin, `shared_scores` gated the score store
and load on `half`, and LLVM tail-duplicated the publishing `bar.sync 0` into
both arms. The SASS showed `@P4 BAR.SYNC` at 0x2870 (consumer warps, before
their `LDS.128` score loads) and `@!P4 BAR.SYNC` at 0x2d30 (producer warps,
after their stores and softmax max). Here `P4` is `half != 0`. Both
instructions use barrier 0 and the CTA does reach the expected count, but
the two halves of the block arrive at different PCs, and synccheck flags
this. The by-value entry had the same `@P4`/`@!P4` pair at 0x2860/0x2d20.
This is the same LLVM duplication `embedding_norm.rs` documents.

Every warp now stores its 16 score words between the two barriers. Producers
store at the published offset in the retired K tile. Consumers store their
zero registers into a disjoint 4 KiB scratch range at +4096, which nobody
reads. Every warp then reloads the producer words after the second barrier.
No branch encloses a barrier. Producer scores make an exact FP32 bit
round-trip through shared, so all arithmetic after QK sees the same inputs,
and outputs are bitwise identical to the first revision. After the repair,
both entries have five unpredicated `BAR.SYNC` and no predicated barrier.
ptxas reports 208 registers (207 before), 49152 shared bytes and zero stack
or spill. GPU sanitizers and the old-versus-fixed generated-ID comparison
are pending in the parent run.
