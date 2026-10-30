# Native MTP tiny-row norms and draft attention

Base HEAD `88e269f4eb0a809260944d7fab7278594ed24c06` (rebased from
`f001625a15`); NInfer pin `2c94555b8a74c3feff25df8a50b767c22961e559`.
CPU-only implementation and offline gates, 2026-10-30. No GPU command or
GPU0 lock was used. The grouped BF16 kernel, including the divergent-barrier
fix in `shared_scores`, comes from that HEAD; this candidate does not edit it.

## A: the aggregate hides two slow norms

The full matched inventory is
`evidence/parity4-20261025/verify-round-reattribution-20261030.md`.
BF16 MTP's 1650 embedding norms cost 0.197913 ms/round (11.755 us/call);
388 residual norms cost 0.057700 (14.574 us/call). Residual-add and paired
SwiGLU together cost only 0.007405 ms/round, about 0.94 us/call.
They are already faster than the corresponding NInfer launches in this
capture. Optimizing the aggregate's 9.16 us as if all four entries were
equally slow would target the wrong kernels. FP8 has the same pattern.

Our `kernels/nvptx/embedding_norm.rs:194-257` walks twenty scalar columns
per lane twice at D5120. The first pass interleaves loads, stores and
dependent FP32 add/multiply; five CTA barriers reduce 256 partial sums.
`residual_norm.rs:222-264` repeats that structure with nine barriers.
Both use one 256-thread CTA per row, so the traced grids are just 1..5.
Neither global bandwidth nor a shortage of total launched CTAs explains
the difference by itself: NInfer also launches one CTA per row.

NInfer `src/ops/normalization/rmsnorm/kernel/cta.cuh:11-69` uses the
`<Epilogue1,256,10,true,5120>` instance: ten BF16x2 pairs per lane,
prefetched weights, register-held values, warp/block reduction and a
single published rsqrt. Our exact path uses separately rounded multiply
and add, sqrt and division; replacing those with NInfer's pair sum and
rsqrt is CHANGED, not an exact scheduling optimization.

Logical bytes per D5120 row, excluding cache effects and IDs:

| Operator | Reads | Writes | Total |
| --- | ---: | ---: | ---: |
| Existing embedding norm | 30,720 | 40,960 | 71,680 |
| Register-held embedding norm | 20,480 | 40,960 | 61,440 |
| Existing residual norm | 40,960 | 40,960 | 81,920 |
| Register-held residual norm | 30,720 | 40,960 | 71,680 |
| NInfer standalone norm | 20,480 | 10,240 | 30,720 |

Our residual and FP32 diagnostic outputs remain present to preserve the
ABI and exact output contract. NInfer's residual-add is separate.
`ops/elementwise/residual_add.cu:35-47` moves eight BF16 elements per
lane (three CTAs for D5120 versus our twenty scalar CTAs), 30,720 bytes
per row. `ops/elementwise/silu_mul.cu:86-119` handles BF16 pairs in groups
of four; its traced grid is 17 versus our 68. Both touch 104,448 bytes
for D17408 gate/up/output. The different grids alone do not justify
changing already sub-microsecond entries.

`MESH_SPECIALIZE_MTP_OPS=off|on`, default off, selects
`mtp_embedding_norm_wide` and `mtp_residual_norm_wide` only for native
MTP-owned D5120 norms with 1..5 rows. Eager embedding/norm and captured
draft stem/output use the same selector. Target norms and wide prefill
are unchanged. Residual norm preloads inputs and weights, retains the
rounded sum, and replaces the last five shared-tree steps with the same
lane-pair shuffle tree. The ascending per-lane accumulation, all rounded
FP32 operations and final BF16 conversion remain unchanged. EXACT is
expected, not GPU-certified. `mtp-ops-check` checks ten cases against
independent scalar references, preserves 2e-6 absolute plus 2e-6 relative
tolerance and the existing BF16 rounding bound, and additionally requires
all three output byte arrays to equal baseline and repeat, with guards.

The resource repair gives both kernels twenty literal-index slots per
thread using the existing compile-time unroll macro. The embedding entry
is D5120-specific in `mtp_norm.rs`, so the legacy general-width wide
kernel and target dispatch remain untouched. Every array access resolves
to a constant before code generation; lane assignment and accumulation
order are unchanged.

## Teacher work is real, but not a removable whole forward

Our `cuda/stream_forward/speculation/decode.rs:760-839` normalizes target
verify hidden, forwards the accepted teacher rows and retains the last
hidden row and its proposal as next round's seed. Earlier teacher rows'
post-KV hidden values are dead; their K/V is live. NInfer
`src/models/qwen3_5/execution/mtp.cpp:238-268` implements `mtp_history`
with stem, K/V projections, key norm, RoPE and append only. Its
`mtp_forward` at lines 174-236 remains necessary for proposal hidden.

Our full teacher forward rotates the next proposal into teacher time;
NInfer's cycle has four proposal forwards plus K/V-only history updates.
The inventory has 388 versus 360 BF16 Q4 heads and 355 versus 328 FP8,
not matched acceptance trajectories. Replacing our entire teacher with
history would remove the next seed. Splitting prefix history from a last
full row requires preserving C8-versus-C4 projection reduction behavior,
attention partitions, cursor commit and device-chain lifetimes. The
existing wide KV helper even falls back to per-row C4 below five rows.
It is therefore not a proven cheap EXACT deletion. This candidate keeps
teacher semantics intact and does not claim that confounder disappeared.

## B: partial scheduling and redundant merge statistics

All draft attention has D256, 24 query heads, four KV heads, six queries
per group. At 8K the grid envelope is [4,85,1]. One row's BF16 K/V is
33,554,432 logical bytes; FP8 codes plus FP16 scales are 16,908,288 bytes.
Q adds 12,288 bytes per query row. The 85-slot FP32 partial workspace is
24 * 85 * 258 * 4 = 2,105,280 bytes per row, read again by merge.
Actual traffic depends on active splits, padding, cache and fusion.

Our BF16 single-row path uses 192 threads, six SIMT head warps and
16-key staging (`attention_split.rs`). Multirow teacher uses the fine
SIMT kernel. NInfer's `Bf16KvGroupedMmaSchedule<16,32,2,2,1>` means one
16-query tile, 32 keys, two cooperating KV warps, 64 actual threads with
128 launch bound and two-block minimum (`kernels/causal/bf16/schedule.cuh:9-29`).
It uses BF16 QK, FP16 probabilities/V for PV, and fused cache append.
At 8192 live keys its BF16 partition has 128 keys/split, 64 active slots.
Our separate append remains necessary for the contiguous cache contract.

The opt-in BF16 draft path reuses the committed grouped verify kernel and
its live partition for rows 1..5: 128 threads, two QK producers, four
channel-half PV consumers, 48 KiB static shared, high+low BF16 P and BF16 V.
This is a reusable intermediate candidate, not an implementation of the
exact NInfer two-KV-warp schedule. It preserves the independent oracle's
precision budget instead of silently replacing BF16 V with FP16 V.
`verify-attention-mma-check --rows 1` now includes M1 at 1/512/8192/32767
visible keys, all teacher row counts, poisoned tails, positional equality
and repeated output equality. Established FP64 budgets are unchanged.

Our FP8 partial already has 256 threads and 32 keys for M1, matching the
gross geometry of NInfer `Fp8KvGroupedMmaSchedule<1,8,32,2,true>`.
The missed mechanism is query preparation:
`kv_fp8_grouped_mma/tile.rs:127-176` serially transforms six query rows,
using sixteen CTA barriers for each H256 butterfly, nine for max and one
for publication: 156 barriers before K/V work. NInfer
`kernels/causal/fp8/grouped_mma.cuh:189-219` assigns one warp per row.
The withdrawn candidate instantiated the existing grouped body with the established
warp-query implementation from `kv_fp8_verify_v2/query.rs`. Six warps
transform six M1 queries concurrently; the later tile barrier publishes
all query codes and scales. Partition, MMA, scale arithmetic, V conversion
and high+low P are unchanged. Partial bytes must equal baseline exactly.
Multirow teacher used the analogous warp transform with its existing
64-key body; it does not inherit target-verify single-plane P arithmetic.

The rejected resource repair computed one eight-key QK fragment through all eight
K steps before advancing to the next fragment, and finishes each PV
channel pair before loading the next pair. Q remains in shared memory.
Each score and output accumulator retains its original K-step and
high/low probability order. These loops are candidate-only branches;
the original grouped entries kept their original generated bodies. Both
attempts spilled; all four FP8 candidate entries and their operator wrapper
were removed. FP8 eager and graph attention now retain the original partial
and reducer regardless of `MESH_SPECIALIZE_MTP_ATTENTION`. Norms remain
available in both KV modes.

The old `attention_split_reduce.rs` recomputes online max/rescale for
every channel through every split. The retained BF16 candidate uses the existing
`fp8_kv_verify_v2_merge`, computing weights and denominator once per CTA.
It consumes natural-unit maxima (unlike NInfer BF16 log2 maxima).
Changing merge order makes B CHANGED overall. The withdrawn FP8 checker
required unchanged 0.02 maximum/0.002 mean error versus independent FP64,
exact partial bytes, and exact eager/positional/repeat BF16 and FP32 bytes;
it was never executed and does not qualify the rejected experiment.

`MESH_SPECIALIZE_MTP_ATTENTION=off|on` is independent of A and default off.
Both selections are recorded in `execution.stream_forward.mtp_ops` and
`mtp_attention`, whose scope explicitly records the withdrawn FP8 experiment.
No target attention selection changes automatically.

## Offline gates and negative resource evidence

Fresh HEAD archive at `RT/helper-mtpops`, including vattn dependency and
only this candidate overlay. RT is the helper-context Carrack root.
Own target `RT/tmp/target-mtpops`; every Cargo invocation holds the build
lock. Rust nightly-2026-09-25, SM120a, CUDA 13.4.92 ptxas.
Fmt check, 1831 library tests (one existing ignored), check, warning-denying
Clippy, release xtask, PTX and driver-transformed ptxas all pass.
The PTX recipe preserves the two register caps from `inputs/headbundle2.sh`.

| Entry | Registers | Stack bytes | Spill stores / loads |
| --- | ---: | ---: | ---: |
| mtp_embedding_norm_wide | 105 | 0 | 0 / 0 |
| mtp_residual_norm_wide | 80 | 0 | 0 / 0 |
| BF16 grouped partial, eager and position | 207 | 0 | 0 / 0 |
| natural merge | 40 | 0 | 0 / 0 |

All retained entries must pass an explicit ptxas zero-stack/zero-spill
gate. Initial local arrays (96/160-byte stack) are replaced by literal
indices. The failed FP8 resource attempts remain in parent artifacts:
`mtpops-gates/initial/ptxas.log` and `compact-attempt/ptxas.log`.
Initial M1 had 104-byte stack and 104/120-byte spills; teacher had 272-byte
stack and 268/288-byte spills. The smaller-live-state loop-order attempt
still had M1 112-byte stack, 112/128-byte spills; teacher by-value had
272-byte stack, 272/292-byte spills and positional had 288-byte stack,
288/304-byte spills. The FP8 experiment was withdrawn, not qualified.
The unchanged general-width `embedding_norm_bf16_wide` and original FP8
entries can still have their pre-existing resources; neither is retained
as an MTP candidate. No speedup or gap closure is claimed.

The parent runner stops on failed operators, then runs seven alternating
pairs for A in BF16 and FP8, and for B in BF16 only: 42 model runs,
pg19-8k, 256 outputs. Exact A requires IDs/rounds/acceptance equality;
CHANGED B records cross-arm identity and requires within-arm determinism.
Draft/teacher/verify and wall ms per round are all retained.
GPU operators, model timing, sanitizers and quality are NOT RUN here.
Miri cannot execute NVPTX inline assembly or CUDA driver calls.
