# Qwen3.8-27B execution-technique coverage

Status: INCOMPLETE. A matching kernel name or source structure does not establish
equal performance, runtime ownership or numerical behavior. This matrix applies
only to Qwen3.8-27B NVFP4 on Carrack GPU0, against pinned NInfer
`2c94555b8a74c3feff25df8a50b767c22961e559`.

## Current qualification updates

The BF16 context8192/stride4096 default verify and decode slices now passed their
complete independent comparisons: eight verify gates and nine decode gates, plus
the stricter +0.1% control-relative NLL ceiling in both modes. Each fresh-process
repeat matched all four score files byte for byte and all full-vocabulary logit
hashes. Verify mean NLL was 1.4387418857557415 and decode 1.4387695256064812,
versus exact control 1.445488252494407 and the pinned reference
1.4446754970944995. `quality-bf16-context8192-{verify,decode}-summary.json` bind
those results. These are default-stack quality slices, not canonical arithmetic,
FP8 windows, ordinary/speculative identity or matched performance.

The BF16 context512/stride256 default verify and decode slices now passed their
complete independent quality comparisons: eight verify gates and nine decode
gates, plus the stricter +0.1% control-relative NLL ceiling in both modes.
Each fresh-process repeat matched all four score files byte for byte and all
full-vocabulary logit hashes. Mean NLL was 1.613965828358325 for verify and
1.6140329006201761 for decode, versus exact control 1.6214176456943856.
`quality-bf16-context512-{verify,decode}-summary.json` binds those results.
These are default-stack quality slices, not canonical or combined-candidate
quality, ordinary/speculative identity, other windows, or matched performance.

Combined shared-MLP BF16 eager qualification completed 56 cases. Its launcher
then failed while iterating a legitimate null pre-initialization draft snapshot.
The corrected predicate preserves that null and rejects one-sided state changes.
All 56 saved reports were re-adjudicated without inference and every raw hash
was checked; `combined-shared-bf16-eager-recovered.json` binds the partition.
Only the three unrun combined partitions were resumed in a new output root.

The six nearby BF16 EOS prefixes all stopped immediately and remain negative
midround evidence. The new short-answer prompt discovery uses the matching
embedded tokenizer resource and unchanged EOS IDs/gates; hardware results are
pending. The original two BF16 midround rows remain unmet.

`pinned-verify-shape-ledger-20261026.md` now records actual current source routes,
including attention-input T2..5 and FP8 MLP-down T2..4 sliced-K paths that differ
from the Rust baseline SIMT selection. A standalone comparison of existing
FP8 down projection families passed native compiler/reference tests and is queued
for device numerics and event timing. No selector was changed from that source
observation. The inactive exact-current-C8 pipeline and real-weight checks also
remain queued; neither is promoted from compiler success.

The requirement rows below retain their mechanism-level obligations. These
updates supersede earlier queued statements only within the named bounded
scopes; no row is matched or superior until all its comparison evidence passes.

| Required mechanism | Current source and measured evidence | Remaining acceptance evidence |
| --- | --- | --- |
| Draft FC | `mtp_q8_prefill_schedule.rs` independently selects FC and KV. Existing C8 and R64/K64 entries have actual operator/resource evidence. K64 is slower in the retained two-pair model result. The inactive vector FC passed five exact dyadic shape checks against current C8 and old R64. The full-chunk-only selector retained 256 target IDs in all eight BF16/FP8 short/8K pairs, with six actual vector enqueues in each long candidate. All three focused strict sanitizers passed five shapes and twelve runs per shape. | Keep the selector off: both FP8 long pairs increased rounds from 93 to 94 and regressed whole-request time by about 0.60%, despite about 11 ms less draft prefill. BF16 improved about 0.34% with changed acceptance. Independent quality, full-stack safety, seven-pair statistics and NInfer comparison remain required; no kernel-only acceptance-confounded claim. |
| Prompt attention | `kv_fp8_prompt_mma_v3.rs`, its pure launch-bound owner, and Rust device v3 contain packed V, overlapping copy/math and full/fringe softmax. Both implementations have two CTA barriers per key tile; a barrier-count advantage is not established. The default FP8 context4096 decode and verify quality slices passed all comparison gates, repeatability, and the explicit +0.1% overall NLL ceiling. | Other required KV/window quality, complete sanitizer evidence and matched kernel/request measurements. The combined quality result does not isolate the prompt kernel's cost. |
| Quantization | Row quantizers and FP8 codec paths retain explicit exact/reciprocal controls. Reciprocal has operator evidence but changed acceptance and no established request gain. | Keep exact default; qualify any proposed arithmetic change independently. |
| Prefill normalization | `norm_prefill.rs` retains virtual-512 reduction. The isolated rsqrt candidate passed 84 operator cases with unchanged resources, but three alternating pairs showed no gain. | Keep exact default; do not infer NInfer parity from the new rsqrt opcode. |
| GDN normalization/gating | `gdn_fusion_schedule.rs` contains the promoted verify fused-gating parser. Its process resolver had incorrectly bypassed that default. Explicit on repairs the measured 2047-row continuation failure. Default FP8 context4096 decode and verify each passed the complete 49,148-target same-KV NLL/determinism comparison and independent replay. | Complete unset/on/off selection evidence, safety and long continuation checks remain, including the historical default 8K divergence. A combined quality pass does not close those obligations. |
| GDN convolution precision | NInfer `input_conv/fp8/convolution.cu` fuses T2/T3 projection accumulators into convolution; `kernels/conv.cuh` retains FP32 projected history within that window and publishes BF16 records. The default local path rounds earlier. An opt-in FP32-window epilogue passed ten operator cases and actual MTP1 application. | The candidate does not fuse projection itself and its two paired model trials showed no gain. It stays off; whole-model identity, T3 application, NLL and safety are not qualified. |
| GDN recurrence/recovery | Actual Verify/Fold/Teacher cursor receipts, failure cleanup and exact Run/Skip boundary comparisons exist. The default-off canonical target passed all 224 literal boundary cases with exact ordinary/speculative IDs and Run/Skip state/hidden results. All twenty canonical failure-cleanup cases subsequently passed across both KV and eager/graph modes. Historical default arithmetic divergence remains retained. | Two BF16 midround-EOS scenarios remain unmet; all six nearby-prefix attempts stopped immediately. The distinct short-answer discovery is queued with unchanged EOS gates. Bounded scorer application was restarted after repairing a missing corpus path. Complete canonical quality and request performance remain open. Its prior two-pair request cost is negative, so exactness alone does not qualify a replacement. |
| Verify projections | `verify_schedule.rs` chooses shape-specific A16 SIMT/sliced-K paths and paired parents. `pinned-verify-shape-ledger-20261026.md` records the current fused and segmented reference routes, including differences in attention input and FP8/NVFP4 down projections. | Actual matched resources, numerical and timing evidence remain required. The existing FP8 down-family diagnostic is queued; source mapping and compiler success alone do not qualify equal or superior execution. |
| Graph/device control | Decode/verify graphs bind actual state addresses and capacity; device proposal chains and request-scoped draft graphs exist. Failure tests with draft graphs on retire actual reader owners and recover successfully. | Full graph/eager rejection/EOS/interleaving and sanitizer qualification; no batched-executor equivalence yet. |
| Session initialization/reuse | All 224 literal boundary cases passed under the explicit canonical arithmetic candidate, covering both KV formats, eager/graph, four fresh/retained/fused placements, and depths one/four. All twenty canonical injected-failure cleanup cases passed. Physical capacity rejection also has separate default-stack receipts. | Two BF16 midround-EOS cases and current affected-stack safety remain open. The boundary matrix does not establish default-stack continuation or serving performance parity. |
| Scheduler/executor | Real CUDA submit/poll/commit/cancel/discard/drain passed both KV formats and eager/graph settings, including fresh-owner replay. The live two-owner adapter passed twenty actual forwards per partition, rotation `[0,1,0,1,0,1]`, queued cancellation and retirement of two reservations. `live-scheduler-prefix-four-partition-proof.json` binds the actual reports. | Broad pressure, fairness/cancellation admission, affected-stack safety and paired request performance remain open; no concurrent GPU batching claim. |
| Context/cache ownership | Real CUDA VMM reserves stable virtual addresses and maps physical target-state pages only through the pending KV frontier. All four dense/paged model partitions retained 32 IDs and cursor state over two repetitions. Actual physical target backing was 8.05% of logical capacity for BF16 and 16.89% for FP8. Distinct-owner sparse fork, full defined-state/hidden/logit continuation, and restore after eviction also passed all four partitions. | Explicit graph replay-counter proof and affected-stack safety remain queued; broad pressure, matched request performance and actual process peak memory remain open. Mapped target bytes are not process peak memory. Dense remains default and draft stays dense. |
| Prefix reuse | Packed target-state/full-hidden restore and two suffix continuations after eviction passed both KV formats and eager/graph settings. Live ordinary requests also retained all 32 IDs and cursor 137, with one insert/two hits and 106 computed/212 restored prompt tokens per partition. `paged-fork-prefix-model-proof.json` and the live scheduler/prefix receipt bind separate scopes. | Paired latency, broader eviction/pressure, affected-stack safety and draft rebuild under request-level prefix reuse remain open; no complete prefix-parity claim. |
| Sampling | The optimized ordinary oracle compared all 248,320 probabilities at 64 actual rows with zero observed error/support mismatch. Actual mapped-q stochastic MTP passed BF16/FP8 depths one/four with rejection/residual/bonus and seeded replay. Committed-prefix reuse matched full rebuild IDs and complete round decisions across all four partitions, reducing draft rows from 1,569..2,040 to 135..150. | Broader long/tool quality, affected-stack safety, paired request performance and NInfer RNG/acceptance equivalence remain open. Bounded exact reuse is not complete sampling technique parity. |
| Benchmark semantics | Certified Rust statistics, source-bound raw receipt import, serial matched process runner, and shared PTX exporter are committed. All eight actual BF16/FP8 ordinary/MTP4 producer-to-collector cells passed prompt-ID/hash, same-process warmup/measure ordering, exact call-return subtraction and ordinary-target joins. Final admission correctly remained INCOMPLETE with 49 missing-evidence reasons and zero admitted metrics. | Raw NInfer input-ID/call-return proof remains unresolved; external adapter is unapproved. Actual peak memory, complete 35-cell seven-pair matrix and named-kernel attribution are absent. Older MTP raw-identity reports have null reader/release clocks and do not qualify that later integration. |

The standalone canonical FP8 projection now passed 535 actual cases and all
three sanitizers. It lifts independent token rows while preserving every raw
FP32 and BF16 output bit of ordinary M1 projection, with 40 registers and no
local or shared memory. Ordinary entry PTX matches its retained original after
local-label normalization. This is one inactive projection slice, not a complete
canonical verify implementation or performance result.

The complete canonical boundary matrix is now bound by
`canonical-full-boundary-matrix-summary.json` and its four partition summaries.
Every one of the 224 raw case digests was rechecked before the local evidence
commit. This closes that literal boundary coverage only. The inactive shared
NVFP4 down/SwiGLU candidates passed 75 actual exact cases each and their
seven-group event timings are retained in `post-reboot-kernel-observations.json`.
Both shared operators separately passed all three 45-case bounded sanitizers
and all four BF16/FP8 eager/graph boundary partitions. Shared-down's two BF16
8K request pairs retained all IDs and acceptance and reported about 4.5% lower
call-return cost; FP8 reductions were about 4.7%. Shared-SwiGLU also retained
all IDs and acceptance in both KV formats, with substantial BF16 timing variance.
The combined trial completed seven pairs per KV: median request-cost ratios were
0.75779 for BF16 and 0.74410 for FP8, with all output IDs and full acceptance
decisions exact. All pairs, including FP8's 0.80807 outlier, remain in the
independent bootstrap/log-t diagnostics. The older tool reports null reader/owner
release clocks; this does not qualify the later final timing contract. Complete
combined boundaries, quality, and the newly batched four-partition full-stack
racecheck remain running or queued. This is not final NInfer parity or promotion.
`shared-kernel-offline-resources.md` distinguishes ptxas observations from CUDA
driver JIT measurements. No inferior or unsupported mechanism is marked matched.

The user-authorized reboot ended all waiting test processes. Interrupted scopes
were restarted separately; the completed bounded results are recorded above.
Full quality, combined shared-operator, EOS and graph-counter scopes remain
open. Exit 255 from the old SSH sessions is an interruption, not an operator
verdict. The existing
NInfer service restarted on GPU0. The user subsequently authorized stopping it
until the project ends; GPU trials are running serially again. Its build and
configuration remain untouched, and final cleanup must restore the unit.
`reboot-recovery-20261026.json` records the completed trial and quiet window.

The recovered default FP8 context4096 decode trial and fresh-process repeat were
complete before shutdown. CPU adjudication after return passed all nine gates,
and parent byte comparisons passed for all four score files. The verify slice
also passed all eight gates. Their separate quality summaries bind raw manifests
and full-logit repeatability. These results do not qualify canonical arithmetic,
cross-engine tokenizer identity, other quality windows, or request throughput.

Real interleaved-session isolation also passed BF16 and FP8 in eager and graph
modes, comparing full logits/hidden and active state after 24 alternating
forwards per partition. Actual graph update and replay counters are retained in
`interleaving-checkpoint.json`. This closes that bounded session-isolation proof,
not numerical ordinary/MTP identity or scheduler fairness.

The detailed source observations and failed trials are retained in
`continuation-divergence.md`, `fc-assembly-observations.md`,
`norm-rsqrt-checkpoint.md`, `statistics-certification.md` and
`ptx-export-verification.md`. Required rows above are not silently removed because
an isolated candidate was negative or the current prototype is serial.

No row with remaining evidence is considered matched or superior. The final
`verify-techniques.sh` and its machine evidence check must adjudicate the complete
matrix, not merely test that this Markdown file exists.

The final performance gate now requires target-prefill, matched decode and
full-request metrics for all pairs. `parity_contract/validate.rs` marks all three
as gating metrics and records missing pairs as incomplete. The retained
`missing_or_slower_prefill_decode_and_full_request_cannot_pass` regression checks
both missing observations and slower costs. The certified numeric reducer and
RNG traversal are unchanged. A passing wall/memory pair alone cannot satisfy
the performance criterion. All 53 deterministic technique-verifier contract
tests passed after the reboot recovery; synthetic checker fixtures remain
distinct from actual runtime parity evidence.

## Verify projection source mapping, 2026-10-29

Pinned NInfer `2c94555b` selects verify projections by exact token count
(source paths relative to `src/ops/linear`):

| Projection | NInfer selection | Our default stack | Our canonical exact stack |
| --- | --- | --- | --- |
| NVFP4 down-add N5120 K17408 | `add/nvfp4/shapes/n5120_k17408.cu::select_a16`: T1 GEMV (4 chains); T2..T5 SIMT `Nvfp4A16SimtSchedule<4,1,2,16,T,1,TokenPacked>` (one FMA chain per row/token, 4 warps); T6..8 sliced-K MMA | `nvfp4_a16_small_t_w4s2` (port of `nvfp4_a16_sliced_k_mma`) | `nvfp4_down_shared_t*` (ordinary 4-chain order shared across tokens; weight prefetch, `b3f76df569`) |
| NVFP4 SwiGLU N34816 K5120 | `swiglu/nvfp4/shapes/n34816_k5120/a16.cu::launch_nvfp4_swiglu_small_t`: T<=2 SIMT; T3..8 sliced-K MMA `Nvfp4SlicedInstance<8,8,2>` | `nvfp4_swiglu_small_t_w8s2` (sliced-K MMA port) | `nvfp4_swiglu_shared_t*` |

Consequence: NInfer's verify arithmetic differs from its own T1 decode
arithmetic (chain count, and tensor-core accumulation for SwiGLU), so NInfer
does not keep ordinary/speculative bit identity. Our canonical stack adds that
identity as a stricter contract; it is not an NInfer mechanism. The default
stack's verify kernels are the matching technique and are qualified on quality
(BF16 512/4096/8192 verify and decode PASS); FP8 quality rows are queued.
A request-level default-vs-canonical A/B and a NInfer-order one-chain down
candidate (`nvfp4_down_simt1_t2..t5`) are queued on GPU0. No row here claims
equal or superior execution until those measurements land.

Request A/B result (`default-vs-canonical-request-ab.json`, 7 alternating pairs,
pg19-8k, 8192 in, 256 out, MTP4): the default verify kernels cost 17.96 ms per
verify round in BF16 and 16.97 ms in FP8, versus 21.97 and 21.61 ms for the
canonical exact stack. NInfer measured 16.54 and 16.30 ms on the same prompt.
Request ratios (default/canonical) were 0.967 BF16 and 0.817 FP8, but output IDs
differ in every pair, so those ratios include acceptance differences.
