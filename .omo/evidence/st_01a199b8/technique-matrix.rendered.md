# Qwen3.8-27B execution-technique coverage

Status: INCOMPLETE. A matching kernel name or source structure does not establish
equal performance, runtime ownership or numerical behavior. This matrix applies
only to Qwen3.8-27B NVFP4 on Carrack GPU0, against pinned NInfer
`2c94555b8a74c3feff25df8a50b767c22961e559`.

## Runtime refresh at d712954489

Runtime statements below refer to d712954489. Evidence tooling and receipts may
come from later commits and do not change that runtime revision. The 2b1543595a
classification and checker counts below are historical, not a final verdict. The
table has 17 displayed rows; the existing checker still requires its literal 15
mechanisms. Supplemental rows do not change that inventory.

## Historical refresh at 2b1543595a, 2026-10-31

The mechanism table below has been re-read against local HEAD 2b1543595a and the
pinned NInfer source on Carrack. Each row now carries one class:

- MATCHED/SUPERIOR: current evidence meets every check in
  `technique-evidence-contract.md`. No row qualifies, because the checker also
  needs a final parity report and a two-sided runtime report for every row.
- NEEDS-FINAL-RUN: the technique is at or ahead of NInfer on current
  measurements. Only the final parity, qualification and technique-runtime
  artifacts are missing.
- OPEN: a real technique gap (measured slower), an evidence gap, or a missing
  harness.

At 2b1543595a: 5 NEEDS-FINAL-RUN (Draft FC, GDN normalization/gating, GDN
convolution precision, GDN recurrence/recovery, Benchmark semantics) and 10 OPEN.

At that checkpoint, `bash verify-techniques.sh ROOT` against a copy
of this directory exited 1 with six global errors and 15/15 incomplete rows. No
`technique-evidence.json`, `ninfer-technique-runtime-v1` report or
`final-engine-parity` report exists. `test-techniques.sh` still passes its 53
synthetic checker tests, which certify the checker only. The ranked gap list with
GPU cost is kept outside the tree (`.omo/notes/technique-gaps.md`).

Changes since the previous revision of this file. The two BF16 midround-EOS rows
are met. The Prompt-attention barrier comparison is a source-line comparison, not
a hypothesis. FP8 quality passes all six windows. NInfer peak memory at matched
capacity removed the earlier apparent 6 GB advantage. Today's promotions are
reflected in the rows: MTP FC MMA, verify attention auto, token-chain zero, FP8
producer mainloop, MTP wide norms, fused prefill quant and FP8 V vector.
Five-row projection, verify PDL and device proposal were later promoted; draft
PDL was rejected. Their historical measurements are scoped in the rows below.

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
midround evidence. The short-answer discovery then passed on 2026-10-29. Fixture
`ok` (22 input IDs, `short-eos-fixtures.json`) retained `[3793,248046]` and
discarded four outputs under both Run and Skip, in BF16 graph off and auto, with
the unchanged EOS IDs and gates
(`/data/parity4-evidence-20261025/canonical-short-eos-discovery-20261029/matched-fixture.json`).
`run-qualification.sh` has used that fixture since 785cdf8fb1, and
`eos/bf16/{off,auto}/midround` passed in the 256/256 core qualification at
fb5ae9ecbc. The two BF16 midround rows are met. They must be re-run on the final
bundle.

`pinned-verify-shape-ledger-20261026.md` now records actual current source routes,
including attention-input T2..5 and FP8 MLP-down T2..4 sliced-K paths that differ
from the Rust baseline SIMT selection. A standalone comparison of existing
FP8 down projection families passed native compiler/reference tests. Its device
run never produced output: `/data/parity4-evidence-20261025/verify-down-family-comparison`
and `-strict-safety` are empty as of 2026-10-31. No selector was changed from that source
observation. The inactive exact-current-C8 pipeline and real-weight checks also
remain queued; neither is promoted from compiler success.

The requirement rows below retain their mechanism-level obligations. These
updates supersede earlier queued statements only within the named bounded
scopes; no row is matched or superior until all its comparison evidence passes.

| Required mechanism | Working class | Current source and measured evidence | Remaining acceptance evidence |
| --- | --- | --- | --- |
| Draft FC | NEEDS-FINAL-RUN | Unset `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL` selects MMA for 49..2048 rows; 1..48 use C4/C8 (`src/kernels/mtp_q8_prefill_schedule.rs`, `kernels/nvptx/native_mtp_q8_fc_r64t128/mma.rs`), comparable to NInfer `src/ops/linear/kernels/q8/q8_a16_mma.cuh` and `src/models/qwen3_5/execution/mtp.cpp`. In the 2094d80696 promotion evidence, 8K draft prefill was 29.66 -> 11.08 ms BF16 and 29.76 -> 11.16 ms FP8, first IDs identical 30/30 (`mtp-fc-mma-promotion-20261030.md`). Filtered synccheck/racecheck and eager memcheck were clean; graph memcheck had a target-state mismatch with zero sanitizer errors, before any draft launch. The vector FC stays off. | NInfer FC operator and resource observations, post-promotion prefill re-attribution, and final-stack safety. The pre-promotion 18.6 ms FC gap suggests near parity but is not a new measurement; the <= 1 throughput gate can fail on noise. |
| Prompt attention | OPEN (technique) | Rust v3 (`kernels/nvptx/attention_prompt_fp8_mma_v3.rs`, owner `src/kernels/kv_fp8_prompt_mma_v3.rs:20`) against NInfer `src/ops/softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh:39`. The barrier statement is source-backed and not a hypothesis. Both kernels have two CTA barriers inside the key loop (ours `:72` and `:97`, NInfer `:296` and `:438`) and two outside it (ours `:45` and `:67`, NInfer `:114` and `:212`). Measured 8K prefill (`prefill-kernel-attribution-20261029.md`): FP8 `attention_prompt_fp8_mma_v3_k_rotated` 66.41 ms vs `mxfp8_kv_tiled_mma_kernel` 58.62 ms (+13%), merge +0.98 ms; BF16 `attention_prompt_bf16_tiled` 78.76 ms vs `bf16_kv_tiled_mma_kernel` (`causal/bf16/tiled_mma.cuh:15`) 75.24 ms (+4.7%). Quality now passes all 12 default-stack windows (BF16 and FP8, 512/4096/8192, verify and decode). | ncu (prefill-attn-ncu-20261031b/d) attributes the FP8 producer gap: chunk 0 571 vs 474 us. Coalesced Q loads fixed (577b99011e, 0.994). Q-staging bank conflicts were removed and gave no gain (rejected, findings/prompt-q-bank-conflicts-20261031.md). The rest is the main-loop instruction mix (+4.5%), and the merge is +7.9%. BF16: the in-shared V conversion needs a cache-format change. Sanitizer rows run in the final qualification. |
| Quantization | OPEN (evidence) | Unset `MESH_SPECIALIZE_PREFILL_FUSED_QUANT` fuses residual, RMSNorm and FP8/NVFP4 activation quantize on three prefill edges (`src/kernels/cuda/stream_forward/prefill_fused_quant.rs:20,32`, committed ddf91df6d5, EXACT, prefill 0.9920-0.9954). NInfer launches `fp8_a8_quantize_kernel` separately (`src/ops/linear/kernels/fp8/fp8_a8.cu:22`, codec `src/ops/common/quant/fp8.cuh:20`; NVFP4 `src/ops/linear/kernels/nvfp4/nvfp4_a4.cu:35`). Verify round: ours 0 vs NInfer 0.098 ms/round activation quantize (reattr e7f863fe14). Before the fusion, prefill quantize was +3.72 ms FP8 and +3.05 ms NVFP4 at 8K. Reciprocal quantizer stays opt-in. | The post-fusion prefill quantize share has not been measured. NInfer-side bytes/scale operator comparison. |
| Prefill normalization | OPEN (technique) | `norm_kernel.rs` / `prefill_residual_norm.rs` plus the fused-quant edges, against NInfer `src/ops/normalization/rmsnorm/kernel/cta.cuh:12` (`rmsnorm_cta/warp/d128_bf16x2`). Pre-fusion 8K prefill norms 13.85 vs 10.15 ms (+3.70). The decode-side MTP wide norms were promoted in 6aec9da837 (decode round 0.9897). Target norms/residual are still +0.081 ms/round BF16 and +0.083 FP8 in verify (reattr). The rsqrt candidate showed no gain. | Post-fusion prefill norm attribution, a decode target-norm kernel that closes +0.08 ms/round, and NInfer resource observations. |
| GDN normalization/gating | NEEDS-FINAL-RUN | Unset `MESH_SPECIALIZE_GDN_FUSION_SCHEDULE` selects `ninfer` and unset `MESH_SPECIALIZE_VERIFY_FUSED_GDN` selects `on` (`src/kernels/cuda/stream_forward/gdn_fusion_schedule.rs:49,57`). `resolve_verify` (`:62-68`) maps NotPresent to the default, so the earlier resolver bypass is not present at HEAD. NInfer `src/ops/linear_attention/gated_delta_net/control/kernels/norm.cuh:11`, plan `control/plan.cpp:14`. Verify round: GDN norm/A-B/control -0.012 and output gating/norm -0.016 ms/round (ours faster). All 12 default quality windows pass. | A default-selection receipt (unset/on/off resolved names from the execution report). The continuation check has to be redefined as quality and state recovery, because NInfer itself diverges ordinary vs MTP4 at token 4 (`speculative-identity-ours-vs-ninfer-20261029.md`). Qualification sanitizer rows are unrun. |
| GDN convolution precision | NEEDS-FINAL-RUN | Ours rounds projected history earlier (`conv_prefill.rs:24`, verify `gdn_verify_conv_v2`); NInfer fuses T2/T3 projection accumulators (`input_conv/fp8/convolution.cu`, `input_conv/kernels/conv.cuh`). Measured verify convolution 0.064 vs 0.132 ms/round and GDN QKV/Z+output projections -0.039 ms/round (ours faster, reattr e7f863fe14). All 12 default quality windows pass despite the rounding difference. The FP32-window candidate stays off. | NInfer operator observations (`ninfer_causal_conv1d_silu_bench`), and `t2-t3-application` evidence at T3 (only MTP1 exists). The precision difference stays recorded as a structural difference, not a quality failure. |
| GDN recurrence/recovery | NEEDS-FINAL-RUN | Midround EOS is no longer unmet. The short chat fixture `ok` (22 tokens) produced `[3793,248046]` with 4 discarded outputs under Run and Skip in both BF16 graph partitions (`/data/parity4-evidence-20261025/canonical-short-eos-discovery-20261029`). Rows `eos/bf16/{off,auto}/midround` then passed in the 256/256 core qualification at fb5ae9ecbc (`core-qualification-head-fb5ae9ecbc.md`; driver commit 785cdf8fb1). 224 boundary cases and 20 failure-cleanup cases pass. Recurrence kernel +0.050 ms/round BF16, but the recurrence/prepare/control/fold family is -0.011 (reattr). NInfer `recurrence/chunked/recurrence.cu:153`, checkpoints `src/models/qwen3_5/session/checkpoints.cpp:10`. | Re-run the core rows, including midround EOS, on the final bundle. Define the identity oracle as state-recovery equivalence; NInfer does not keep bit identity. |
| Verify projections | OPEN (technique) | `src/kernels/cuda/stream_forward/verify_schedule.rs` and `verify_schedule/fiverow.rs` against NInfer `src/ops/linear/add/nvfp4/shapes/n5120_k17408.cu` and `swiglu/nvfp4/shapes/n34816_k5120/a16.cu`. Five-row FP8 segments default on for the two K=5120 GDN and attention sets (`MESH_SPECIALIZE_FIVEROW_PROJ=off` is the control; 40c494c4bb). Historical f001625a15-plus-patch A/B: verify ratios 0.9957 BF16 / 0.9949 FP8, IDs and acceptance identical 14/14; focused operator and sanitizers passed (`fiverow-projection-promotion-20261030.md`). At e7f863fe14, NVFP4 MLP gate/up+down was +0.098 ms/round BF16 and +0.079 FP8 versus NInfer; FP8 GDN projections were faster. The 2026-10-26 FP8 down-family device run produced no output. | Close or explain the NVFP4 MLP gap, obtain both-side resources and numerics, and run final-stack qualification. |
| Prefill NVFP4 projections (A4 MMA) | OPEN (technique) | Default r128 down-add t32/t64 and gate/up t128 w16 entries use K256 two-stage layouts (`src/kernels/cuda/stream_forward/nvfp4_a4_tile.rs`, `kernels/nvptx/nvfp4_a4_small.rs`, `nvfp4_a4_swiglu.rs`); r128 operand code copies use `cp.async.cg` as in NInfer `src/ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh`. At a124d96902 vs 765998ddf4, prefill ratios were 0.9684 / 0.9984 / 0.9581 at 32 / 64 / 106 rows, IDs 9/9; 04661dc7a7 sanitizer runs were clean. The 765998ddf4 w16 ncu comparison measured 114.5 vs 105.8 us, before the cg change; the earlier 8-warp gate/up and down bandwidth figures are historical, not current. Lane-XOR, operand hoist, branch-free staging and regrouped addressing were rejected or neutral (`../../findings/nvfp4-small-r128-20261102.md`, `../../findings/nvfp4-swiglu-r128-w16-design-20261102.md`). | Re-measure gate/up and down on the final bundle, close or explain any remaining NInfer technique gap, and retain both-side resources and final-stack safety. |
| Prefill FP8 projections (A8 MMA and small-row sliced-K) | OPEN (evidence) | A8 uses `kernels/nvptx/fp8_a8_prefill_tma*.rs`; scale hoist was promoted at ff7738d81e. `MESH_SPECIALIZE_FP8_PREFILL_SLICED` now defaults on (`off` is control); `stream_forward/fp8_prefill_sliced.rs` selects shape-specific 6..24-row BF16-input sliced-K, including the two-slice 17..24 route. GDN QKV/Z at 6..10 rows route through `stream_forward/layers.rs`; `MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED` separately defaults off for attention 9..11 (`attention_projections.rs`), with attention default-off GPU qualification pending. Historical 9f3741a9e0 oracle 49/49, d88ee568db NLL 9/16/24 passes, 765998ddf4 two-slice 24-row NLL pass and 8a5fe4dc3f sanitizers follow the retained initial NLL and synccheck failures (`../../findings/fp8-prefill-sliced-design-20261102.md`). For GDN candidate 61d5e2a4f1, NLL 6/8/9/10 passed and the independent oracle passed 58/58 including ten full-width cases; the 8-row English-reference domain rose 0.127130% (`gdn-sliced-qualification.md`). | GDN 6..10 row sanitizer instrumentation, timing and producer-transition checks remain pending; the first attempts failed CLI parsing before instrumentation. Qualify attention default-off on GPU, preserve the 9-token pathology and FP8 technique gaps, and run final-stack quality/safety and both-side comparisons. |
| Graph/device control | OPEN (technique) | `verify_graph_exec.rs` / `decode_graph_exec.rs` own graph execution. Unset `MESH_SPECIALIZE_DEVICE_PROPOSAL` selects auto: for host-seed device-suffix rounds, verify waits on the draft event and receives proposal IDs on device while host readback overlaps verify; off and inapplicable modes retain the host path (`src/kernels/device_proposal.rs`, `stream_forward/speculation/decode/device_proposal.rs`, a8f0018ee2). Unset `MESH_SPECIALIZE_PDL` selects auto for eligible verify scope (a774762e87); draft PDL was rejected. At e7f863fe14, the old host handoff cost 0.135 ms/round vs NInfer 0.007; this is not the current-path attribution. Historical device-proposal A/B ratios were 0.9984 BF16 / 0.9987 FP8, IDs and acceptance identical 14/14; memcheck/synccheck were clean (`../../findings/device-proposal-20261031.md`). Verify PDL sanitizers were pending in `../../findings/pdl-verify-20261030.md`. | Reattribute the final stack against NInfer `src/ops/sequence/verify.cu` and `src/core/decode_graph.cpp`; complete final-stack sanitizers and graph/eager, rejection and EOS qualification. |
| Session initialization/reuse | OPEN (technique) | `MESH_SPECIALIZE_SESSION_ZERO` defaults to selective (`src/kernels/session_zero.rs:11,23`, a96acf789a). Cold TTFT 159 vs 141 ms at 2080 tokens and 642 vs 574 ms at 8224 (1.12-1.13x, `session-zero-ttft-ab-20261029.md`), measured before the FP8 mainloop, MTP FC and fused-quant prefill promotions. The literal boundary and failure matrices pass (canonical). NInfer `src/models/qwen3_5/session/binding.cpp`, `capture.cpp`. | Cold-request TTFT at or below NInfer (it is a gating `target_prefill_ms`/`full_request_ms` input). Default-stack fresh-poison/retained-fused receipts. |
| Scheduler/executor | OPEN (harness) | Live two-owner adapter `src/kernels/cuda/stream_forward/executor.rs:27`, `live-scheduler-prefix-four-partition-proof.json`. NInfer `src/runtime/executor/execution_pool.h:63` (`try_reserve`) has no bench. | Fairness, admission and in-flight cancellation harnesses on both sides. No concurrent batching exists. |
| Context/cache ownership | OPEN (evidence) | Context storage `src/kernels/cuda/resident_state/backing.rs:14,23` (dense default; paged needs selective zero). The adapter now matches capacity (60197e8029): NInfer peak 30686 -> 24372 MiB with explicit 3540948992 B (`ninfer-matched-capacity-20261030.md`, NInfer `include/ninfer/types.h:47`, `src/runtime/engine/context_capacity.cpp:138`). Ours is about 24.3-25.1 GB, so memory is near parity, not lower. An older 32767 matched run had ours 1.03-1.06x. `paged-explicit-graph-identity-observation.json` still has `replay_counter_qualified:false`. | `peak_memory_bytes` <= 1 at every cell in the final run (32767 is at risk). Graph replay-counter receipt. |
| Prefix reuse | OPEN (harness) | `src/kernels/cuda/stream_forward/prefix_checkpoint.rs:39`. Semantics match: both engines reuse only the exact repeat (sched/prefix 2026-10-29). The exact-hit restore was 129 ms vs NInfer 1 ms before the zero-skip fix 89fa214434 (`prefix-restore-zeroing-20261029.md`); no post-fix receipt exists. NInfer `src/runtime/engine/context_cache/prefix_index.h:14,26` has no bench. | A post-fix restore latency receipt, an in-flight-retirement case, and NInfer-side observations through the adapter. |
| Sampling | OPEN (evidence) | `src/kernels/sampling_request.rs:16-22` (presence/frequency penalties), `src/kernels/cuda/stream_forward/stochastic.rs:574`. NInfer `src/ops/sampling/sample/entry.cpp:18`, acceptance `acceptance/greedy_drafts/kernel.cuh:8,25` (penalties are applied inside acceptance). Our 64-row real-logit oracle and seeded stochastic MTP pass. | NInfer target-distribution (`ninfer_sampling_select_bench` on the same 64 rows), penalty observations, and an RNG/acceptance equivalence definition. |
| Benchmark semantics | NEEDS-FINAL-RUN | `ninfer-one-cell-job-proof.json` records one real adapter cell with exact call-return clock and prompt IDs, but no peak-memory observation; it is not paired parity evidence. Collector capacity matching and named-kernel attribution were recorded at 60197e8029 and e7f863fe14. The `FINAL_PRECHECK_PASS` ROOT at 42800f6278 is historical, not a final-run pass. The runtime baseline is d712954489; later evidence-tool revisions must be identified separately. `tools/xtask/src/specialize/parity_contract/validate.rs` and `statistics.rs` gate cost median <= 1 and reciprocal upper confidence bound >= 0.97. | Bind final runtime and tool artifacts, complete quality and 406-row qualification, and run the 35-cell, seven-pair, 490-process final parity matrix including peak memory. No final parity or technique report is claimed. |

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
(BF16 and FP8 512/4096/8192 verify and decode PASS). The request-level
default-vs-canonical A/B landed (below). The NInfer-order one-chain down candidate
(`nvfp4_down_simt1_t2..t5`) was rejected: 75/75 cases were within the oracle, but
T5 ran at 1.066x the shared form. The default verify NVFP4 MLP is still
+0.098 ms/round BF16 and +0.079 FP8 slower than NInfer (reattr e7f863fe14), so
this row is not matched.

Request A/B result (`default-vs-canonical-request-ab.json`, 7 alternating pairs,
pg19-8k, 8192 in, 256 out, MTP4): the default verify kernels cost 17.96 ms per
verify round in BF16 and 16.97 ms in FP8, versus 21.97 and 21.61 ms for the
canonical exact stack. NInfer measured 16.54 and 16.30 ms on the same prompt.
Request ratios (default/canonical) were 0.967 BF16 and 0.817 FP8, but output IDs
differ in every pair, so those ratios include acceptance differences.
