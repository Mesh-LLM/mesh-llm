# Qwen3.8-27B execution-technique coverage

Status: INCOMPLETE. A matching kernel name or source structure does not establish
equal performance, runtime ownership or numerical behavior. This matrix applies
only to Qwen3.8-27B NVFP4 on Carrack GPU0, against pinned NInfer
`2c94555b8a74c3feff25df8a50b767c22961e559`.

## Refresh at 2b1543595a, 2026-10-31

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

Current count: 5 NEEDS-FINAL-RUN (Draft FC, GDN normalization/gating, GDN
convolution precision, GDN recurrence/recovery, Benchmark semantics) and 10 OPEN.

`bash verify-techniques.sh ROOT` cannot pass for any ROOT today. Against a copy
of this directory it exits 1 with six global errors and 15/15 incomplete rows. No
`technique-evidence.json`, `ninfer-technique-runtime-v1` report or
`final-engine-parity` report exists. `test-techniques.sh` still passes its 53
synthetic checker tests, which certify the checker only. The ranked gap list with
GPU cost is kept outside the tree (`.omo/notes/technique-gaps.md`).

Changes since the previous revision of this file. The two BF16 midround-EOS rows
are met. The Prompt-attention barrier comparison is a source-line comparison, not
a hypothesis. FP8 quality passes all six windows. NInfer peak memory at matched
capacity removed the earlier apparent 6 GB advantage. Today's promotions are
reflected in the rows: MTP FC MMA, verify attention auto, token-chain zero, FP8
producer mainloop, MTP wide norms, fused prefill quant and FP8 V vector. Five-row
projection, PDL draft/verify and device proposal are uncommitted and are named
only as pending actions.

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

| Required mechanism | Class at 2b1543595a | Current source and measured evidence | Remaining acceptance evidence |
| --- | --- | --- | --- |
| Draft FC | NEEDS-FINAL-RUN | Unset `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL` selects `mma` (`src/kernels/mtp_q8_prefill_schedule.rs:69`, device `kernels/nvptx/native_mtp_q8_fc_r64t128/mma.rs`), the tiled R64T128 Q8 MMA form of NInfer `src/ops/linear/kernels/q8/q8_a16_mma.cuh:47` used by `src/models/qwen3_5/execution/mtp.cpp:97`. Committed 2094d80696 (`mtp-fc-mma-promotion-20261030.md`): 8K draft prefill 29.66 -> 11.08 ms BF16 and 29.76 -> 11.16 ms FP8, first IDs identical 30/30, sanitizers clean. The pre-promotion prefill attribution put NInfer's FC about 18.6 ms below the old C8 path, so the remaining difference is near zero but has not been re-measured. The vector-FC selector stays off, as before. | NInfer-side FC operator and resource observations (CPU: `cuobjdump --dump-resource-usage` on the pinned build), plus a post-promotion prefill re-attribution. The throughput check needs ratio <= 1, and the old gap closes to about 1.00, so this check can fail on noise. |
| Prompt attention | OPEN (technique) | Rust v3 (`kernels/nvptx/attention_prompt_fp8_mma_v3.rs`, owner `src/kernels/kv_fp8_prompt_mma_v3.rs:20`) against NInfer `src/ops/softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh:39`. The barrier statement is source-backed and not a hypothesis. Both kernels have two CTA barriers inside the key loop (ours `:72` and `:97`, NInfer `:296` and `:438`) and two outside it (ours `:45` and `:67`, NInfer `:114` and `:212`). Measured 8K prefill (`prefill-kernel-attribution-20261029.md`): FP8 `attention_prompt_fp8_mma_v3_k_rotated` 66.41 ms vs `mxfp8_kv_tiled_mma_kernel` 58.62 ms (+13%), merge +0.98 ms; BF16 `attention_prompt_bf16_tiled` 78.76 ms vs `bf16_kv_tiled_mma_kernel` (`causal/bf16/tiled_mma.cuh:15`) 75.24 ms (+4.7%). Quality now passes all 12 default-stack windows (BF16 and FP8, 512/4096/8192, verify and decode). | ncu (prefill-attn-ncu-20261031b/d) attributes the FP8 producer gap: chunk 0 571 vs 474 us. Coalesced Q loads fixed (577b99011e, 0.994). Q-staging bank conflicts were removed and gave no gain (rejected, findings/prompt-q-bank-conflicts-20261031.md). The rest is the main-loop instruction mix (+4.5%), and the merge is +7.9%. BF16: the in-shared V conversion needs a cache-format change. Sanitizer rows run in the final qualification. |
| Quantization | OPEN (evidence) | Unset `MESH_SPECIALIZE_PREFILL_FUSED_QUANT` fuses residual, RMSNorm and FP8/NVFP4 activation quantize on three prefill edges (`src/kernels/cuda/stream_forward/prefill_fused_quant.rs:20,32`, committed ddf91df6d5, EXACT, prefill 0.9920-0.9954). NInfer launches `fp8_a8_quantize_kernel` separately (`src/ops/linear/kernels/fp8/fp8_a8.cu:22`, codec `src/ops/common/quant/fp8.cuh:20`; NVFP4 `src/ops/linear/kernels/nvfp4/nvfp4_a4.cu:35`). Verify round: ours 0 vs NInfer 0.098 ms/round activation quantize (reattr e7f863fe14). Before the fusion, prefill quantize was +3.72 ms FP8 and +3.05 ms NVFP4 at 8K. Reciprocal quantizer stays opt-in. | The post-fusion prefill quantize share has not been measured. NInfer-side bytes/scale operator comparison. |
| Prefill normalization | OPEN (technique) | `norm_kernel.rs` / `prefill_residual_norm.rs` plus the fused-quant edges, against NInfer `src/ops/normalization/rmsnorm/kernel/cta.cuh:12` (`rmsnorm_cta/warp/d128_bf16x2`). Pre-fusion 8K prefill norms 13.85 vs 10.15 ms (+3.70). The decode-side MTP wide norms were promoted in 6aec9da837 (decode round 0.9897). Target norms/residual are still +0.081 ms/round BF16 and +0.083 FP8 in verify (reattr). The rsqrt candidate showed no gain. | Post-fusion prefill norm attribution, a decode target-norm kernel that closes +0.08 ms/round, and NInfer resource observations. |
| GDN normalization/gating | NEEDS-FINAL-RUN | Unset `MESH_SPECIALIZE_GDN_FUSION_SCHEDULE` selects `ninfer` and unset `MESH_SPECIALIZE_VERIFY_FUSED_GDN` selects `on` (`src/kernels/cuda/stream_forward/gdn_fusion_schedule.rs:49,57`). `resolve_verify` (`:62-68`) maps NotPresent to the default, so the earlier resolver bypass is not present at HEAD. NInfer `src/ops/linear_attention/gated_delta_net/control/kernels/norm.cuh:11`, plan `control/plan.cpp:14`. Verify round: GDN norm/A-B/control -0.012 and output gating/norm -0.016 ms/round (ours faster). All 12 default quality windows pass. | A default-selection receipt (unset/on/off resolved names from the execution report). The continuation check has to be redefined as quality and state recovery, because NInfer itself diverges ordinary vs MTP4 at token 4 (`speculative-identity-ours-vs-ninfer-20261029.md`). Qualification sanitizer rows are unrun. |
| GDN convolution precision | NEEDS-FINAL-RUN | Ours rounds projected history earlier (`conv_prefill.rs:24`, verify `gdn_verify_conv_v2`); NInfer fuses T2/T3 projection accumulators (`input_conv/fp8/convolution.cu`, `input_conv/kernels/conv.cuh`). Measured verify convolution 0.064 vs 0.132 ms/round and GDN QKV/Z+output projections -0.039 ms/round (ours faster, reattr e7f863fe14). All 12 default quality windows pass despite the rounding difference. The FP32-window candidate stays off. | NInfer operator observations (`ninfer_causal_conv1d_silu_bench`), and `t2-t3-application` evidence at T3 (only MTP1 exists). The precision difference stays recorded as a structural difference, not a quality failure. |
| GDN recurrence/recovery | NEEDS-FINAL-RUN | Midround EOS is no longer unmet. The short chat fixture `ok` (22 tokens) produced `[3793,248046]` with 4 discarded outputs under Run and Skip in both BF16 graph partitions (`/data/parity4-evidence-20261025/canonical-short-eos-discovery-20261029`). Rows `eos/bf16/{off,auto}/midround` then passed in the 256/256 core qualification at fb5ae9ecbc (`core-qualification-head-fb5ae9ecbc.md`; driver commit 785cdf8fb1). 224 boundary cases and 20 failure-cleanup cases pass. Recurrence kernel +0.050 ms/round BF16, but the recurrence/prepare/control/fold family is -0.011 (reattr). NInfer `recurrence/chunked/recurrence.cu:153`, checkpoints `src/models/qwen3_5/session/checkpoints.cpp:10`. | Re-run the core rows, including midround EOS, on the final bundle. Define the identity oracle as state-recovery equivalence; NInfer does not keep bit identity. |
| Verify projections | OPEN (technique) | `src/kernels/cuda/stream_forward/verify_schedule.rs:39,295` against NInfer `src/ops/linear/add/nvfp4/shapes/n5120_k17408.cu:8` (`select_a16`) and `swiglu/nvfp4/shapes/n34816_k5120/a16.cu:31`. Verify round: NVFP4 MLP gate/up+down 5.80 vs 5.70 ms/round BF16 (+0.098) and +0.079 FP8. FP8 GDN projections are ours-faster. The five-row FP8 projection (`MESH_SPECIALIZE_FIVEROW_PROJ`, uncommitted) measured 0.9957 BF16 / 0.9949 FP8 verify with identical IDs. The 2026-10-26 FP8 down-family device run never executed: `/data/parity4-evidence-20261025/verify-down-family-comparison` is empty. | Five-row is promoted (40c494c4bb, verify 0.9957/0.9949). Remaining: the NVFP4 MLP gap (~0.08-0.10 ms/round, NVFP4 GEMV ncu still pending) and both-side resources and numerics in the final run. |
| Prefill NVFP4 projections (A4 MMA) | OPEN (technique) | Down-add `kernels/nvptx/nvfp4_a4_small.rs` `nvfp4_a4_linear_add_prefill_t{32,64}ldm_r128` and gate/up `nvfp4_a4_swiglu.rs` `t128ldm_r128_w16` against NInfer `src/ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh` `Nvfp4A4MmaSchedule<_,128,256,..>`: same K256 two-stage layout, 128 B rows, row&7 XOR, 16 B scale copies, 2x4 / 4x4 warp grids, equal instructions, occupancy, DRAM bytes, L2 hit rate and waves. Operand copy policy now matches NInfer `Cache::cg` (`nvfp4_schedule.cuh` defaults, `pipeline.cuh:32-36`): a124d96902 streams r128 code chunks with `cp.async.cg` (SASS `LDGSTS.E.BYPASS.128`), prefill 0.968 / 0.998 / 0.958 at 32 / 64 / 106 rows, IDs 9/9, sanitizers clean (`cg-san-04661dc7a7`). Remaining per-launch gap is bandwidth utilisation: ours 66 % / 55 % of peak vs NInfer 76 % / 66 % (gate/up / down, saved ncu). Rejected with receipts (instruction trimming, all neutral): lane-XOR (5bdc8052da), operand hoist (3e990b911f), branch-free staging (04661dc7a7), regrouped ldmatrix addressing (7af78b316f); lane-keyed swizzle compiled to identical SASS (51b2e21f50). Findings: `nvfp4-small-r128-20261102.md`, `nvfp4-swiglu-r128-w16-design-20261102.md`. | Close the remaining bandwidth-utilisation gap (bytes in flight per SM) or show it is not a NInfer technique we lack; re-measure per-launch times on the final bundle (`inputs/gateup106-ncu-w16.sh` queued). |
| Prefill FP8 projections (A8 MMA and small-row sliced-K) | OPEN (promotion pending) | A8: `kernels/nvptx/fp8_a8_prefill_tma*.rs` against NInfer `src/ops/linear/kernels/fp8/fp8_a8_mma.cuh`; already `cp.async.cg` like NInfer `fp8_schedule.cuh:177`; epilogue scale hoist promoted (ff7738d81e). Small rows: NInfer `Fp8SlicedInstance<T,W,S>` (`src/ops/linear/add/fp8/shapes/*.cu`) ported as `kernels/nvptx/a16_verify/fp8_sliced.rs`, routed by `stream_forward/fp8_prefill_sliced.rs` on BF16-backed inputs only (d88ee568db), including NInfer's 17..24-row two-slice `<16,4,2>` route (765998ddf4). Gates: operator oracle 49/49 (`sliced-oracle-9f3741a9e0`); NLL +0.0099 / -0.049 / -0.028 % at 9 / 16 / 24-row forwards, about -0.41 % vs NInfer, repeat scores bit-identical (`sliced-nll3-d88ee568db`); timing 0.738 / 0.694 / 0.735 at 9 / 16 / 24 tokens, every pair faster (`sliced-time-765998ddf4`). synccheck found a tail-duplicated aligned barrier in `reduce`; fixed with non-aligned `barrier.sync` (8a5fe4dc3f); a static audit found no other verify kernel with the pattern. Findings: `fp8-prefill-sliced-design-20261102.md`, `fp8-technique-diff-20261102.md`. | Fixed-bundle sanitizers (`inputs/sliced-san2.sh`), two-slice 24-row NLL (`inputs/sliced-nll4.sh`), then default-on promotion. Separate 9-token prefill pathology (69.5 ms off / 51 ms on vs 26 ms at 16) under profile (`inputs/prefill9-nsys.sh`). FP8 diff deltas 5-7 (sub-512 split-K, native cvt, FP32 plane) not started. |
| Graph/device control | OPEN (technique) | Graphs: `verify_graph_exec.rs:29`, `decode_graph_exec.rs:27`. The token chain is zeroed once (`resident_native_mtp_forward/device_tokens.rs:124`, e7f863fe14). The proposal-to-verify handoff still downloads on the host (`device_tokens/routing.rs:202`): 0.135 ms/round vs NInfer 0.007, because NInfer prepares verify IDs on device (`src/ops/sequence/verify.cu:95`, `src/models/qwen3_5/program/decode.cpp:116`). Further gaps: graph-boundary +0.023 BF16 / +0.097 FP8, and eager launch +0.042 ms/round (draft chain not graphed by default). NInfer graphs `src/core/decode_graph.cpp:96`, PDL `src/core/pdl.cuh:43`. | Device proposal (a8f0018ee2, auto) and PDL on the verify graph (a774762e87, auto) are committed; PDL on the draft chain was rejected (decode 1.0000/1.0003). Remaining: final-stack sanitizer rows and graph/eager, rejection and EOS rows in the final qualification (qualification-final-5826883463). |
| Session initialization/reuse | OPEN (technique) | `MESH_SPECIALIZE_SESSION_ZERO` defaults to selective (`src/kernels/session_zero.rs:11,23`, a96acf789a). Cold TTFT 159 vs 141 ms at 2080 tokens and 642 vs 574 ms at 8224 (1.12-1.13x, `session-zero-ttft-ab-20261029.md`), measured before the FP8 mainloop, MTP FC and fused-quant prefill promotions. The literal boundary and failure matrices pass (canonical). NInfer `src/models/qwen3_5/session/binding.cpp`, `capture.cpp`. | Cold-request TTFT at or below NInfer (it is a gating `target_prefill_ms`/`full_request_ms` input). Default-stack fresh-poison/retained-fused receipts. |
| Scheduler/executor | OPEN (harness) | Live two-owner adapter `src/kernels/cuda/stream_forward/executor.rs:27`, `live-scheduler-prefix-four-partition-proof.json`. NInfer `src/runtime/executor/execution_pool.h:63` (`try_reserve`) has no bench. | Fairness, admission and in-flight cancellation harnesses on both sides. No concurrent batching exists. |
| Context/cache ownership | OPEN (evidence) | Context storage `src/kernels/cuda/resident_state/backing.rs:14,23` (dense default; paged needs selective zero). The adapter now matches capacity (60197e8029): NInfer peak 30686 -> 24372 MiB with explicit 3540948992 B (`ninfer-matched-capacity-20261030.md`, NInfer `include/ninfer/types.h:47`, `src/runtime/engine/context_capacity.cpp:138`). Ours is about 24.3-25.1 GB, so memory is near parity, not lower. An older 32767 matched run had ours 1.03-1.06x. `paged-explicit-graph-identity-observation.json` still has `replay_counter_qualified:false`. | `peak_memory_bytes` <= 1 at every cell in the final run (32767 is at risk). Graph replay-counter receipt. |
| Prefix reuse | OPEN (harness) | `src/kernels/cuda/stream_forward/prefix_checkpoint.rs:39`. Semantics match: both engines reuse only the exact repeat (sched/prefix 2026-10-29). The exact-hit restore was 129 ms vs NInfer 1 ms before the zero-skip fix 89fa214434 (`prefix-restore-zeroing-20261029.md`); no post-fix receipt exists. NInfer `src/runtime/engine/context_cache/prefix_index.h:14,26` has no bench. | A post-fix restore latency receipt, an in-flight-retirement case, and NInfer-side observations through the adapter. |
| Sampling | OPEN (evidence) | `src/kernels/sampling_request.rs:16-22` (presence/frequency penalties), `src/kernels/cuda/stream_forward/stochastic.rs:574`. NInfer `src/ops/sampling/sample/entry.cpp:18`, acceptance `acceptance/greedy_drafts/kernel.cuh:8,25` (penalties are applied inside acceptance). Our 64-row real-logit oracle and seeded stochastic MTP pass. | NInfer target-distribution (`ninfer_sampling_select_bench` on the same 64 rows), penalty observations, and an RNG/acceptance equivalence definition. |
| Benchmark semantics | NEEDS-FINAL-RUN | Adapter approved and built (`final-ninfer-adapter`, call-return clock exact in `ninfer-one-cell-job-proof.json`), matched capacity enforced by the collector, both-side named-kernel attribution (reattr e7f863fe14), final ROOT prepared with FINAL_PRECHECK_PASS on 42800f6278. Gate: `tools/xtask/src/specialize/parity_contract/validate.rs:430-475`, `statistics.rs:156` (pass needs median <= 1 and 1/upper CI >= 0.97). | Rebuild the bundle at the final HEAD, run quality-rows (8 missing rows; the task row is a 4-item smoke), then run the 490-job final parity. |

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
