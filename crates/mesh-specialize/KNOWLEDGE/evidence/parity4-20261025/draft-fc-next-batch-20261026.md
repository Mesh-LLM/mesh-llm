# Next draft FC experiment, 2026-10-26

## Decision

Implement one default-off Rust candidate: **two-slot asynchronous staging for the
current C8 sliced-K FC, preserving C8 arithmetic and five-row window geometry**.
Do not extend, enable, or promote `vector-2048`, R64T128, or K64. This is a
bounded experiment specification, not a measured improvement or promotion request.

The hypothesis is that C8's serialized copy/wait/compute schedule leaves avoidable
copy latency on the draft-prefill path. Keep its eight split accumulators and
reduction order so a faster projection cannot purchase its gain by changing draft
acceptance. The source proves the serialization, not that memory latency dominates
this kernel. No current source-bound stall-counter evidence establishes that cause.

Only this document was created in this task. No kernel, build, GPU, SSH, service,
Cargo, staging, or commit operation was performed. All performance and sanitizer
numbers below are existing evidence, not new runs.

## What was read and what it establishes

Paths in this section are relative to `crates/mesh-specialize/` unless absolute.
Line references identify the inspected source, not a pinned historical revision.

| Read source | Mechanism established |
| --- | --- |
| `src/kernels/mtp_q8_prefill_schedule.rs:4-9,61-104,123-138` | Independent process-fixed FC/KV selectors. Default FC is Window. T1 uses C4; Window uses C8 otherwise. `vector-2048` selects the vector entry only at T2048. Window grid is `[320,ceil(T/5),1]`; wide grid is `[80,ceil(T/128),1]`. |
| `src/kernels/cuda/resident_native_mtp_forward/execution/wide.rs:171-201,256-316` | Embedding/hidden normalization, concat, FC, then input norm. At least five rows use one scheduled FC launch. Below five rows the caller uses T1 chunks. The model enqueue counter only counts the existing vector entry. |
| `src/kernels/cuda/resident_native_mtp_forward/execution/wide_kv.rs:70-125` | KV-only draft prefill calls the same stem, then K/V projections, key preparation and cache append. FC arithmetic therefore reaches draft cache and later proposals, even when hidden outputs are discarded. |
| `src/kernels/cuda/stream_forward/speculation/decode/draft_prefill.rs:222-235` | Draft prefill normalizes target hidden rows and calls `forward_kv_wide` with the chosen schedule. |
| `src/kernels/cuda/stream_forward/speculation/decode/draft_prefill/wide_q8.rs:1-12,39-47` | Legacy `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=on` overrides both independent selectors for KV-only chunks. It must be off for an FC-only trial. |
| `src/kernels/cuda/native_mtp_q8_fc_operator/launch.rs:249-307` | The real scheduled launcher validates complete resident planes, exact activation extent and 16-byte alignment, then launches 256 threads and the selected grid. Debug tracing reports the actual entry. |
| `kernels/nvptx/native_mtp_q8_sliced_k_fc.rs:36-85,88-124,127-170` | C8 uses two K16 BF16 MMAs per G32 dot, explicit FP32 scale FMAs, eight warp splits and a fixed final reduction. Its K512 staging has 20 iterations. The next copy starts only after consumption and a CTA barrier, followed immediately by wait and another barrier. |
| `kernels/nvptx/native_mtp_q8_sliced_k_fc/staging.rs:8-21,30-100` | C8 already uses aligned 16-byte `cp.async`, not scalar global staging. One 16896-byte slot contains 8192 code bytes, 8192 activation bytes and 512 scale bytes. Activation copies use the unchanged swizzle and RuntimeActive mask. |
| `kernels/nvptx/native_mtp_q8_sliced_k_fc/instructions.rs:30-44,110-164,177-211` | Existing commit/wait, ldmatrix, MMA, FMA and reduction helpers fix the relevant rounding and synchronization semantics. `wait` is `cp.async.wait_group 0`. |
| `kernels/nvptx/native_mtp_q8_fc_r64t128.rs:25-105,147-223` | R64 and K64 use ascending G32 accumulation without C8's sliced reduction; K64 stages two groups synchronously and reuses weights. |
| `kernels/nvptx/native_mtp_q8_fc_vector.rs:79-160,235-284,327-398` | Existing vector candidate already combines aligned synchronous vector copies, named accumulators and constant-index consumption. Recommending those again would repeat that experiment. |

Pinned NInfer was inspected read-only at
`/tmp/ninfer-parity-ulw.eusdSw/ninfer-pinned-interface`, identified by the supplied
HEAD `2c94555b8a74c3feff25df8a50b767c22961e559`.
`src/models/qwen3_5/execution/mtp.cpp:83-107` owns the corresponding normalized
embedding/hidden concat, input projection and input norm. Its
`src/ops/linear/projection/q8/shapes/n5120_k10240.cu:32-41` selects sliced schedules
through 48 tokens and R64T128 above that. Matching that dispatch is not the goal:
the retained Rust wide experiments already show why matching a name is insufficient.
No NInfer source was copied, and its kernel body was not inspected in this task.

## Existing measurements and rejected directions

`fc-vector-model-application.json` records two reversed-order pairs per KV dtype
and prompt length, canonical target enabled, 256 outputs. At 8192 input tokens:

| KV | Draft prefill, control to vector | Whole-request candidate/control | Acceptance |
| --- | --- | --- | --- |
| BF16 pair 0 | 29.272207 to 18.282639 ms | 0.996736795 | Changed decisions, 84 to 84 rounds |
| BF16 pair 1 | 29.260511 to 18.246301 ms | 0.996618391 | Changed decisions, 84 to 84 rounds |
| FP8 pair 0 | 29.479571 to 18.486164 ms | 1.006127831 | Changed decisions, 93 to 94 rounds |
| FP8 pair 1 | 29.616070 to 18.419980 ms | 1.005974327 | Changed decisions, 93 to 94 rounds |

All eight short/long comparisons retained 256 target IDs. Every long candidate
reported six vector enqueues; short candidates reported zero. Thus final target
IDs alone missed the acceptance cost. Two pairs do not qualify performance, and
the noisy BF16 short controls cannot establish a gain with zero candidate use.
The roughly 11 ms is a draft-phase difference, not an isolated FC kernel timing
or a forecast for this proposal.

`fc-vector-strict-focused-safety.json` records clean memcheck, synccheck and
racecheck at T6/127/128/129/2048, twelve runs per shape, filtered to the vector
entry with timing omitted. This closes that focused safety scope only. It does
not qualify model quality, full-stack safety, or a new two-slot kernel. Its later
receipt supersedes the model JSON's pending strict-sanitizer item only within
that focused scope.

`../../findings/mtp-fc-k64-staging-20261025.md` retains K64's negative two-pair
draft-prefill ratio 1.3758 and request ratio 1.0140. `fc-assembly-observations.md`
reports a historical, not currently source-bound, cubin: Window 48 registers,
32 stack bytes; R64 40 registers, 128 stack bytes; K64 102 registers, zero stack.
Its scalar staging and predicate ladders describe those wide entries, not C8's
copy implementation. Static instruction counts are not dynamic bottleneck proof.

The searched knowledge Markdown had no C8 two-slot FC pipeline result. That is a
bounded search finding, not proof nobody tried one. `technique-matrix.md:10`
explicitly keeps the vector selector off. The paired-wide FC/KV trial, reciprocal
quantization and moved draft-history work are also retained negatives in
`../../optimization-followup-20261025.md`. None is part of this candidate.

## Bounded implementation specification

The following names and changes are proposed, not available controls or commands.

1. Add one Rust entry, `native_mtp_q8_sliced_k_fc_c8_pipeline`, beside the C8 owner.
   Reuse the existing C8 consume and reduce/store arithmetic without changing
   fragment mapping, signed-code conversion, scale precision, instruction order,
   cache modifiers or swizzle. Do not fuse normalization, change quantization,
   widen token tiles, repack weights, change split count or add a new epilogue.
2. Allocate two 16896-byte staging slots, aligned to 16 bytes, total 33792 bytes
   of source-declared static shared storage and zero dynamic shared storage.
   Slot stride 16896 preserves alignment. The first slot remains reduction scratch
   only after all copies and consumption have finished. Actual JIT allocation
   rounding, registers, local bytes and occupancy must be measured, not assumed.
3. Prime iteration 0 into slot 0, commit, wait-all, then CTA barrier. For iteration
   i=0..19, enqueue and commit iteration i+1 into the other slot if i<19, then
   consume iteration i from its ready slot. If another iteration exists, wait-all
   and CTA barrier before advancing. The barrier both publishes the next tile
   and proves all warps finished the previous slot before its later reuse.
   All threads follow the same control flow. At most one new copy group is
   outstanding, so retain `wait_group 0`; no wait-depth tuning is in scope.
   Final `reduce_store` retains its initial barrier before scratch reuse.
   This removes the source-level gap between copy and compute, but overlap in
   issued machine code and a latency benefit remain hypotheses until measured.
4. Preserve each split's K sequence `512*i + 64*warp + 32*group`, i=0..19,
   group=0,1. Preserve reduction `((p0+p1)+(p2+p3))+(p4+p5)`, then `+(p6+p7)`,
   with the existing explicit FP32 adds and final BF16 RNE. The two-slot change
   must be EXACT against current C8, not merely exact against old R64.
5. Preserve the five-argument ABI, four pointers and one scalar: signed code bits `[5120,10240]`, FP16
   scales `[5120,320]`, BF16 input `[T,10240]`, BF16 output `[T,5120]`, u32 T.
   Grid `[320,ceil(T/5),1]`, block `[256,1,1]`, no scratch or input padding.
   Keep RuntimeActive copies, including existing inactive-column behavior. Do
   not add speculative global reads for absent tail tokens. Each live output
   must still have exactly one writer; async writes cannot race consumption or
   reduction scratch. Retain existing finite-value and alignment contracts.
6. Add only `Fc::WindowPipeline2048` and proposed parser spelling
   `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=window-pipeline-2048`. Select the new entry
   only at T2048. All other extents retain current C4/C8 dispatch. Default remains
   Window; KV selection stays independent; legacy `Choices::WIDE` stays unchanged.
   Add a successful-enqueue receipt for this entry, not a reuse of the vector
   counter. Process-fixed controls require fresh processes for every arm.

Expected implementation owners are the existing sliced-K FC module and its
staging helper, schedule enum/parser/tests, compilation root if needed, the
focused FC operator checker and successful model-entry attribution. Extend
assembly inventory for the allocation/entry. No broad registry redesign, generic
pipeline framework, C++ port, ABI change or default flip is needed.

## Validation batch and stop gates

These are future requirements. No command in this section was run here.

1. **Build and selection.** Parent runs the repository's serial Rust format,
   check, warning-denying Clippy, relevant reference/schedule tests, no-console
   gate and supported PTX/release build. Record source, tool, PTX and cubin hashes,
   driver, architecture, JIT settings and runtime resources. Exhaustively test
   T1..2048 plus invalid 0/2049, proving only T2048 changes under the new selector,
   all grids cover live rows, bad values fail, and FC/KV controls are independent.
   Confirm emitted asynchronous copies precede current-tile MMAs with no early
   wait that destroys the intended overlap. Record shared/local/register changes
   against a current source-bound C8 control; historical SASS is insufficient.
2. **Operator correctness before timing.** Direct-launch new entry versus C8 at
   T1/2/3/4/5/6/7/9/10/11/127/128/129/255/256/257/2047/2048, always N5120/K10240.
   Small direct launches test the kernel contract, not production dispatch.
   Use exact active-sized input allocations, 128-word output guards on each side,
   both existing NaN output poisons and two repeats per poison. Compare every
   live BF16 bit and unchanged inputs/guards, not a selected-row norm tolerance.
   Cover dense signed dyadic fixtures, zero-scale valid groups, -128 codes,
   cancellation and BF16 rounding boundaries. Also use actual resident FC weights
   with deterministic non-dyadic finite BF16 inputs and captured real stem inputs.
   Any bit mismatch rejects this candidate as specified; do not relabel it CHANGED
   or loosen tolerances to continue.
3. **Independent evidence limits.**
   `reference/native_mtp_q8_sliced_k_fc.rs:1-8,43-105,131-134` independently
   models eight scalar splits and mathematical FP64 diagnostics, but admits only
   T1/T5 and cannot certify tensor-core internal accumulation bits. Apply it to
   independent T1/T5 windows and selected parent rows without changing its budgets.
   `reference/native_mtp_q8_fc_r64t128.rs:1-2,59-100` accepts up to T2048 and
   signed scales, but its ascending scalar G32 arithmetic is diagnostic, not the
   C8 tensor-core oracle. The existing `k64_check.rs:35-45,79-166` uses only five
   shapes and exact dyadic values; passing it is insufficient for non-dyadic C8
   equivalence and its wide grid cannot launch this candidate unchanged. Adapt
   the checker to the C8 grid and new entry explicitly. Keep independent fixture
   expectations and full C8 bit comparisons as separate gates. Negative-scale
   stress, if used, belongs to the wide logical oracle/direct comparison, not the
   stricter sliced reference's admitted export contract.
4. **Safety.** Run the direct operator shape set under memcheck, synccheck and
   racecheck, requiring complete zero-error/zero-hazard/zero-warning summaries.
   Use timing-disabled safety mode and record the actual entry filter. Then run
   affected model paths separately, including tails, KV-only/full-hidden and
   eager/graph modes. Inactive-column behavior needs device evidence; unchanged
   source behavior is not a new uninitialized-read proof. No old vector sanitizer
   result or host interpreter result substitutes for this candidate's safety.
5. **Early performance rejection.** Seven alternating-order CUDA-event pairs
   against current C8 at T2048, identical real and fixture operands, warmup before
   measurement and synchronization by events, no timing sleeps. Report all pairs
   and a predeclared 95% paired-ratio confidence interval. Continue to model trials
   only if the upper bound for candidate/control is below 1.0. Inspect spills and
   shared-memory occupancy if it loses, then retain the negative and stop this
   batch. More shared memory may erase all overlap benefit. No promised 11 ms gain.
6. **Model attribution and quality.** Fix legacy wide-Q8 off, Q8 KV selector Window,
   prefill chunk 2048, capacity 40960, proposal head, target arithmetic, draft KV
   dtype, all other flags and pinned input IDs. Compare Window against the proposed
   selector in fresh processes. First instrument separately to prove candidate
   enqueues on full chunks and zero on controls/short prompts; do not hardcode six
   enqueues for configurations whose warmup/rebuild behavior differs. Compare full
   stem output, draft cache, hidden/logit state, cursor and complete proposal/
   acceptance/rejection/bonus decisions, not only emitted target IDs. Require exact
   equality to Window and ordinary-greedy emitted IDs in both target BF16/FP8 KV,
   MTP4, eager/graph, at 106/512/2048/8192/32768 prompt tokens and 256 outputs.
   Exercise chunk boundaries with 2047/2048/2049 prompts and retained-session
   continuation. Use the same canonical-target setting as the retained vector
   trial for the first matched diagnosis; separately qualify the intended default
   target stack, without attributing historical default divergence to this FC.
   Any changed acceptance or round count rejects this exact-only experiment.
7. **Request gate and independent quality.** After the early gates, at least seven
   alternating matched pairs per 106/512/2048/8192/32768 prompt cell and BF16/FP8 KV,
   with 256 outputs and fixed graph mode per partition. Retain raw call-return
   times, target prefill, draft prefill, draft+teacher/round work, acceptance and
   ordinary decode controls. Require a 95% paired-ratio upper bound below 1.0 for
   draft prefill and whole-request cost in both 8K KV cells. Require no short or
   other-cell regression beyond a predeclared 0.5% upper-bound allowance; an
   inconclusive interval is not a win. Reject an FP8 request loss regardless of
   operator or phase savings. This threshold is a proposed experiment gate, not
   a claim that seven pairs guarantee sufficient statistical power.

For any later qualification, preserve the existing independent quality gate in
`../../findings/quality-gates.md`: all four corpus streams, 49,148 scored targets
per window set, context/stride 512/256, 4096/2048 and 8192/4096, separately at each
KV dtype. Ceilings remain +0.5% overall NLL and +1.0% per domain versus control,
fewer than 0.1% of targets losing over 2 nats, and at most +0.1% overall NLL versus
same-KV pinned NInfer. Require repeat full-logit hashes and no generation
degeneration. An ordinary target-only scorer that never invokes draft-prefill FC
cannot independently qualify draft quality; retain actual draft-path dispatch,
proposal and acceptance evidence alongside those target quality rows. Missing
oracle intake or inactive dispatch means INCOMPLETE, not PASS.

Stop this implementation batch at its first failed gate or after the specified
paired result. Keep the new selector off even after a bounded pass. Full-stack
quality, independent NInfer raw-ID/timing admission and the complete matched parity
matrix remain distinct obligations in `technique-matrix.md`; this candidate cannot
close them. The next action is one C8 copy-overlap implementation and its gates,
not another round of wide-G32 arithmetic tuning.
