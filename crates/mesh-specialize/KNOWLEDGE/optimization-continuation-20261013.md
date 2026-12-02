# Optimization continuation, 2026-10-13

Historical checkpoint. Use the [current TODO](../TODO.md) and
[qualification queue](../PLAN.md#active-ninfer-qualification-queue-2026-11-26)
to choose work. The original 27 items and outcomes stay here for provenance.

## Scope and checkpoint

This turn only prepares documentation. It runs no builds, GPUs, or services and
makes no kernel changes or commits. The accompanying handoff carries the user's
earlier authorization for autonomous Carrack continuation and verified atomic local
commits. No pushes are authorized. Recheck host, process, and file ownership before
execution; ask only for a genuinely new permission or unresolved blocking decision.

Verified checkpoint HEAD: `20315d79ba8bc74f1f7d35049638247335ff9e03`.
Branch: `codex/issue-1393-feasibility`. Refresh both when resuming; this dated
inspection isn't a guarantee of future checkout state. w77's six commits are complete. Capacity source/runner
commits are `9a0831fcd` and `20315d79b`; approved archive/docs remain dirty pending commits.
Teacher slot-zero code is dirty and uncommitted. Preserve it as a separately hashed
overlay, not as part of the committed baseline. Preserve preexisting formatting in
`tools/xtask/src/specialize/stream_speculation.rs` byte-for-byte.

The task's corrections override stale audit statements and historical PLAN entries.
In particular, there is no two-worker ceiling, no global teacher prerequisite for
disjoint speed work, and no claim that long MTP cells are inherently unsupported.
Preflight actual support. Unsupported cells stay explicit FAIL/NOT RUN until resolved.

## Evidence boundary and speed budget

### P5: A16 NVFP4 down decode (2026-10-16)

Added an independently gated `MESH_SPECIALIZE_NVFP4_DOWN_DECODE=off|a16-add`
candidate; it remains off by default. Carrack qualification found a 47-register
kernel with no spill and clean memcheck, synccheck, and racecheck. MTP0 decode
improved 1.3-1.4% with paired-CI support, but teacher-forced quality was mixed
(NLL delta +0.006138; paired 95% CI [-0.015038, +0.027313], wiki-long offset0
+0.067) and greedy decode diverged at tokens 28-72 on longer prompts. MTP4 at
8192 was parity; the semantic gate failed only 512 prefill (+0.03%). Keep opt-in
pending quality decision; see [qualification receipts](evidence/nvfp4-a16-down-20261016/README.md).

| Starting-user measurement | Ours | NInfer | Interpretation |
| --- | --- | --- | --- |
| Target prefill 2K / 8K / 32K, ms | 142.3 / 651 / 3706 | 135.1 / 569 / 3038 | Refresh current-default attribution |
| Plain decode 512 / 32K, tok/s | ~74.05 / 61.4 | 76.8 / 69.7 | Remaining decode work |
| BF16 MTP4 512 / 2K / 8K, tok/s | ~195.4 / 204.3 / 144.5 | 195.3 / 221.7 / 169.1 | Long-context gap persists |
| Draft prefill 2K / 8K / 32K, ms | ~7.9 / 29 / 113 | Not a new matched measurement | KV-only already retained |

w77's latest revision samples are essentially flat. Ten 256-ID pairs prove bounded
revision identity, not speed, quality, or memory. FP8 reaches 8K there, not 32K.
Its single 8K MTP4 sample is 111.467 tok/s versus BF16 144.611; don't promote FP8.
Teacher 16-output smoke is 207.263 -> 207.704 tok/s, +0.21%, not a qualified gain.
Combined draft+teacher 10.0635 -> 9.478 ms is preliminary; work moves into next draft.
Long quality, paired performance, transfer tracing, and the final matrix are unrun.
Arena payload/checkpoints aren't transient peak memory. Equal IDs aren't quality proof.

## Original numbered status ledger

Each original item appears once below. OPEN means the requested optimization or
qualification remains; existing components don't close its remaining work.
Owners and gates reference the contracts later in this document. Explicit
`src/`, `kernels/`, `reference/`, and `KNOWLEDGE/` paths are crate-relative.
Host-owner shorthand `stream_forward/` and `resident_*/` is relative to
`src/kernels/cuda/`; the dtype selector is `src/kernels/kv_dtype.rs`.
Bare device-kernel filenames are under `kernels/nvptx/`.
Paths starting with `tools/` are workspace-relative.

1. Re-attribute target 8K/32K current-default budget. DONE for eager event attribution.
    Carrack fresh-process prefill profile at capacity 40960 records target-only phase costs;
    at 32K attention dominates (1557 ms, 42%). Graph-on wall requests remain separate.
    A4 per-call costs are already below NInfer d44ab584 T2048 standalone for SwiGLU
    and linear-add. See `evidence/prefill-attribution-20261014/README.md`.

2. Measure the 32K prompt-attention gap, then isolate V representation. CLOSED:
   operator-only BF16 vs staged FP16-V runs are bit-exact and effectively tied
   (FP16 -0.074% at 8K keys, -0.035% at 32K); session-wide FP16 V across ~18 readers
   is not pursued. This does not attribute the 38.5% 32K gap vs NInfer (`f9114f8cd`)
   to V storage; that gap remains open and likely schedule-related. See
   `evidence/promptv-operator-20261014/README.md` and
   `findings/prompt-v-operator-20261014.md`.

3. FP8 A8 underfilled final-wave split-K. CLOSED 2026-10-14: NInfer tail-only rule never
   splits O/down (tail 150 > 85); only the QKV/Z pair qualifies, ceiling ~1.1-1.6% before
   reduce, deferred; see `findings/fp8-tail-splitk-20261014.md`.

4. One-launch Q|K|V with explicit input lifetime. BLOCKED integration, kernel exists.
   `kernels/nvptx/fp8_a8_prefill_tma.rs` has triple; parent owns `stream_forward/program.rs`,
   `layers.rs`, `functions.rs`, and prefill-only lifetime repair independent of global reuse.
   Five of six failed alias runs and broken-run +1.6% aren't a gain. Poison outputs,
   prove Q codes/scales remain live and disjoint, then qualify existing triple opt-in.

5. NVFP4 A4 SwiGLU and linear+add tuning after current TMA/LDM versus pinned NInfer.
   CLOSED 2026-10-14: per-op parity vs NInfer; pair-column not pursued. See
   [A4 per-op evidence](evidence/a4-perop-20261014/). No >3% gap established;
   NInfer warm-steady per-op timing was not measured in this run.

6. RMSNorm remaining small gap. OPEN, combine draft ownership with row-view work.
   Target `stream_forward/norm_kernel.rs` defaults v2; `resident_norm/norm.rs` remains legacy.
   Existing v2 isn't a new source-faithful rsqrt experiment. Keep draft routing, copy removal,
   and arithmetic alternatives separately selectable and qualified. Parent integrates Functions.
   Exit: measured residual gap and isolated norm/acceptance evidence, not repeated target port.

7. Wide Q8 draft FC R64T128 plus K/V C128-pair. REJECTED as default; both flags
   remain opt-in with default `window`, no gain claimed. [Qualification receipts](evidence/q8-prefill-20261014/).
   Current window kernels are MMA T1/T5, not wide weight reuse; K/V launch separately.
   FC reference point: `resident_native_mtp_forward/execution/wide.rs`; KV: `wide_kv.rs`.
   Deliver private device/reference files with frozen parent-layout and output contracts.
   Keep final T1/T5 paths unchanged; qualify dequantization, tails, cache, acceptance, full request.

8. DEFERRED 2026-10-15: planner `mtp_target_chunk_plan.rs` is cfg(test)-only
    (`kernels.rs:23-25`), with no production caller. Measured KV-only draft prefill share is
    29.3 ms of 2687 ms at pg19-8k (1.09%) and 112.9 ms of 5674 ms at wiki-32k (1.99%)
    (`findings/draft-prefill-kv-only-20261013.md:19-21`). That ceiling assumes perfect overlap
    with target prefill, and no overlap mechanism exists; moving phase time is not a speedup.
    Reopen only with a second-stream overlap design or TTFT share >2% at 8K.

9. Item 9 row-view norm input: DEFERRED 2026-10-15. Source is staged only:
    `resident_norm/{queued_rows.rs, row_input.rs, row_selection.rs, queued_rows/completion*}`.
    `queued_rows` and `row_input` are not declared in `resident_norm.rs:1-8`. It has no
    production caller and no env flag; `MESH_SPECIALIZE_MTP_NORM_INPUT` is still only a
    proposal. Target: the `copy_hidden_rows` copy at `resident_speculation.rs:638-660`
    in draft prefill. Estimated saving is about 0.2-0.5 ms of the ~29 ms draft prefill
    at 8K, under 0.1% of a request, and has not been measured. Integration would be
    about 150-300 lines with an unsafe enqueue boundary. Reopen only if the draft
    prefill copy is measured above ~1% of request time.

10. Refresh plain-decode current budget. DONE 2026-10-14 on Carrack, RTX 5090.
     BF16 KV, MTP off, capacity40960, 256 outputs, three processes per arm/length;
     eager profile covers eight forwards with per-launch CUDA-event synchronization and
     graph-on wall requests. Graph tok/s at 512/2048/8192/32767: 73.214/72.934/70.306/61.278.
     Historical NInfer d44ab584 is 76.8/76.4/74.9/69.8 tok/s (not re-measured here).
     Eager top families: NVFP4 SwiGLU 3.676/3.675, GDN projection+conv 2.673/2.673,
     NVFP4 down 1.945/1.949, FP8 linear+residual 1.908/1.907, FP8 pair 1.080/1.085,
     BF16 split attention 0.654/3.306 ms/token (18.5% at 32K); 766 launches/token.
     Event attribution includes sync overhead; don't equate sums with graph wall savings.
     See `evidence/decode-budget-20261014/` for receipts; raw/ was absent.

11. Further tune ALREADY IMPLEMENTED static K17408 linear-add. OPEN tuning.
    `kernels/nvptx/fp8_a16_linear_add.rs` has static6144 and17408; both default in `fp8_a16.rs`.
    Quick SASS owner refreshes exact static entries; retained ours dump may name dynamic entry.
    Deep candidate preserves6144 and uses private K17408 entry/helper, parent-owned main-loop merge.
    Gate signed/cancellation/residual fixtures, real final-eight layers, sanitizers, paired requests.

12. Three isolated loads-first SASS experiments: GDN input conv, FP8 pair, NVFP4 SwiGLU. After the sanity check, SWIGLU and FP8 PAIR loads-first were promoted to default in the staged batch; GDN was rejected.
    Device references are `fp8_a16_gdn_conv.rs`, `fp8_a16_decode.rs`, `nvfp4_swiglu_a16.rs`.
    Old aggregate codegen v2 also changes SiLU and doesn't isolate pair; retain its -4.6% result.
    Separate private entries/helpers preserve current SiLU/FMA/reduction and history semantics.
     GDN decode ratios ON/OFF 0.9887@512 and 0.9894@8192: FAIL, rejected. PAIR 1.0009 [1.000832,1.001197]@512 (cell parity), 1.0009 [1.000699,1.001107]@8192 (PASS). SWIGLU 1.0022 [1.002041,1.002238]@512 and 1.0019 [1.001855,1.002125]@8192, both cells PASS; full-request 0.9978/0.9984. Seven AB/BA pairs, mtp0-bf16. PAIR/SWIGLU await MTP1/MTP4/FP8/32K confirmation; no default changed. Receipts: `evidence/loads-first-decode-20261014/`.

13. M=1 long32K split-decode attention. Qualification 2026-10-14: NOT promoted;
     `MESH_SPECIALIZE_DECODE_ATTENTION_KERNEL` remains opt-in with v1 default.
     Selection PASS (OFF=v1, ON=v2); BF16/MTP off/capacity40960. Output diverged in
     5/5 cases despite identical prompt IDs; first divergence at 512@28, 2048@21,
     8192@64, 32767@28, and eager 8192@64. Graph/eager synccheck had 0 errors;
     graph racecheck (`attention_split`) had 0 hazards. Eager racecheck NOT RUN:
     50 GiB MemAvailable preflight failed (UNQUALIFIED). Seven AB/BA timing pairs,
     42 valid samples: decode ON/OFF 1.0237/1.0287/1.1023 at 512/8192/32767;
     full-request 0.977/0.976/0.952; prefill parity. Gate parity/complete, exit 0;
     cells 512 PASS, 8192 parity, 32767 parity. Sample label corrected `mtp0` to
     `off` without changing raw data. Arithmetic changes require decode-path quality
     measurement before default consideration; timing is not a default gain claim.
     Most promising remaining decode lead. Receipts: `evidence/decode-attn-v2-20261014/`.

14. Teacher proposal device slot0. Qualified on Carrack 2026-10-14; not promoted,
    `MESH_SPECIALIZE_MTP_TEACHER_SEED` stays default-off. Eight identity cells passed
    (256 IDs each); graph/eager synccheck and filtered racecheck passed (0 errors/hazards).
    Seven AB/BA pairs had parity in all four timing cells; no material gain claimed.
    Default-path fail-stop completion repair accepted; five fatal child-process tests passed.
    All four sanitizer modes are done. See `findings/teacher-seed-selector-first-batch.md`
    and `evidence/teacher-seed-20261014/README.md` for scope and receipts.

15. Persistent draft-side graph including teacher/accept/autoregressive chain. OPEN new graph.
    Existing `stream_forward/{decode_graph,verify_graph}.rs` capture target decode/verify only.
    Graph owner first specifies fixed buffers, accepted count, teacher masks, cursors, rollback/drain.
    Depends on stable teacher seed and target-chunk addresses, not unrelated candidate validation.
    Qualify repeated sessions, graph/eager state and safety before full-request timing.

16. Small-row verify FP8 MLP gate/up versus fused SwiGLU. OPEN specific alternative.
    Existing paired gate/up and A8 prefill SwiGLU don't implement this verify experiment.
    Deep verify owner pins exact row range and baseline from `stream_forward/layers.rs`/`ops.rs`.
    Private device/reference proposal defines arithmetic and ABI before any new per-op selector.
    Gate verify logits/state, acceptance/rejection, quality and combined MTP throughput.

17. Long-context verify attention Q-cache. NOT PROMOTED 2026-10-15; `MESH_SPECIALIZE_VERIFY_ATTENTION_QCACHE` remains opt-in/default-off. Identity 4/4 PASS (MTP1/MTP4 × pg19-8K/wiki-32K, 256 tokens); selection reports `v2_qcache` and `selected=true` but no count. Eager synccheck 0 errors; graph synccheck rc=11 with 0-error summary and no valid bench report (FAIL; item 22). Graph/eager `regex=qcache` racecheck 0 hazards; no OOM. Timing gate parity, 14 valid samples/cell; decode ON/OFF ratios 1.00083 (MTP1 8K), 1.00066 (MTP1 32K), 1.00277 (MTP4 8K), 1.00163 (MTP4 32K), all `improvement_supported`. PTXAS: qcache 129 regs, position 186 regs, v2 136 regs, 0 spills, 73,728 B dynamic shared. Evidence: `evidence/verify-attn-qcache-20261015/`.

18. af444843b bind-once/batched-status w77 validation. BOUNDED identity DONE only.
    `stream_forward/kv_fp8.rs` caches validated extent and batches status readback; no new toggle.
    Ten256-ID revision pairs pass, FP8 through8K not32K; no speed/quality/memory proof.
    Parent owns rebinding/address lifetime, capacity, poisoned status/error attribution review.
    Compare immutable292fdcc76/af444843b artifacts; qualify host/status timing separately.

19. Compressed FP8 rows2..8 lane-parallel v2. OPEN kernel and integration.
    `attention_split_fp8.rs` remains serial-key v1 despite BF16 verify v2 default.
    2026-10-14 qualification of `MESH_SPECIALIZE_KV_FP8_ATTENTION_KERNEL=v2`: NOT promoted; remains opt-in/default v1. Selection PASS, but output identity diverges for pg19-512 (index118) and pg19-8k (index4) at mtp1/mtp4. Timing gate FAIL; graph synccheck rc11 unresolved. See `evidence/fp8-verify-v2-20261014/`.
    Deep owner uses private compressed device/reference files; parent owns `src/kernels/kv_dtype.rs` and direct table.
    Preserve current code*FP16scale -> BF16 staging, causal/tail/barrier contracts, common partial ABI.
    Independent codec+attention oracle, verify quality, rollback, position entries and safety required.

20. Long-window FP8 default qualification. COMPLETE: timing gate FAIL (126 valid samples, 7 AB/BA pairs x 9 cells); FP8 remains opt-in and bf16 default. Quality not measured; see `evidence/fp8kv-20261014/`.

21. Actual8K/32K MTP peak-memory attribution. MEASURED 2026-10-15 on Carrack: all 12
     off/mtp1/mtp4 × BF16/FP8 × 8192/32767 cells exited 0. `evidence/device-memory-peak-20261015/`
     has high-water table and receipts. FP8 target KV saves 1088 MiB; MTP adds 160 MiB
     draft KV, about 550–600 MiB pool parked, 488–728 MiB other, and 771 MiB weights.
     NVIDIA sampled maximum exceeds counter total by 949–981 MiB (unmeasured context
     overhead). Driver-internal graph/JIT/context reservations excluded. Initial console
     EXIT=1 was extraction label mismatch; corrected validation passed without reruns.
     Counter implementation remains unstaged in the worktree, not HEAD.

22. Post-w71/current-kernel sanitizers. OPEN current-stack and teacher completion.
     2026-10-15 qcache graph synccheck rc11 diagnosis: the baseline did not reproduce (all arms and no-sanitizer control rc0, 0 errors; graphs confirmed executed). Historical rc11 was a target SIGSEGV in instrumented verify-graph launch, not a sync error or OOM. Cause unresolved; teacher/FP8 v2 attribution unconfirmed. See `evidence/graph-synccheck-rc11-20261015/README.md` and retained receipts.
     Earlier filtered cuGraphLaunch memcheck tool crash is a different event; keep both records.
     Teacher wrapper rc5 was jq trailing-newline report failure, NOT native sanitizer failure.
     Corrected runners prepared only; graph/eager synccheck/racecheck cases remain pending.

23. Long quality4096/2048 plus8192/4096. Scorer cap lifted and verified; quality gates remain OPEN.
     `MAX_CONTEXT` is 40960 and scorer forwards are chunked to at most 2048 rows;
     Carrack verified 49,148 tokens and bit-identical chunk sizes 512/2048.
     `KNOWLEDGE/findings/quality-gates.md` owns thresholds; historical short feature passes don't transfer.
     Four pinned12288-token streams, repeated full-logit hashes, same-KV NInfer, no degeneration.
     Native MTP must equal its own plain greedy; quality gates still need per-candidate runs.

24. Rejection every position/EOS/output limit/repeated rejection/replay. OPEN full scenarios.
    Quick fixtures owner enumerates rows1/2/4/5/8/9/15/16 and chunks2047/2048/2049, long continuation.
    Existing target-batch20 cells and narrow historical EOS aren't current native-MTP coverage.
    Compare committed target/draft KV/recurrent state, cursors, accepted/rejected seeds and greedy replay.
    Include repeated rejection and graph replay across rows, positions, and sessions.
    Parent runs graph/eager MTP1/4 with pending/proposed/accepted/rejected EOS and output tails.

25. Matched runner capacity40960/token IDs/template/warmup/cache/TTFT/counters/report gate. PARTIAL.
    Explicit-capacity API and six GPU allocation/ID pairs DONE; default omission still derives capacity.
    `tools/xtask/src/specialize/model_bench.rs` and matched runner support explicit capacity.
    Template/warmup/cache parity, client TTFT, real allocation-transfer-sync counters remain OPEN.
    report_rc propagates execution failure only: stats report returns0 on semantic FAIL; enforce JSON.

26. FULL matrix seven profiles x five inputs x seven pairs. NOT RUN.
    BF16+FP8 each off/mtp1/mtp4, plus fastest; input106/512/2048/8192/32767.
    Exactly35 cells,245 pairs,490 engine samples, excluding warmups/pilots; paired95% CIs.
    Harness1..3 reps/invocation needs multiple invocations; unsupported/missing cells can't disappear.
    Freeze exact stack and actual40960 on both engines; alternating AB/BA independent full requests.
    Use 256 output tokens, concurrency1, and chunk2048 where supported; record any
    differing engine-specific chunk policy rather than silently changing timing boundaries.

27. PLAN/README/asm inventory/per-commit gains/finalPASSFAIL. OPEN close-out, parent only.
    Continue updating `PLAN.md`, `KNOWLEDGE/README.md`, and `KNOWLEDGE/asm-inventory.md`
    as results arrive. This audited checkpoint is not final close-out.
    Gain/regression table binds revision/overlay/binary/PTX/workload/pairs/CIs and quality/safety.
    Final PASS/FAIL/NOT RUN links raw reports and cleanup; retain negative and reverted experiments.
    Skippy, HTTP, scheduling integration, and MoE explicitly NOT DONE; prototype isn't production parity.

## Parallel ownership and merge waves

One parent integrator owns shared dispatch, Functions, Layers, program/ops, registries,
PTX main-loop/shared helpers, build manifests, PLAN/index/inventory, SSH, serial Cargo,
and serial Carrack GPU slots. Workers never run Cargo/SSH/GPU unless explicitly
assigned the serial slot. No further delegation. No push under this continuation.
Use as many disjoint quick/deep workers as useful, not an arbitrary two-worker limit.
Every assignment names exact private paths, frozen inputs/ABI, reference, and stop condition.

| Wave | Disjoint owners and deliverables | Dependency / parent merge |
| --- | --- | --- |
| Early deep | V representation/readers contract+private candidate; Q8 FC; Q8 KV pair; norm row-view API; one A4 tuning lane | Start now as planning/private development once authorized; V is a high absolute-gap priority |
| Early quick | Current budget plans; exact-static SASS inventory; semantic JSON gate fixtures; rejection fixtures; pinned source comparisons | No kernel ownership; runnable validation still requires assigned slots |
| Early tail/lifetime | Private tail-wave candidate and triple lifetime plan | After layout contract; parent alone changes ops/planner/common TMA |
| Decode candidates | Static K17408 tuning plus separate GDN conv, FP8 pair and SwiGLU loads-first entries | Freeze shared helpers; independent private entries may develop alongside prefill and draft work |
| API merge | Parent integrates norm view, then target-chunk KV-only | Freeze norm API and wide-KV interface first; prove consumption before overwrite |
| Attention/verify | BF16 M1, FP8 verify-v2, long BF16 verify, small-row MLP in separate device/reference files | Separate plans; parent serializes ABI/workspace/dispatch integration |
| Teacher reserved | Parent isolates dirty seed path, completes remaining safety/trace | No competing edits in dirty teacher files; not a blocker for other speed lanes |
| Graph dependent | Draft/teacher/accept graph contract and implementation | Stable teacher14 and target-loop8 addresses; existing target graphs aren't completion |
| Qualification | Parent merges one candidate, assigns serial gates, then selected combined stack | Candidate-specific safety/quality before timing; final aggregate gates before promotion |

Two A4 lanes are allowed only with private files and shared PTX/fragment/host code frozen.
Norm owner can handle draft kernel routing too, but must keep arithmetic and view A/B separate.
V owner audits `attention_split.rs`, `causal_attention.rs`, `attention_staged_fp64.rs`,
`attention_warp_fp64.rs`, `attention_unrolled_fp64.rs`, `graph_position.rs`, `kv_fp8.rs`,
and `src/kernels/cuda/resident_attention_core.rs`, including resident/draft and baseline readers.
An unchanged u16 pointer can't identify BF16 versus FP16; reject incompatible profiles at construction.

## Existing controls versus proposed controls

All environment controls below have the literal `MESH_SPECIALIZE_` prefix.
Existing alternatives should be reused; don't invent switches for completed mechanisms.
Existing OnceLock selectors require a fresh process per arm, including qualification.
Every PROPOSED control below is NOT IMPLEMENTED, opt-in, and default-preserving.
New unknown enum values must fail at the request/process boundary, never silently fall back.

| Existing control | Current value / use |
| --- | --- |
| `MESH_SPECIALIZE_KV_DTYPE` / `MESH_SPECIALIZE_KV_FP8_DIRECT` | bf16 default / on default; direct under supported split profile |
| `MESH_SPECIALIZE_FP8_PREFILL_SPLITK` | off default; old broad2..8 negative control |
| `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE` / `MESH_SPECIALIZE_FP8_PREFILL_PAIR` | off / on; triple qualified 2026-10-14 and rejected as default; remains opt-in (see `evidence/optimization-qkv-20261014/README.md`) |
| `MESH_SPECIALIZE_FP8_QUANTIZE_SCHEDULE` | baseline; global reuse-input rejected with default verify/A16 |
| `MESH_SPECIALIZE_NORM_KERNEL` / `MESH_SPECIALIZE_FP8_ADD_DECODE` | v2 target / static6144+17408 |
| `MESH_SPECIALIZE_MTP_DEVICE_TOKENS` / `MESH_SPECIALIZE_MTP_TEACHER_ROWS` | on recursive chain / batched teacher; neither isolates new seed |
| `MESH_SPECIALIZE_MTP_DRAFT_PREFILL` / `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV` | batched / on; not target-loop scheduling |
| `MESH_SPECIALIZE_MTP_Q8_KV_PREFILL` | `mma` by default (86 through 2,048 rows); `window` and `c128-pair` are explicit alternatives |
| `MESH_SPECIALIZE_VERIFY_ATTENTION_KERNEL` / `MESH_SPECIALIZE_VERIFY_ATTENTION_MAX_SPLITS` | BF16v2 /85; not FP8v2 or M1 tuning |
| `MESH_SPECIALIZE_DECODE_GRAPH` / `MESH_SPECIALIZE_VERIFY_GRAPH` | auto; target-only, use off for eager attribution |
| `MESH_SPECIALIZE_STREAM_PROFILE` / `MESH_SPECIALIZE_SPECULATION` | off/prefill/decode/verify / off/mtp1/mtp4; mtp0 invalid |
| `MESH_SPECIALIZE_SCORE_MODE` / `MESH_SPECIALIZE_SCORE_LOGITS_HASH` | prefill/decode/verify / off default; select on for determinism |
| `MESH_SPECIALIZE_NVFP4_TMA_LDM` / TMA schedule controls | on; reuse on/off/split and existing tma/cp-async alternatives |

| PROPOSED / not implemented control | Values, preserving default | Isolated experiment |
| --- | --- | --- |
| `MESH_SPECIALIZE_PROMPT_V_STORAGE` | bf16\|fp16, bf16 | Append conversion with compatible readers |
| `MESH_SPECIALIZE_PROMPT_PV` | fp16\|bf16, fp16 | Separate PV arithmetic |
| `MESH_SPECIALIZE_FP8_PREFILL_TAIL_SPLITK` | off\|tail-wave, off | Not old all-CTA split-K |
| `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL` | window\|r64t128, window | Wide FC |
| `MESH_SPECIALIZE_MTP_NORM_INPUT` | copy\|row-view, copy | Borrowed checked input |
| `MESH_SPECIALIZE_MTP_NORM_KERNEL` | legacy\|v2, legacy | Draft norm routing |
| `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_SCHEDULE` | deferred; see item 8 | Target-loop interleave |
| `MESH_SPECIALIZE_MTP_TEACHER_SEED` | off\|on, off | Keep recursive DEVICE_TOKENS=on fixed |
| `MESH_SPECIALIZE_MTP_DRAFT_GRAPH` | off\|on, off | Whole draft/teacher/accept chain |
| `MESH_SPECIALIZE_DECODE_ATTENTION_KERNEL` | v1\|v2, v1 | BF16 M1 only initially |
| `MESH_SPECIALIZE_KV_FP8_ATTENTION_KERNEL` | v1\|v2, v1 | Compressed rows2..8 initially |
| `MESH_SPECIALIZE_FP8_ADD_K17408_CODEGEN` | baseline\|loads-first, baseline | Preserve6144 |
| `MESH_SPECIALIZE_GDN_CONV_CODEGEN` | baseline\|loads-first, baseline | GDN input conv only |
| `MESH_SPECIALIZE_FP8_PAIR_CODEGEN` | baseline\|loads-first, baseline | Pair only |
| `MESH_SPECIALIZE_NVFP4_SWIGLU_CODEGEN` | baseline\|loads-first, baseline | Current SiLU unchanged |

Add new per-op verify/A4 controls only after the exact alternative contract exists.
BF16 PV, matrix reassociation, and Q8 dequant arithmetic require quality/acceptance,
not a bit-identity assertion. Copy/view and unchanged-arithmetic codegen retain exact-control checks.

## Qualification and promotion gates

- G0 provenance: immutable revision+owned overlay, binary/PTX/model/token/environment hashes,
  device/toolchain/clocks/process records, exact actual40960 capacity, full generated IDs.
- G1 operator: independent oracle and actual dispatch counters; signed/scale/rounding/alias tests.
  Cover rows1..8,9/11/12/25,31/32/33,63/64/65,127/128/129,255/256/257,
  511/512/513,1023/1024/1025,2047/2048/2049, nonzero past and exact-capacity rejection.
- G2 safety: unfiltered graph/eager memcheck/synccheck/racecheck, error drain and owner-drop order.
  Missing summaries, timeouts, tool crashes, or wrapper failures stay explicit, never PASS.
- G3 target arithmetic: same-KV NInfer NLL<=+0.1%; existing gate overall<=+0.5%, each domain<=+1%,
  >2-nat losses<0.1%; windows4096/stride2048 and8192/stride4096, full-logit determinism,
  no degeneration. Draft changes additionally require acceptance and full-request correctness.
- G4 MTP: native chain equals its own plain greedy; complete rejection/EOS/replay fixtures,
  cursor/state equivalence and continuation. Changed row arithmetic needs quality, not old IDs alone.
- G5 performance: ONEFLAG alternating seven independent pairs per claim, full-request and steady
   decode plus combined draft+teacher timings. Capture/setup/prefill are explicit; synthetic/event
   attribution never becomes a wall-speed claim. Trace overhead stays out of speed runs.
   A positive speedup claim needs a paired CI supporting improvement; the existing
   report's tolerance-aware PASS alone is not proof of a gain.
- G6 memory/matrix: actual transient peak separately; all35 cells accounted for and paired95% CIs.
  Current stats uses10000 seeded bootstrap samples plus log-ratio Student-t and union intervals;
  PASS median goodness>=1 and lower>=0.97, FAIL upper<1, otherwise parity, not a speed win.
- G7 promotion: selected combined stack repeats applicable safety/quality/state/performance gates.
  Parent records negatives, semantic JSON verdicts, service cleanup receipts, and default decision.

Gates apply to the candidate being measured. They don't stop unrelated private development.
The report process exit code alone isn't admission: require every expected cell, valid pair count,
finite metrics, correct capacity and hashes, and semantic verdict. Prepared fixtures aren't run evidence.

## Pinned source catalog and retained evidence

Verified upstream pin: `d44ab58408aa389728cd8b1ee50179527e1f3e0d`.
The audit used read-only upstream inspection, including the exact files below.
Links are immutable source comparisons for independent Rust re-expression only.
Don't copy upstream C++ into the repo or introduce dependencies.

| Immutable NInfer source | Verified scope / limit |
| --- | --- |
| [KV append kernel](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/kv_cache/append/kernel.cuh), [launch](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/kv_cache/append/launch.cu) | Full/paged BF16K and FP16V conversion |
| [FP8 grouped input](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/attn_input_proj/fp8/fp8_attn_input_a8.cu), [FP8 input plan](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/attn_input_proj/fp8/fp8_attn_input_plan.cpp), [small BF16](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/attn_input_proj/bf16/bf16_attn_input_small_t.cu) | Grouped Q/gate/K/V; A8 selected from 17 tokens unless A16-only policy. Not proof of tail-wave-only or QKV-only policy |
| [A4 SwiGLU](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4.cu), [A4 linear-add](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/linear_add/nvfp4/nvfp4_linear_add_a4.cu) | Tuning comparison, not missing local first ports |
| [Q8 pair plan](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/linear_pair/q8/q8_pair_plan.cpp) | DualMmaR32C128 selected; not exact draft FC R64T128 |
| [Generic Q8 FC shape](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/linear/q8/shapes/n5120_k17408.cu) | R64T128 exists; doesn't prove exact draft FC shape |
| [FP8 attention plan](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/softmax_attention/dense/causal_cache/fp8/plan.cpp), [operands](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/softmax_attention/dense/causal_cache/fp8/operands.h), [tile IO](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/softmax_attention/dense/causal_cache/fp8/tile_io.cuh), [launch](https://github.com/Neroued/ninfer/blob/d44ab58408aa389728cd8b1ee50179527e1f3e0d/src/ops/softmax_attention/dense/causal_cache/fp8/tiled_launch.cu) | Codes+halfscale to half operands; upstream append rotates keys, unlike current codec |

Whole teacher graph remains UNVERIFIED. Historical
`findings/ninfer-performance-comparison.md` uses9e163; deep-dive/op-dispatch e31/ee31
aren't current d44 evidence and don't prove executable/source correspondence.

Durable local receipts: `evidence/w77-identity-20261013/{run.tar.gz,checker-B1.tar.gz,QA.md}`;
`evidence/matched-capacity-20261013/{run.tar.gz,QA.md,README.md}`;
`evidence/matched-runner-20261011/{run-matched.sh,stats.py,README.md}`;
`evidence/fp8-add-static-k-20261013/sass-add-20261013/` and `findings/quality-gates.md`.
Teacher prep is external at
`/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/teacher-slot-20261013.ZGGVWT/`.
Its `teacher-qualification-prep.md`/`teacher-qualification.sh` are prepared, not completed receipts.
Audit inputs are external at
`/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/optimization-handoff-20261013.uFVzyG/`:
`prefill-audit.md`, `decode-fp8-audit.md`, `mtp-audit.md`, `validation-audit.md`.
They were read; task corrections replace stale numbering, sanitizer counts, global sequencing,
split-K proposal, matrix arithmetic, and teacher A/B claims. Preserve original failed evidence.
