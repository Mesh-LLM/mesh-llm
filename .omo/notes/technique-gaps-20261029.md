# Technique matrix gap audit, 2026-10-29

Scope: `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/` (KD below). Pinned NInfer
`/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, HEAD confirmed `2c94555b8a74c3feff25df8a50b767c22961e559`
over ssh. No GPU used, no tracked file edited.

## Headline

- `bash test-techniques.sh` is CPU-only (bash, jq, shasum, synthetic fixtures). Ran locally on the Mac:
  **PASS, 53 deterministic checker tests; no runtime parity established.**
- `KD/technique-evidence.json` doesn't exist. `verify-techniques.sh KD` would fail at the top level
  ("missing or malformed technique-evidence.json") and mark all 15 rows incomplete.
- No row can pass today. Every row needs `status` matched or superior, plus a runtime report with one
  `ours` and one `ninfer` run, raw reports, an independent oracle, and every named check with
  `cost_ratio <= 1`. Nothing in KD has the `ninfer-technique-runtime-v1` schema, and no NInfer-side
  per-mechanism raw run exists.
- All rows also depend on a final `ninfer-parity-v2` PASS report with 175 gating metrics
  (7 profiles x {106,512,2048,8192,32767} x 5 metrics). The matrix itself says admission is INCOMPLETE,
  with 49 missing reasons and zero admitted metrics.
- Status vocabulary below: matched, replaced-superior, inferior, unmeasured. "Measured" means a
  head-to-head against NInfer on the same scope. A passing quality slice counts as ours-only.

NInfer paths are relative to the pinned checkout. Our refs are the source owners named in the matrix
and ledger. Where the matrix names no file, the cell says so.

## Area table

| Area | Status | NInfer ref | Our ref | Backing evidence (KD) |
| --- | --- | --- | --- | --- |
| Draft FC | inferior (FP8 vector FC: +0.60% request, rounds 93 to 94); default C8 unmeasured vs NInfer | `src/models/qwen3_5/execution/mtp.cpp`, `mtp.h`; `bench/ops/mtp_pack_bench.cu` | `mtp_q8_prefill_schedule.rs`; C8 `native_mtp_q8_sliced_k_fc_c8*` | `fc-vector-model-application.json`, `fc-vector-first-bf16-8k-application.json`, `fc-vector-strict-focused-safety.json`, `fc-c8-pipeline-offline-resources.json`, `fc-assembly-observations.md` |
| Prompt attention | unmeasured | `bench/ops/context_softmax_attention_bench.cu`; kernel sources under `src/ops/` not pinned in this audit | `kv_fp8_prompt_mma_v3.rs` plus launch-bound owner and Rust device v3 | `quality-fp8-context4096-{decode,verify}-summary.json` (quality only, cost not isolated) |
| Quantization | unmeasured (exact default kept; reciprocal candidate changed acceptance, no gain) | `src/ops/common/quant/fp8.cuh`, `nvfp4.cuh` | row quantizers and FP8 codec (matrix names no file) | none bound in `ninfer-technique-runtime-v1` form |
| Prefill normalization (norms) | unmeasured; rsqrt candidate no gain | `src/ops/normalization/rmsnorm/{dispatch.cpp,launch.cu,kernel/cta.cuh,kernel/warp.cuh}` | `norm_prefill.rs` (virtual-512 reduction) | `norm-rsqrt-checkpoint.md` (84 operator cases, 3 pairs no gain) |
| GDN normalization/gating | unmeasured; default selection not proven | `src/ops/linear_attention/gated_delta_net/control/{plan.cpp,execute.cpp,kernels/norm.cuh}` | `gdn_fusion_schedule.rs` (verify fused-gating parser and process resolver) | `quality-fp8-context4096-{decode,verify}-summary.json`, `continuation-divergence.md` |
| GDN convolution precision | inferior in structure (we round earlier, projection not fused); FP32-window candidate no gain, off | `.../input_conv/fp8/convolution.cu`, `projection_a16.cu`, `kernels/conv.cuh` | opt-in FP32-window epilogue (matrix names no file) | matrix text only; ten operator cases and MTP1 application not bound to a KD JSON |
| GDN recurrence/recovery | replaced-superior on identity contract (canonical, off by default); cost inferior (canonical 21.97/21.61 vs NInfer 16.54/16.30 ms/round) | `src/models/qwen3_5/session/checkpoints.cpp`, `capture.cpp` | Verify/Fold/Teacher cursor receipts (canonical target) | `canonical-full-boundary-matrix-summary.json`, `canonical-{bf16,fp8}-{eager,graph}-failure-observation.json`, `canonical-midround-eos-negative.json`, `default-vs-canonical-request-ab.json` |
| Cache writes (KV append) | unmeasured | `src/ops/kv_cache/append/prefix.cuh`, `include/ninfer/ops/kv_cache_append.h`, `bench/ops/kv_cache_append_bench.cu` | no separate matrix row; covered implicitly under Context/cache ownership | none |
| Verify projections | inferior: default 17.96 BF16 / 16.97 FP8 ms/round vs NInfer 16.54 / 16.30 | `src/ops/linear/add/nvfp4/shapes/n5120_k17408.cu::select_a16`; `src/ops/linear/swiglu/nvfp4/shapes/n34816_k5120/a16.cu` | `verify_schedule.rs`; `nvfp4_a16_small_t_w4s2`, `nvfp4_swiglu_small_t_w8s2`; canonical `nvfp4_{down,swiglu}_shared_t*` | `pinned-verify-shape-ledger-20261026.md`, `default-vs-canonical-request-ab.json`, `post-reboot-kernel-observations.json`, `shared-kernel-offline-resource-summary.json` |
| Graph/device control | unmeasured vs NInfer; ours bounded pass | `src/core/decode_graph.cpp`, `src/models/qwen3_5/program/graph_bodies.cpp` | decode/verify graph binding, device proposal chains, request-scoped draft graphs | `interleaving-checkpoint.json`, `canonical-{bf16,fp8}-graph-boundary-summary.json`, `paged-explicit-graph-identity-observation.json`, `explicit-graph-replay-receipt.md` |
| Session initialization/reuse | unmeasured vs NInfer; canonical boundary matrix passes | `src/models/qwen3_5/session/{binding,capture,checkpoints}.cpp` | boundary-batch loader, session state | `canonical-full-boundary-matrix-summary.json`, `boundary-batch-loader-{host,native}-gates.json`, `interleaving-checkpoint.json`, `canonical-bf16-failure-cleanup.md` |
| Scheduler/executor | unmeasured; serial prototype, no concurrent batching | `src/runtime/executor/{contract.h,execution_pool.h}`; `docs/maintainer/resource-scheduling-and-context-cache.md` | live two-owner adapter, CUDA submit/poll/commit/cancel/drain | `live-scheduler-prefix-four-partition-proof.json` |
| Context/cache ownership | unmeasured; dense stays default | `src/core/paged_kv_cache.cpp`, `cyclic_kv_cache.cpp`; `src/runtime/engine/context_cache/{resource_manager.h,capture_policy.cpp,context_cost.cpp}` | CUDA VMM paged target state | `paged-fork-prefix-model-proof.json`, `paged-explicit-graph-identity-observation.json` |
| Prefix reuse | unmeasured | `src/models/common/qwen/prefix_identity.cpp`, `src/runtime/engine/context_cache/prefix_index.h` | packed target-state/hidden restore | `paged-fork-prefix-model-proof.json`, `live-scheduler-prefix-four-partition-proof.json`, `live-prefix-scheduler-bf16-eager-observation.json` |
| Sampling | unmeasured vs NInfer RNG/acceptance | `src/ops/sampling/{sample/entry.cpp,candidate_path/entry.cpp,acceptance/greedy_drafts/*}` | optimized ordinary oracle, mapped-q stochastic MTP | `optimized-sampling-real-logit-oracle.json`, `sampling-real-logit-summary.json`, `sampled-mtp-live-request-summary.json`, `sampling-oracle-ownership-gates.json` |
| Benchmark semantics (supports all rows) | unmeasured; admission INCOMPLETE | NInfer bench harness `bench/models/qwen3_5/mtp_round_bench.cpp` | `parity_contract/validate.rs`, statistics reducer | `statistics-certification.md`, `ptx-export-verification.md`, `actual-raw-resource-identity.json` |

## Missing evidence for verify-techniques.sh to pass

Global, blocks every row:

1. G1. `technique-evidence.json` at ROOT, schema `ninfer-technique-evidence-v1`, pin, model sha
   `74d2c571...7d82`, exactly 15 rows.
2. G2. A final Rust `ninfer-parity-v2` report, claim `final-engine-parity`, verdict PASS,
   `statistics_verified`, 175 unique gating metrics, each `cost_point` in (0,1]. Seven pairs per cell
   across the 35 cells. Peak memory, target prefill, decode tok/s and full request must be measured on
   both sides.
3. G3. A manifest naming `builds.ninfer.source_revision=2c94555b...` and the model sha on both sides,
   plus hashed `samples` and `quality` files from the same gate run.
4. G4. Raw NInfer input-ID and call-return proof. The matrix lists it as unresolved, and the external
   adapter is unapproved. Without it, no `ninfer` run object can carry a real `raw_report`.
5. G5. For every row: a runtime report with distinct ours/ninfer process IDs, positive observed
   `dispatch_count` and `observed_cases`, hashed raw reports, and a hashed oracle source that isn't an
   implementation file.

Per row. Each item is a check name the script requires, with what has to be measured.

- **Draft FC.** `operator`: FC output error vs NInfer `mtp.cpp` FC on the same packed inputs, with a
  predeclared bound. `resources`: regs, smem and local per kernel, both sides. `throughput`:
  draft-prefill ms per round and request ms with cost ratio <= 1. Current FP8 is 1.006, so this fails.
- **Prompt attention.** `numerics`: attention output max error vs NInfer context softmax attention.
  `long-quality`: FP8 and BF16 windows 512/8192 (only FP8 4096 exists). `safety`: full
  compute-sanitizer set on the v3 kernel. `throughput`: isolated kernel event time, ours/NInfer <= 1.
- **Quantization.** `operator`: quantized bytes and scales vs NInfer `fp8.cuh`/`nvfp4.cuh`, bitwise or
  bounded. `long-quality`: NLL at 512/4096/8192 for both KV formats. `throughput`: quantizer kernel time
  ratio.
- **Prefill normalization.** `operator`: rmsnorm output error vs NInfer `rmsnorm/launch.cu` on prefill
  shapes. `resources`: regs/smem both sides. `throughput`: kernel time ratio <= 1. The current three
  pairs show no gain, and no NInfer side was measured.
- **GDN normalization/gating.** `default-selection`: a receipt that unset, on and off resolve to the
  intended path in the shipped process. `long-quality`: windows beyond FP8 4096. `continuation`: the
  2047-row and historical default 8K divergence cases pass. `safety`: sanitizers on the fused-gating
  kernel.
- **GDN convolution precision.** `operator`: conv output vs NInfer `input_conv/fp8/convolution.cu` with
  fused projection. `t2-t3-application`: T2 and T3 model application (only MTP1 exists).
  `long-quality`: NLL with the candidate on. `safety`: sanitizers. `throughput`: ratio <= 1. Both paired
  trials showed no gain, so this needs a fused projection+conv implementation first.
- **GDN recurrence/recovery.** `ordinary-speculative-identity`: exists for canonical (224 cases), but
  needs an NInfer side. NInfer doesn't keep that identity, so the oracle must be defined as
  state-recovery equivalence, not bit identity. `verify-fold-teacher`: two BF16 midround-EOS scenarios
  are still unmet. `failure-cleanup`: 20 cases exist, but NInfer-side observations are missing.
- **Verify projections.** `pinned-shapes`: per-T selection table vs NInfer for T1..T8, bound to source
  hashes. `resources`: regs/smem for down and SwiGLU at each T, both sides. `numerics`: output error vs
  NInfer per T. `throughput`: verify ms/round ratio <= 1. The current 1.086 BF16 and 1.041 FP8 fail.
  The queued `nvfp4_down_simt1_t2..t5` candidate and the FP8 down-family diagnostic are the next
  measurements.
- **Graph/device control.** `graph-eager`: identical IDs graph vs eager in both engines. `rejection`:
  draft rejection paths under graphs. `eos`: EOS under graphs, including midround. `interleaving`:
  exists for ours, NInfer side missing. `safety`: full-stack sanitizer on the graph path. Batched
  executor equivalence is also absent.
- **Session initialization/reuse.** `fresh-poison` and `retained-fused`: present for canonical only,
  default stack missing. `capacity`: physical rejection receipts exist on the default stack.
  `failure-cleanup`, `interleaving`, `safety`: NInfer side plus current affected-stack sanitizer.
- **Scheduler/executor.** `lifecycle` and `drain`: ours exists. `cancellation`: queued-cancel exists,
  needs in-flight cancel under load. `fairness`: multi-owner pressure with a predeclared latency-skew
  bound. `admission`: capacity-driven admission vs NInfer `execution_pool`. Concurrent batching is
  absent entirely.
- **Context/cache ownership.** `memory`: actual process peak memory both sides (mapped bytes don't
  count). `lifetime`: exists. `replay-ownership`: graph replay-counter proof (queued). `throughput`:
  paged vs NInfer paged request time. KV append cost has no row. Either measure it here or add a row
  (proposed below).
- **Prefix reuse.** `identity-bound-restore`, `suffix-continuation`, `eviction`: ours exists, NInfer
  `prefix_identity` side missing. `in-flight-retirement`: not measured. Paired latency and draft rebuild
  under request-level prefix reuse are also missing.
- **Sampling.** `seeded-filtering-penalties`: penalties untested. `determinism`: seeded replay exists
  for ours. `target-distribution`: 64-row oracle exists, NInfer side missing. `speculative-acceptance`:
  RNG/acceptance equivalence vs NInfer `acceptance/*` is open.
- **Benchmark semantics.** `raw-input-ids` and `call-return` (G4), `capacity` (peak memory),
  `matched-head` (the 35-cell, seven-pair matrix), `kernel-attribution` (named-kernel timing on both
  sides).

## Draft matrix rows (paste-ready)

Replace the Verify projections and Draft FC rows. Append the two new rows. The KV append row adds a
mechanism the script doesn't know about. If the 15-row inventory has to stay literal, keep it as prose
instead, or add it to both `verify-techniques.sh` and `test-techniques.sh` together.

```markdown
| Draft FC | Status: inferior (FP8) / unmeasured vs NInfer. NInfer `src/models/qwen3_5/execution/mtp.cpp`. Ours `mtp_q8_prefill_schedule.rs`, C8 `native_mtp_q8_sliced_k_fc_c8*`. Vector FC: 8/8 pairs retained 256 IDs, sanitizers pass (`fc-vector-strict-focused-safety.json`), but FP8 long pairs regress request time 0.60% (rounds 93 to 94); selector stays off. | operator: FC error vs NInfer on identical packed input. resources: both-side regs/smem/local. throughput: draft-prefill and request ratio <= 1 over seven pairs with matched acceptance. No NInfer-side run exists. |
| Verify projections | Status: inferior. NInfer `ops/linear/add/nvfp4/shapes/n5120_k17408.cu::select_a16`, `swiglu/nvfp4/shapes/n34816_k5120/a16.cu`. Ours `verify_schedule.rs`, `nvfp4_a16_small_t_w4s2`, `nvfp4_swiglu_small_t_w8s2`. Default 17.96 BF16 / 16.97 FP8 ms per verify round vs NInfer 16.54 / 16.30 (`default-vs-canonical-request-ab.json`); canonical 21.97 / 21.61. Quality BF16 512/4096/8192 and FP8 512/4096 pass. | pinned-shapes: per-T T1..T8 selection receipt bound to source hashes. resources and numerics per T vs NInfer. throughput ratio <= 1 (currently 1.086 / 1.041). Queued: `nvfp4_down_simt1_t2..t5`, FP8 down-family device diagnostic. |
| KV cache append (cache writes) | Status: unmeasured. NInfer `src/ops/kv_cache/append/prefix.cuh`, `include/ninfer/ops/kv_cache_append.h`. Ours: covered only implicitly by end-to-end quality. | operator: bitwise or bounded KV bytes vs NInfer for BF16 and FP8. throughput: append kernel time ratio. safety: sanitizer on the append path. |
| Cross-row prerequisite | Status: INCOMPLETE. No `technique-evidence.json`; no `ninfer-technique-runtime-v1` report for any row; final `ninfer-parity-v2` admission has 0 of 175 gating metrics. `test-techniques.sh` passes 53 synthetic checker tests (2026-10-29), which certifies the checker only. | Raw NInfer input-ID/call-return capture (approved adapter), actual peak memory both sides, the 35-cell seven-pair matrix, then per-row runtime reports with independent oracles. |
```

## Gaps in coverage I noticed

- Quantization, norms, GDN and cache writes are split across five matrix rows, but none binds a
  `ninfer-technique-runtime-v1` file. The only existing NInfer-side numbers are whole-request
  ms/round, which belong to verify projections and benchmark semantics.
- Our refs for quantization, GDN conv and the scheduler are described in the matrix text, but no
  source file is named. Producers need concrete symbols and paths for the `implementation` bindings.
- The ordinary-speculative-identity check assumes NInfer can be observed on that property. NInfer's
  own T1 and verify arithmetic differ, so the oracle has to be redefined, or the row can only ever be
  marked superior on contract rather than matched.
