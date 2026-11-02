# Technique gaps blocking `verify-techniques.sh`, refreshed at 2b1543595a (2026-10-31)

Replaces the 2026-10-29 audit, which is kept as `technique-gaps-20261029.md`. The refreshed
matrix is `.omo/notes/technique-refresh.patch`, made in scratch worktree `/tmp/ztech`. It is not
committed, and `git apply --check` passes on the main tree. Evidence for this note is in
`.omo/notes/technique-refresh-qa/`.

## What the checker binds (verify-techniques.sh, all 159 lines read)

- Input: `ROOT/technique-evidence.json`. It needs schema `ninfer-technique-evidence-v1`, `reference_head` 2c94555b…, model 74d2c571…, and exactly 15 rows whose mechanism names equal the literal inventory (lines 12-28). The adjacent `reference-contract.json` must agree (schema `ninfer-parity-reference-contract-v2`).
- `parity.report` (path+sha256): `ninfer-parity-v2`, claim `final-engine-parity`, verdict PASS, `statistics_verified`, empty `incomplete` and `failures`. It needs exactly 175 unique gating metrics (7 profiles x {106,512,2048,8192,32767} x {request_wall_ns, peak_memory_bytes, target_prefill_ms, decode_tok_s, full_request_ms}), each PASS with 0 < cost_point <= 1. The Rust gate passes a metric only if the median ratio <= 1 and 1/upper-CI >= 0.97 (`statistics.rs:156`).
- `parity.manifest`: same schema and claim, `pairs==7`, `builds.ninfer.source_revision==pin`, and the model sha on both builds. `parity.samples` and `parity.quality` must be present with matching hashes.
- Per row: `status` matched or superior. `implementation[]` holds file refs plus a symbol, and the hashes are re-checked. `runtime` points to a `ninfer-technique-runtime-v1` report with the same mechanism, pin, model, `parity_report_sha256` and the whole `parity_inputs` object. The report needs `completed`, `exit_code 0`, and `result==status`. It needs exactly two runs (ours and ninfer) with distinct process IDs, distinct raw-report hashes, positive `dispatch_count` and `observed_cases`, and every raw report bound. It needs a hashed oracle whose hash differs from every implementation hash. Its check names must equal the row inventory, and each check needs `passed`, positive observation counts on both sides, `max_error <= error_bound`, and `0 < cost_ratio <= 1`. A superior row also needs at least one check with ratio < 1.
- The producer exists: `xtask specialize technique-runtime-report` (3fdac5aefd). It is fed with an oracle JSON that maps pointers into the raw ours and NInfer JSON.

Run today (CPU) against a copy of the knowledge directory: exit 1, 6 global errors, 15/15 rows incomplete, each with "row not matched/superior", "missing source-backed implementation" and "missing or altered independent live comparison report". `test-techniques.sh` passes 53/53.

## Midround EOS (the "two BF16 midround-EOS scenarios remain unmet" item)

This item is already satisfied. The matrix wording was stale.

- **Required scenario.** `eos/bf16/{off,auto}/midround`, which runs `qwen-prefill-boundary-check` with BF16 KV, depth 4, fresh path, 16 outputs and stop IDs `[248044,248046]`. Both the Run and Skip continuations must report `stopped`, more than 1 and fewer than 16 retained speculative IDs, `discarded_after_stop > 0`, and ordinary == speculative IDs (`run-qualification.sh:259-262`).
- **Why discovery failed.** The candidates were wiki-32k prefixes around 2049 tokens. Under canonical arithmetic the sampled prefill token was already EOS `248046`, so generation stopped before any speculative round. That is a "first" EOS, not midround. The historical default-stack fixture had produced `[22767,248046]`. Six nearby lengths (2044..2054) all gave `[248046]` (`canonical-bf16-eos-discovery-negative.json`). Continuation text rarely puts EOS in decode positions 2..15.
- **Fix, already done.** A short chat prompt makes the model answer in one token and then end its turn. Fixture `ok` is 22 IDs: "Reply with exactly the word OK and nothing else.", with `enable_thinking=False` and the native template (`short-eos-fixtures.json`, sha 6ec4309e…). It produces `[3793,248046]` with 4 discarded outputs in both graph partitions (`/data/parity4-evidence-20261025/canonical-short-eos-discovery-20261029`, case sha 5349e080…/60bd4fbe…). `run-qualification.sh` has used it since 785cdf8fb1, and both rows passed in `qualification-core-head-fb5ae9ecbc` (rows.jsonl, report sha d3de5755…/e53c9f42…, 2026-10-29 18:07/18:59).
- **What still has to happen.** Re-run the rows on the final bundle. Each EOS row takes about 1 minute; budget about 10 minutes of GPU for six rows including model loads. On Carrack:

```bash
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025; B=$RT/final-bundle-<HEAD>; T=$RT/final-tree-<HEAD>/tree
cd $RT && ROW_IDS=eos/bf16/off/first,eos/bf16/off/midround,eos/bf16/auto/first,eos/bf16/auto/midround,eos/fp8/off/midround,eos/fp8/auto/midround \
  BOUNDARY_TARGET_ARITHMETIC=on GPU_LOCK_WAIT=86400 OURS_XTASK=$B/xtask PTX=$B/probes.ptx \
  EVIDENCE_ROOT=/data/parity4-evidence-20261025/qualification-eos-<HEAD> \
  bash $T/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-qualification.sh $RT
# exit 1 is expected (unselected rows count as unrun); judge by rows.jsonl passed==true for the 6 ids
```

  If `ok` ever stops at the first token on a later arithmetic change, run the existing discovery over the other three fixtures (`digit`, `planet`, `yes`). The gates are unchanged, and each prompt pair takes about 2 minutes: `bash $RT/inputs/short-eos-20261029.sh`, after editing its `X`, `P` and `OUT` to the final bundle and a fresh directory. For the default stack (canonical off), use the same command with `BOUNDARY_TARGET_ARITHMETIC=off`. With two outputs the ordinary == speculative requirement is very likely to hold, but it has not been run.

## Global blockers (every row)

| # | Gap | Exact action | GPU cost |
| --- | --- | --- | --- |
| G1 | No final bundle at the final HEAD | Commit or reject the pending items first: five-row after `parity-san5`, dead steps 5-6 after `parity-dead`, PDL after `parity-pdl2`/`pdlv`, devprop after `parity-devprop`. Then run `RT/inputs/final-bundle-build.sh` at that HEAD, regenerate ROOT with `.omo/notes/final-parity-gen.sh`, and regenerate the adapter `build_receipt_sha256` | 0 GPU, about 40 min CPU |
| G2 | 8 quality rows have no producer | `.omo/notes/quality-rows-run.sh BUNDLE ROOT` then `quality-rows-merge.sh` in one unit on the final bundle. The task row is a 4-item smoke; disclose that | about 1-1.5 GPU-h |
| G3 | No `final-engine-parity` report | `systemd-run --user --unit=parity-final … bash inputs/final-parity-run.sh` (490 jobs) | about 5-6 GPU-h |
| G4 | Final qualification on the final bundle | Core 256 rows (about 3.2 h measured on 10-29), plus the 150 unrun rows (operator 22, sanitizer 66, stack-sanitizer 12, quality 42 bind to committed comparisons, generation 8) | about 3.2 h + about 4-6 h (estimate) |
| G5 | No technique-evidence assembler | Extend `technique-evidence-gen.py` to bind G3's `{report,manifest,samples,quality}` and fifteen runtime reports, with implementation refs from the refreshed table | 0 GPU |
| G6 | No row has a NInfer-side raw run plus an oracle | Per row below: retain both raw JSONs, write `oracle.json` (predeclared bounds), then run `xtask specialize technique-runtime-report --row <id> …` | per row |

G3 can pass only if the OPEN technique gaps that feed gating metrics (ranks 1-6) are closed. Every cell needs median <= 1 and 1/upper-CI >= 0.97.

## OPEN items, ranked (gating impact first, then cost)

| Rank | Row / check | Gap (measured) | NInfer ref | Exact action | GPU cost |
| --- | --- | --- | --- | --- | --- |
| 1 | Prompt attention / throughput (gates `target_prefill_ms`, `full_request_ms` at 2048..32767) | 8K FP8 `attention_prompt_fp8_mma_v3_k_rotated` 66.41 vs `mxfp8_kv_tiled_mma_kernel` 58.62 ms (+7.79, +13%); merge +0.98. BF16 tiled 78.76 vs 75.24 (+3.52). Grows roughly quadratically with context, so 32767 is the worst cell. The barrier structure is identical (2+2, source lines in the matrix), so the gap is not about barriers | `softmax_attention/kernels/causal/mxfp8_tiled_mma.cuh:39`, `causal/bf16/tiled_mma.cuh:15` | ncu both kernels at 8K and 32K. Compare SASS hot loops: `cuobjdump -sass` on pinned NInfer and our PTX via ptxas. Port the difference as an opt-in candidate, then run the operator check, three sanitizers, a 7-pair prefill A/B and NLL at 512/4096/8192 | ncu about 0.5 h; candidate A/B + san + NLL about 2.5 h |
| 2 | Graph/device control / throughput (gates `decode_tok_s`, `full_request_ms`) | Proposal-to-verify handoff 0.135 vs 0.007 ms/round. Graph-boundary +0.023 BF16 / +0.097 FP8. Eager draft launch +0.042 | `ops/sequence/verify.cu:95`, `models/qwen3_5/program/decode.cpp:116`, `core/pdl.cuh:43` | Collect `parity-devprop`, `parity-pdl2` and `parity-pdlv` (already queued). Promote whichever are exact and faster. Then re-run attribution: `RT/inputs/reattr-run.sh` on the new HEAD | already queued; re-attribution about 0.5 h |
| 3 | MTP draft attention (decode; no own row, counts under Graph/device control and Draft decode) | +0.165 BF16 / +0.077 FP8 ms/round. `MESH_SPECIALIZE_MTP_ATTENTION` exists for BF16, opt-in, without its own A/B. The FP8 variant spilled | NInfer grouped-MMA draft attention (reattr transition table) | A/B `MESH_SPECIALIZE_MTP_ATTENTION=on` vs unset, 7 pairs BF16 MTP4 pg19-8k, plus sanitizers. Redesign FP8 without spills | about 1 h BF16; FP8 needs a helper |
| 4 | Verify projections / throughput | NVFP4 MLP gate/up+down +0.098 BF16 / +0.079 FP8 ms/round. Five-row FP8 projection pending (0.9957/0.9949) | `linear/add/nvfp4/shapes/n5120_k17408.cu:8`, `swiglu/nvfp4/shapes/n34816_k5120/a16.cu:31` | Commit five-row after `parity-san5`. Then run `.omo/notes/ncu-nvfp4-run.sh` (19-minute cap) on the NVFP4 verify entries and compare against NInfer's `nvfp4_a16_sliced_k_mma` | san5 queued; ncu about 0.3 h; candidate about 2 h |
| 5 | Prefill normalization + Session init (gates `target_prefill_ms` at 106/512) | Target norms +0.081/+0.083 ms/round in verify. Pre-fusion prefill norms +3.70 ms/8K. Cold TTFT 1.12-1.13x NInfer, measured before today's prefill promotions | `normalization/rmsnorm/kernel/cta.cuh:12` | Re-run the session-zero TTFT sequence on HEAD (`RT/inputs/szab*.sh` recipe, 5 requests x 3) and the prefill attribution (`prefill-attribution.py` with new ours nsys). If short cells still lose, target the post-sample H2D/alloc burst (7.45 ms BF16 at 8K, `prefill-kernel-attribution-20261029.md:25`) | about 1 h |
| 6 | Context/cache ownership / memory (gates `peak_memory_bytes`) | Matched capacity: NInfer 24372 MiB vs ours about 24.3-25.1 GB at 8K. At 32767 ours was 1.03-1.06x in an older matched run | `include/ninfer/types.h:47`, `runtime/engine/context_capacity.cpp:138` | Run NVML peak per process, both engines, at 32767 BF16 and FP8, on the final bundle and adapter (`RT/inputs/peakmem.sh` pattern). If over, cut arena/pool (0.62+0.60 GB) or make paged storage the default for the target | about 0.5 h |
| 7 | Quantization / operator, throughput | Post-fusion prefill quantize share unmeasured. No NInfer bytes/scale comparison | `linear/kernels/fp8/fp8_a8.cu:22`, `common/quant/fp8.cuh:20`, `linear/kernels/nvfp4/nvfp4_a4.cu:35` | Ours: `fp8-quantize-check` and `prefill-fused-quant-check` raw JSON. NInfer: quantize step from `ninfer_fp8_linear_add_bench` / `ninfer_nvfp4_linear_add_bench` on the same shapes. Write oracle, then technique-runtime-report | about 0.5 h |
| 8 | Prompt attention / safety | Qualification sanitizer rows `sanitizer/{memcheck,synccheck,racecheck}/kv-fp8-prompt-mma-v3-check` unrun | n/a | Part of G4 (ROW_IDS of those three) | about 0.3 h |
| 9 | Sampling / target-distribution, penalties, speculative-acceptance | NInfer side missing. Penalties are applied in NInfer acceptance (`greedy_drafts/kernel.cuh:25`) | `sampling/sample/entry.cpp:18`, `acceptance/greedy_drafts/kernel.cuh:8` | `ninfer_sampling_select_bench` on the 64 rows behind `optimized-sampling-real-logit-oracle.json`. Add a penalty case to `xtask … sampling-oracle`. Define acceptance equivalence as distribution-level, not RNG-stream | about 0.5 h + CPU harness work |
| 10 | Prefix reuse / identity-bound-restore, in-flight-retirement | No restore-latency receipt after 89fa214434 (it was 129 vs 1 ms). No in-flight retirement case. NInfer has no prefix bench | `runtime/engine/context_cache/prefix_index.h:14,26` | Re-run `sched-prefix` (wiki-32k 2048/8192 + repeat) on HEAD through the adapter, which observes NInfer reuse. Add a retirement-during-request case to the live scheduler proof | about 0.5 h + harness |
| 11 | Scheduler/executor / fairness, admission, cancellation | No pressure harness on either side. NInfer `ExecutionPool::try_reserve` has no bench | `runtime/executor/execution_pool.h:63` | New harness first: N owners x M requests with a predeclared skew bound, in-flight cancel. NInfer side through the adapter with concurrency > 1 | harness (CPU), then about 1 h |
| 12 | Every NEEDS-FINAL-RUN row (Draft FC, GDN norm/gating, GDN conv, GDN recurrence, Benchmark semantics) | Only G3, G4 and G6 artifacts are missing. Draft FC throughput sits near 1.00 after MMA and may fail on noise | listed in the matrix | Raw both-side runs per row: `native-mtp-q8-fc-check` vs `ninfer_mtp_pack_bench`; `gdn-*-check` vs `ninfer_gdn_control_bench`/`ninfer_causal_conv1d_silu_bench`/`ninfer_gdn_replay_bench`; benchmark semantics from G3 itself | about 0.25 h per row, about 1.25 h total |

## Wording corrections made in the matrix

- The Prompt attention barrier statement was not an unsupported hypothesis. It is now cited by line on both sides: ours `attention_prompt_fp8_mma_v3.rs:45,67,72,97`, NInfer `mxfp8_tiled_mma.cuh:114,212,296,438`. Two of each sit inside the key loop. The remaining "barrier latency could still differ" text names no measurement and is not used as a claim.
- No "register hypothesis" wording remains. The one register mention (canonical FP8 projection, 40 registers) is a measured CUDA resource value (`canonical-fp8-rows.md:109`).
- Removed stale "queued" claims: FP8 quality (all 6 windows pass), the simt1 candidate (rejected), the BF16 midround EOS rows (met). The FP8 down-family device run is now recorded as never executed, because its evidence directories are empty.

## Not assessed here

The pending uncommitted items (five-row, PDL, devprop, dead steps 5-6) were not re-measured. Their numbers come from the notepad and helper notes. The GPU costs above are estimates from earlier run times, except core qualification (3.2 h measured) and final parity (5-6 h from the prep note).
