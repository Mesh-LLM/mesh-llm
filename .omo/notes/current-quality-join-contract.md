# Current qualification to parity quality contract

This is an implementation design based on local source reads, not a quality verdict. No GPU, SSH, Cargo, git, service, installer, producer, or gate command ran. The future current 406-row qualification and the remote d712 matrix were not inspected as completed artifacts. The parent-supplied collection root is `/data/parity4-evidence-20261025/fresh-parity-d712-20261102`; its deliberately archived `[]` must remain unchanged.

Use one small CPU exporter over existing receipts and validators, not a new qualification framework. Do not run `.omo/notes/final-parity-gen.sh` or `.omo/notes/quality-rows-build.py` unchanged. The former assigns a current tree hash to historical NLL sources. The latter accepts `IDENTITY_ONLY`, rewrites exit 1 to 0, allows a memcheck state-drift exception, and validates a weaker racecheck union than the current runner.

## Inputs and admission

Use the collection run's archived `parity-run/manifest.json` as M, its `parity-run/samples.json` as S, the future qualification directory as Q, and a new output directory as J. Never patch M to make evidence fit. Compare its complete `required_quality` set to the exact 68-key set below; reject a different contract rather than dropping keys or choosing by `(kind,kv)` alone.

Before exporting any completed row:

1. Parse JSON strictly: reject duplicate object fields, duplicate row IDs/keys, malformed or nonfinite numbers, missing inputs, unknown keys, ambiguous stream/domain joins, and changed artifacts. Require exactly one matching input for every join.
2. For full current qualification, require Q's exact inventory, 406 unique rows, `evidence_and_inventory_valid=true`, `partial_selection=false`, `complete=true`, `all_passed=true`, `runner_exit_code=0`, and a validated rejection witness. Recheck raw files instead of trusting aggregate booleans. The inventory is 22 operator + 66 operator-sanitizer + 4 interleaving + 224 boundary + 8 EOS + 20 failure + 42 quality + 8 generation + 12 stack-sanitizer rows. Parent-authorized bounded NLL export is a separate admission: the 42 contributing quality rows may produce the 60 genuine NLL rows before full 406 qualification completes. Require all 42 original exits zero, report/input hashes, current build/source joins, real CPU comparison audits, and complete reference provenance. Label that output `partial60of68`, C2 `INCOMPLETE`, C1 not established, and full qualification not established. Missing or failed unrelated qualification rows remain unresolved, not waived or relabeled. This exception does not permit an identity waiver, fabricated original reference process receipts, or a full C1/C2 completion claim.
3. Rehash Q `inputs.sha256`, every contributing `rows.jsonl` report, its recorded `report_sha256`, actual command/log, and expected-case file/digest where present. `run_command` emits `.command`, `.log`, and `.sha256`; their relationship to each row must be explicit, including batch-boundary command names. Recheck after export to detect changes during reading.
4. Establish an authentic build chain: frozen source listing -> source-tree digest -> build/archive receipt -> actual executable/PTX bytes -> original producer command. Match M's ours `source_revision`, `source_tree_sha256`, `build_receipt_sha256`, `executable_sha256`, and `ptx_sha256`, and actual model/tokenizer bytes and GPU/driver identity. A current source checkout, a report path, or matching PTX alone is insufficient. Q does not itself contain every BuildIdentity field: require the original bundle/source/build and live-device receipts as exporter inputs. If unavailable, stop with missing provenance; do not synthesize fields. Evidence-only runner/replay tool identities are separate from the frozen inference bundle, never silently substituted for it.
5. Require frozen default selectors: no attention opt-in, stream execution, max rows 2048, canonical target OFF, matching KV/graph/case for each mapped receipt. Check Q's `candidate-selectors.json`, selector provenance, environment, and actual invocations. Score control overrides are the reviewed `exact-control-env.json`, not the default candidate. Default control/candidate use the same current bundle but intentionally different arithmetic selectors.
6. Bind reference evidence to M's NInfer pinned source/build, model/tokenizer, KV, prompt/window protocol, executable/static-library receipts, and actual scoring tool. An adapter build receipt does not identify the separate `ninfer-perplexity` executable. Supply that tool's original build/link provenance as well. Reuse reference reports only if their own complete original identity/protocol chain matches; never relabel their source hash as ours.

The sorted Rust-source-listing digest convention is documented in `final-parity-gen.sh:32-36`. Recompute against the actual frozen build tree, not the current working directory by assumption. Executable/PTX hashes are necessary but do not prove that tree built those bytes.

## Exactly 60 NLL keys

All have `kind=nll`, `stack=default`, `case=frozen-12288-token-streams`. The exact set is the Cartesian product of:

- `kv`: `bf16`, `fp8`;
- `(context,stride)`: `(512,256)`, `(4096,2048)`, `(8192,4096)`;
- `mode`: `verify`, `decode`;
- `domain`: `overall`, `english_reference`, `english_long_form`, `chinese_reference`, `ninfer_code`.

This is 2 x 3 x 2 x 5 = 60 distinct full QualityKeys, not 60 qualification processes. Each of the 12 comparison reports yields exactly five rows. Stream bindings are `wikitext-00 -> english_reference`, `pg19-00 -> english_long_form`, `zhwiki-00 -> chinese_reference`, and `ninfer-00 -> ninfer_code`. Each input stream has 12288 IDs. Require the exact little-endian-u32 input digests in `quality-corpus-contract.json`, not just domain names or counts.

For each KV K and context C, the qualification row prefix is `quality/K/C/`, with directory stem `Q/quality__K__C__`:

| Key mode | Control directory | Candidate directory | Repeat directory | Comparison report |
|---|---|---|---|---|
| verify | `off` | `on` | `repeat` | `compare.json` |
| decode | `off` | `on-decode` | `repeat-decode` | `compare-decode.json` |

Directory entries above append to the stem; score reports are `<directory>/manifest.json`. Control is decode-mode in both comparisons. Verify mode is target verify arithmetic with speculation OFF, not an MTP-generation evaluation. The six `off` + 24 candidate/repeat + 12 compare qualification rows are the 42 supporting rows.

Reuse `score_passed` / `score-dispatch.jq` against each scorer manifest and the reviewed control/corpus contracts. Recompute the comparisons with the existing `compare_scores.py` into NEW audit outputs using the original control, candidate, repeat, and NInfer paths, with `--decode-only` for decode. Compare semantic values to the archived comparison; do not require path-dependent JSON byte equality. Its `load_dir`, `require_stream_protocol`, `compare_internal`, `determinism`, and `full_logit_determinism` already validate score records, target ordering, windows, and repeats. Recheck scorer manifest PTX/model identities against M and the original invocation chain. `model_score.rs:179-185` annotates model/PTX but does NOT annotate the executable or source-tree digest; those must come from Q/build provenance.

| QualityEvidence::Nll field | Genuine source |
|---|---|
| `control`, `candidate` | comparison `overall.control_mean_nll` / `candidate_mean_nll`, or `domains[D]` equivalents |
| `reference` | comparison `ninfer.candidate.overall.ninfer_mean_nll`, or exactly one `ninfer.candidate.streams[]` matching D and the pinned stream ID |
| `tail_loss_fraction` | same overall/domain comparison partition |
| `overall` | exactly `D == "overall"` |
| `targets` | same partition's `scored_tokens`; context-512 overall must equal 49148 |
| `logits_sha256`, `repeated_logits_sha256` | candidate/repeat matching stream `full_logits_sha256`; overall is SHA256 of sorted-by-stream-ID digest strings, each followed by LF, as in the old generator |

Require reference status `VALID`, exact same KV (including documented fp8-e4m3-r256 alias), model/tokenizer/corpus/window identity, full-logit hashing enabled, and record/full-logit repeatability. `compare_ninfer` explicitly leaves logical weight and tokenizer equivalence unverified; external provenance must close that gap. A comparator PASS alone is insufficient: it allows 0.5% overall increase, while `quality.rs:156-165` allows only 0.1%. Enforce the final gate's positive finite NLLs, candidate/control <= 1.001 overall or <= 1.01 domain, candidate/reference <= 1.001 for EVERY partition, tail < 0.001 for EVERY partition, positive target count, and matching full-logit digests. Do not copy overall reference NLL into each domain.

Dispatch count is the genuine candidate `stream_forward.head_schedule.selected_mma`, required positive by `score-dispatch.jq`; store its field path in provenance. This is dispatch evidence, not a number invented from output length.

## Exactly eight other keys

All have `stack=default`, `context=0`, `stride=0`, `domain=case`. Copy every key byte-for-byte from M.

| Kind / KV / mode / case | Mapping and remaining producer |
|---|---|
| generation / bf16 / mtp4 / 256-token-continuation | Additional real MTP4 vs plain receipts, below. Qualification `generation/bf16/{story-128,pg19-512}/{off,on}` explicitly sets speculation OFF in both arms; it cannot supply this key. |
| generation / fp8 / mtp4 / 256-token-continuation | Same extra producer for FP8. Qualification generation is still useful independent default-target degeneration evidence. |
| task / bf16 / default / unbound-task | No task row exists in the 406 inventory. Produce the four-fixture smoke task below; keep its limitation explicit. |
| operator / bf16 / default / unbound-operator | Reuse all 22 `operator/OP` real independent reports, plus the six promoted-default checks listed below to preserve the old concrete 28-check binding. `within_bound` requires every report `all_passed=true`, original exit 0. `guards_intact` requires applicable guard fields true and at least one actual guard witness. |
| state / bf16 / default / unbound-state | Reuse six `boundary/bf16/auto/{fresh,retained_fused}/{2047,2048,2049}/4` receipts. Require exact expected-case/prompt joins, native PASS, and successful native replay. Set `equal` from actual native comparison and independent defined-state hash comparisons, not token equality alone. |
| memcheck / bf16 / default / unbound-memcheck | Reuse `stack-sanitizer/bf16/auto/memcheck` only with real exit 0, native case PASS/replay, complete tool summary, and zero errors. Q's memcheck-only drift allowance does not satisfy this stricter identity contract. |
| synccheck / bf16 / default / unbound-synccheck | Reuse `stack-sanitizer/bf16/auto/synccheck` with exit 0, native case PASS/replay, complete summary, and zero errors. |
| racecheck / bf16 / default / unbound-racecheck | Reuse current `stack-sanitizer/bf16/auto/racecheck` admission, binding, validation, and entire family union. No old filtered summary or `.done` marker can replace current coverage admission. |

For state, each trial must have `ceil(prompt_tokens/2048)+1` boundaries (chunks plus draft initialization). Across six cases and both Run/Skip trials, expected = 28, observed must equal 28. Compare target/draft state `(past,capacity,poisoned,region name/offset/bytes/hash)`, hidden/logit hashes, terminal tokens, and final target/draft state. Reuse native `compare::trials` through `qwen-prefill-boundary-check replay`; it also checks acceptance/cursors and per-round state. Count actual `boundaries[].dispatch.body_entries` lengths across both trials for `dispatch_count`, as the old builder does, and require positive. Never count expected boundaries as observed dispatches.

For operator guards, reuse the old `guard_values` traversal with its explicit `omitted_plane_untouched` applicability exception, backed by the corresponding omitted-plane mismatch/guard checks. Do not blindly require every field containing "unchanged" to be true without checking its meaning. Archive the exact frozen check list, report hashes, and guard field paths. Count actually completed independent check invocations (28) for the operator dispatch witness, preserving the old binding; describe that unit explicitly rather than claiming 28 kernel launches.

For sanitizers, evidence tag is `kind=sanitizer`, not the QualityKind tool name. `errors` is the maximum nonzero error/hazard/warning summary count; require final clean summary and reject any earlier nonzero summary. `completion_summary` requires both real tool completion and the native successful workload, not just text matching. Dispatch comes from the corresponding real boundary receipts. For racecheck aggregate across the verified family receipts without pretending repeated family executions are unique workload launches.

Current racecheck admission must rehash `admission.json`, `coverage-binding.json`, `coverage-validation.json`, config, coverage manifest, family receipts, original commands/logs/raw dumps, trace and SASS inventories, replay binary, input files, selectors, tools, and device identity. Reuse `racecheck_coverage` and `racecheck-validation/check.py`; require all family exits zero, exact ordinal/filter/window matches, no duplicate observations, full shared-symbol coverage or the checker's explicitly bounded capped witnesses. Preserve `coverage=bounded-capped` when reported and `excluded_scope=small-row-6-11`; do not claim all-input or all-launch coverage. Missing per-KV/graph sidecars are a producer prerequisite failure, not permission to downgrade to the legacy builder.

## Bounded remaining producer invocations

These are parent-run recipes, not commands executed here. Resolve actual absolute inputs and use new directories, the parent's serial GPU admission/lock, original command/log/exit capture, and frozen clean environment. No hardcoded historical runtime paths should be inherited from the old producer.

1. **Eight generation invocations** (unless genuinely matching current matrix receipts already exist): KV bf16/fp8 x input lengths 106/512 x profiles `K-off`/`K-mtp4`. Reuse the exact frozen pair-0 ours jobs in collection `commands.json`, changing only unused output and cache paths and preserving the original env vector:

   `"$BUNDLE/xtask" specialize parity-bench-ours --manifest "$M" --profile PROFILE --input-tokens N --pair 0 --pair-position 0 --artifact "$ARTIFACT" --ptx "$BUNDLE/probes.ptx" --output "$NEW_OUTPUT"`

   Honor the actual plan's argument/env ordering and pair position; require exactly one selected job. Read `measured.json.generated_token_ids` and `raw.json.repetitions[0].speculation.rounds` (512 MTP4 candidate) for dispatch. Require both arms 256 IDs at both prompts, exact M cell prompts/resolved/build identities, and genuine completed/exit-zero receipts. Row token arrays come from the 512 case; provenance binds both cases. Reuse `loop8`/`runaway` predicates from the old exporter: no candidate runaway eight-special-token run and no novel triple repeated eightgram. Require ordinary/speculative equality at both prompts for active C1 even though quality mode alone would permit divergence. Store first divergence including length-only mismatch. Existing full matrix receipts may replace these launches only after the same full joins and raw provenance checks.

2. **Six additional operator invocations**, since the 406 supplies only the first 22 of the historical 28-check binding:

   `"$BUNDLE/xtask" specialize OP --ptx "$BUNDLE/probes.ptx" --device 0 --output "$NEW_REPORT"`

   OP is exactly `verify-attention-mma-check`, `fp8-prefill-mainloop-check`, `prefill-fused-quant-check`, `native-mtp-q8-fc-mma-check`, `mtp-ops-check`, `fp8-swiglu-tma-check`. Use frozen default selectors, not an opt-in candidate. Unsupported commands in the actual frozen binary block this binding; do not drop them silently.

3. **Nine task processes**: eight ours (control bf16-off / candidate bf16-mtp4 x `ok,digit,planet,yes`) plus one pinned adapter sequence process. Reuse the corresponding frozen 106-cell env vectors for ours:

   `"$BUNDLE/xtask" specialize qwen-model-bench --artifact "$ARTIFACT" --tokens "@$FIX/NAME.txt" --output-tokens 16 --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0 --output "$NEW_REPORT" --capacity 40960`

   `"$ADAPTER" --artifact "$ARTIFACT" --tokens "$FIRST_U32" --sequence "$SEQUENCE_JSON" --device 0 --max-context 40960 --prefill-chunk 2048 --kv bf16 --speculation 0 --proposal-head full --output-tokens 16 --temperature 0 --seed 1 --allow-prefix-reuse false --stop none --warmup-output-tokens 2 --warmup 1 --repetitions 1 --output "$NEW_ADAPTER_REPORT"`

   Use raw token fixture manifests and check text files equal their exact arrays and declared hashes. Sequence order is `ok,digit,planet,yes`; first.u32 is the first prompt encoded LE u32. Resolve answer IDs from the actual pinned tokenizer and require its digest equals M, rather than assuming old numeric IDs. Answers are `OK`, `4`, `Earth`, `Yes`. Each arm is correct only if all four first generated IDs match its answer; populate the three `*_correct` booleans from actual outputs. Require candidate not worse than control and reference under `quality.rs`; preserve per-item outcomes, original exits, prompt/build/PTX/adapter identity and library provenance. Dispatch witness counts 12 actually observed arm/item results, as the old exporter, with the unit recorded. This is a four-item first-token smoke task, not established task accuracy, AIME/GPQA/BFCL, or a capability benchmark. The 406 and successful EOS fixtures cannot infer its answers. A broader task criterion still needs an agreed dataset/producer.

4. **At most six NInfer scoring processes if references lack genuine compatible provenance**. Reuse the invocation in `run-reference-quality.sh:28-31`, not its historical path defaults:

   `"$PINNED_NINFER_PERPLEXITY" "$ARTIFACT" --corpus "$PINNED_CORPUS_MANIFEST" --context C --stride S --kv-dtype K --device 0 --output "$NEW_REFERENCE_OUTPUT"`

   K is bf16/fp8 and (C,S) is the three window pairs above. Freeze the scorer executable/source/build, linked engine, corpus/tokenizer/model, GPU/driver, command, exit and report. Supply these to the future 406 run via `NINFER_QUALITY_ROOT`; do not regenerate references from an unrelated NInfer build merely because the windows match.

The 406 already supplies the state and full stack sanitizer workloads if they pass strict admission; no duplicate producer is needed for those. Its racecheck sidecars may still require genuine collection/replay preparation: the runner accepts `RACECHECK_CONFIG_BF16_AUTO`, `RACECHECK_MANIFEST_BF16_AUTO`, `RACECHECK_RECEIPTS_BF16_AUTO`, plus actual profiler/disassembler/replay tools. The other KV/graph combinations are required for full 406 completion too. Do not fabricate sidecars from family names or infer launch ordinals from aggregate counts.

## Output fields and fail-closed behavior

Write J's per-row evidence records before `quality-complete.json`. Reuse `sha_file`, `artifact`, `first_failure`, `emit`, `loop8`, `runaway`, state-hash extraction, and applicable guard traversal from the existing builder, with strict identity admission replacing its waiver paths. Do not use its eight-key dictionary as a join for the 60 NLL rows. One explicit full-key map suffices.

Every QualityRow has schema `ninfer-parity-v2`, exact key, unique nonempty receipt ID, `source_sha256=M.builds.ours.source_tree_sha256` ONLY after the genuine current build chain is established, `completed=true` ONLY when all contributing artifacts exist and validate, original `exit_code` (zero only if every contributing process actually returned zero), positive witnessed `dispatch_count`, and the appropriate evidence fields above. Reject export on a failed identity join or any nonzero process exit; preserve the original failed evidence and diagnosis. Incomplete prerequisites produce no completed replacement row and no successful join receipt. Never turn rc 1 into rc 0, even when another case in a batch caused it; rerun the needed bounded batch on the same frozen build if clean process evidence is required.

Set `raw_output_sha256` to SHA256 of the immutable per-row evidence JSON, following the existing non-NLL `emit` convention. For NLL this deliberately strengthens the old comparison-file-only binding. The evidence record includes the complete key, manifest digest, producer row IDs, actual numeric/vector field paths, all raw report/record/sidecar/command/log digests, original exits, build/source chain, selectors, device/tool identities, and reference bindings. Hash the comparator output as an artifact inside it. A raw hash must resolve to real bytes; `quality.rs` only checks hash syntax and cannot verify this external chain itself.

Write separate provenance binding all 68 evidence records and `quality-complete.json`, original archived manifest/samples digests, exporter identity, complete Q inventory/report digest, and the additional producers. Require exactly 68 distinct expected keys, no unexpected rows, and no missing kinds before running the existing gate. Do not edit collection `INPUTS.sha256`, archived `[]`, or its original verdict.

Parent's final CPU invocation, using new outputs:

```bash
"$BUNDLE/xtask" specialize parity-gate \
  --manifest "$ROOT/parity-run/manifest.json" \
  --samples "$ROOT/parity-run/samples.json" \
  --quality "$QUALITY_COMPLETE" --output "$FINAL_GATE"
```

Require successful exit and inspect all failures/incomplete fields, not just quality counts. A later PASS does not rewrite the collection-run INCOMPLETE record.

## C1 identity is stronger than the quality-mode gate

M's `speculative_identity=quality` permits generation vectors to differ and records matrix divergence. It does not waive boundary native checks or establish active C1. `compare::trials` requires ordinary/speculative equality in BOTH Run/Skip, then acceptance/cursor equality, `validate_rounds`, and final target/draft equality. An identity mismatch returns before the latter checks. A quality-row-builder exception therefore cannot establish them. Require every selected state/sanitizer receipt to pass native comparison/replay, and retain the full current qualification/C1 evidence separately. Any identity mismatch blocks this join's success and remains a real current failure to diagnose; canonical-on evidence cannot certify default-off. Neither 60 target NLL rows nor the four task fixtures establish speculative identity.

## Source anchors and verification limits

All paths below were read locally. Line anchors refer to that source, not to executed evidence:

- `.omo/notes/quality-rows.md`: historical eight-row scenario bindings, explicit waiver cost, fabricated dry-run limitation.
- `.omo/notes/quality-rows-build.py:29,74-101,115-154,157-210,216-255,270-341,344-409`: bundle check, row envelope, generation/task, guards, state, old union and exit rewrites.
- `.omo/notes/quality-rows-run.sh:107-203`: actual generation replay, task and additional operator invocation interfaces; historical defaults are not current provenance.
- `.omo/notes/final-parity-gen.sh:32-36,69-146`: source digest convention and historical NLL field mapping/relabeling.
- `.omo/notes/fresh-parity-runbook.md`: collection-only archival, later gate interface, unresolved identity objective.
- `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/parity-manifest-default-quality.json:979-1663`: exact required keys.
- Same directory `run-qualification.sh:5-46,60-145,273-350,465-547,550-816,834-933`: inventory, hash recording/aggregate, native admission, scorer/generation, current sanitizer union, inputs/default environment.
- Same directory `score-dispatch.jq:1-80`, `quality-corpus-contract.json:1-29`: actual schedule and corpus requirements.
- Same directory `racecheck-validation/check.py:48-163,171-272`: strict artifact/config validation, native replay, launch coverage and bounded scope.
- Same directory `run-reference-quality.sh:5-40`: actual reference producer CLI and its provenance limitations.
- `crates/mesh-specialize/validation/scripts/compare_scores.py:44-66,121-137,209-307,339-383,406-452`: binary records, partition statistics, repeat checks, reference protocol/limitations and CLI.
- `tools/xtask/src/specialize/model_score.rs:179-185`, `model_bench.rs:81-92`: actual report identity annotation.
- `tools/xtask/src/specialize/parity_contract/model.rs:204-282`, `quality.rs:5-41,44-120,130-231`, `execute.rs:136-142`: row schemas, thresholds, weak source-hash membership check, input archival.
- `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/compare.rs:349-429,551-608`: native boundary identity/dispatch/state and continuation checks.

No manual runtime PASS is claimed. This bounded task supplies the contract only. Actual 406 reports, additional producer results, complete source/reference provenance, and final gate output remain parent execution prerequisites. No separate QA matrix or script was created because the assigned writable scope is this new note only.
