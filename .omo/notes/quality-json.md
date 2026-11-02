# parity quality.json (2026-10-29)

File: `.omo/notes/quality.json`. It is a JSON array of 50 `QualityRow`s, schema `ninfer-parity-v2`. It was built from committed comparison reports and Carrack score manifests. No GPU was used.

## 1. Format (model.rs / quality.rs)

Each row has these fields. All structs are `deny_unknown_fields`.

- `schema`
- `key`: `{kind, stack, kv, context, stride, domain, mode, case}`. It must equal an entry of `manifest.required_quality`. Rows must be unique, and `receipt_id` must be unique and non-empty.
- `receipt_id`
- `source_sha256`: must equal some `builds.*.source_tree_sha256`, otherwise the gate aborts with "quality source does not join a build".
- `raw_output_sha256`
- `exit_code`
- `completed`
- `dispatch_count`: must be > 0, otherwise it is a FAIL.
- `evidence`: tagged by `kind`. The NLL variant is `{kind:"nll", control, candidate, reference, tail_loss_fraction, overall, logits_sha256, repeated_logits_sha256, targets}`.

NLL pass conditions:

- `candidate/control <= 1.001` for the overall row and `<= 1.01` for a domain row.
- `candidate/reference <= 1.001`.
- `tail_loss_fraction < 0.001`.
- `logits_sha256 == repeated_logits_sha256`.
- `overall` is true only for the `overall` domain.
- `targets == 49148` for overall at context 512.

## 2. How each field was derived

| Field | Source |
|---|---|
| `source_sha256` | `4b255c78...6401`, which is `builds.ours.source_tree_sha256` in `parity-manifest.json`. This is a join to the ours build, not a hash of the raw score dirs. The schema defines no per-row source hash computation, only the build join. |
| `control` / `candidate` | The comparison report's `overall` or `domains[d]` `control_mean_nll` / `candidate_mean_nll`. |
| `reference` | The report's `ninfer.candidate` NInfer mean NLL: the overall value, or the matching stream's `ninfer_mean_nll`. |
| `tail_loss_fraction`, `targets` | The report's `overall` or `domains[d]`. |
| `raw_output_sha256` | sha256 of the committed `quality-<kv>-context<N>-<mode>-comparison.json`. |
| `logits_sha256` (domain row) | `full_logits_sha256` of the candidate `on` / `on-decode` run's score manifest for that domain's stream. `repeated_logits_sha256` is the same for the `repeat` / `repeat-decode` run. |
| `logits_sha256` (overall row) | sha256 of the four per-stream logit hashes, each followed by `\n`, ordered by stream id (`ninfer-00`, `pg19-00`, `wikitext-00`, `zhwiki-00`). The schema only requires a 64-hex string equal between candidate and repeat. This construction is my choice. |
| `dispatch_count` | The run manifest's `stream_forward.head_schedule.selected_mma`, which is positive. Range 5 to 9853. |
| `exit_code`, `completed` | 0 and true, because the report verdict is PASS and the `gates` all PASS. |

Carrack raw dirs read, read-only:

- BF16: `/data/parity4-evidence-20261025/deferred-remaining-long-quality/quality__bf16__{512,4096,8192}__{on,repeat}[-decode]/manifest.json`
- FP8: `/data/parity4-evidence-20261025/quality-fp8-default-20261029/quality__fp8__{512,4096}__{on,repeat}[-decode]/manifest.json`

Consistency checks:

- Every repeat logit hash equals its candidate hash, for all 50 rows.
- Every report has verdict PASS, `forward_rows` 512, and a `score_mode` matching the key.
- The committed decode comparison hashes match the Carrack `compare*.json` byte for byte for BF16-512, BF16-4096, FP8-512 and FP8-4096 decode. The BF16 verify and BF16-8192 decode reports differ only in the recorded `/tmp` paths and last-digit float noise. The committed copies are used.

## 3. Rows built: 50 of 68

| Group | Rows |
|---|---|
| BF16 verify, decode: 512, 4096, 8192, 5 domains each | 30 |
| FP8 verify, decode: 512, 4096, 5 domains each | 20 |

## 4. Pending, not fabricated: 10 FP8 context 8192 NLL rows

These are `kv=fp8`, `context=8192`, `stride=4096`, modes `verify` and `decode`, in 5 domains each. Run dirs `quality__fp8__8192__*` exist only as `off` plus a log, with no `compare.json`. Once the FP8 8192 run finishes, run the following. The per-run `.command` files show the exact flags.

- The FP8 8192 `compare.json` / `compare-decode.json`.
- `compare_scores.py` for verify, then for decode.
- Copy the outputs to `quality-fp8-context8192-{verify,decode}-comparison.json`.

Then rerun the generator, which is the JS cell logic described in section 2. `rep` is keyed by those filenames.

## 5. Validation (Carrack, CPU only, `fp8-r80-bundle/xtask`, `CUDA_VISIBLE_DEVICES=`)

```
xtask specialize parity-gate --manifest parity-manifest.json --samples <(echo '[]') --quality quality.json --output gate.json
=> manifest admitted, all 50 quality rows accepted (no "unexpected", "duplicate", or "does not join a build" error)
=> verdict INCOMPLETE, failures 0, incomplete 403
```

Before this run, the helper's previous gate output was 453 incompletes, 68 of them "missing quality row". The 50 rows removed exactly 50 incompletes, leaving 403:

- 245 missing pair N for each cell.
- 35 insufficient qualification pairs.
- 105 missing required `{target_prefill_ms, decode_tok_s, full_request_ms}` pairs.
- **18 missing quality row**, which is 10 pending FP8 8192 NLL and 8 unproducible rows (below).

The artifacts are at `$RT/tmp/helper-quality/{quality.json,parity-manifest.json,gate.json}` on Carrack.

## 6. Caveats

1. The BF16 score runs used `ptx_sha256 215d54c0...`. The FP8 runs used `403f1c82...`, which is the manifest PTX. Both use artifact sha `74d2c571...`. The source-join check cannot detect this, so BF16 quality is not provably from the exact manifest PTX.
2. Quality was scored by the `off`/`on` score runs, not by the parity-run binary. The tree join is the same snapshot assumption already flagged in `parity-manifest.md` gap 5.
3. An NLL row only passes if the report data does. The gate reported 0 failures.

## 7. Rows with no producer: 8

All 8 keys are `stack=default`, `context=0`, `stride=0`, `domain=case`. I list the evidence that could feed each, and the command that would produce it.

| Key (kind / kv / mode / case) | Existing evidence | What is missing | Command to produce |
|---|---|---|---|
| generation / bf16 / mtp4 / `256-token-continuation`, and the same for fp8 | `generation-quality-checkpoint.json` has `ids` for story-128 and pg19-512, off and on, 256 outputs each, both KVs. Its status is `full_qualification_complete: false`, `unrun_rows: 374`. The requirement is mtp4 `token_ids == control_token_ids`. `ninfer-mtp4-8192-reference/` and `ninfer-mtp4-8192-frozen-prompt/` hold NInfer MTP4 IDs. | The checkpoint is on/off, not mtp4 vs the ordinary-target control. No row has the `runaway_special_tokens` or `novel_repeated_eightgram` flags. No exporter to row format. | Run `parity-run` slots for ours `bf16-off` and `bf16-mtp4` at the same prompt (GPU, parent). A converter then emits `Generation{token_ids, control_token_ids, mtp:true, ...}` from their receipt IDs. The off-vs-mtp4 identity is already enforced in `collect::validate_sample`. The eight-gram check needs a small script over the 256 IDs. Row generator is not written. |
| task / bf16 / default / `unbound-task` | None. No task-accuracy corpus exists anywhere in the evidence tree. | The case name is a placeholder. No dataset, no control, candidate or reference correctness. | Define the task (for example a fixed multiple-choice or exact-match set), then score control, candidate and NInfer reference with `qwen-model-score` or the raw bench. The task row also gates `candidate >= reference` overall. |
| operator / bf16 / default / `unbound-operator` | `canonical-bf16-operator/operator.json` (`all_passed:true`, per-component `abs_budget`), plus many `*-operator` dirs. | These are canonical-stack and per-operator reports, not one default-stack operator row. They have no `guards_intact` field mapping and no single hashable producer. | Pick the operator case, rerun for example `xtask specialize prefill-residual-norm-check --ptx <ptx> --device 0 --output operator.json` (GPU). Map `all_passed` to `within_bound`. A `guards_intact` source still has to be defined. |
| state / bf16 / default / `unbound-state` | `fold-state-observations.json` (`qualification_passed:false`, a first mismatch also occurs in full acceptance). `context-vmm-state.md`. | The only state artifact is a diagnostic with a mismatch. There are no `boundaries_expected/observed` counts. A true row cannot be produced from it. | Needs a passing state-equality run with boundary counts, such as the paged fork/rollback proof (`paged-target-fork-proof/`). That evidence has to be converted into `State{equal, boundaries_expected, boundaries_observed}`. |
| memcheck / synccheck / racecheck, all bf16 / default / `unbound-*` | `batched-combined-stack-racecheck/summary.json` (all four ids `unrun`, `all_passed:false`). `model-racecheck-keepalive/`, `racecheck-norm-bounded/` hold a single operator racecheck. Compute-sanitizer 2026.3.0.0 is installed. | No completed model-stack memcheck or synccheck exists. Racecheck exists only for single operators. Each row needs `errors` and `completion_summary`. | On GPU (parent queues): `compute-sanitizer --tool {memcheck,synccheck,racecheck} --error-exitcode 3 xtask specialize <case> ...`, as in `run-racecheck-row.sh` or `run-combined-stack-racecheck-batch.sh`. Parse the "ERROR SUMMARY: 0 errors" line into `Sanitizer{errors:0, completion_summary:true}`. |

For the six `unbound-*` rows, the manifest key names are placeholders. Either produce evidence matching them, or change the keys before freezing the manifest. If the key names change, the manifest sha in `parity-manifest.md` changes too.

## 8. Remaining quality incompletes

18 total: 10 FP8 8192 NLL (pending run) and 8 with no producer (section 7). All other incompletes are the 385 GPU timing items that no producer has run yet.
