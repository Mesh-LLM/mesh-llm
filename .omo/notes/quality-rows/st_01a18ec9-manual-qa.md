# manualQa: quality-rows producer, merge and dry run (st_01a18ec9)

No ulw-loop plan exists (`agentToolkit.status` returned `ULW_LOOP_PLAN_MISSING`), so the evidence directory is `.omo/notes/quality-rows/`. All runs were on Carrack and CPU only. The GPU lock mtime was `1793397742` before and after every run.

Scope: this matrix certifies the CPU path (row schema, builder, merge, gate admission, refusals). The GPU scenarios themselves have not run; the parent queues them.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | The real ROOT is missing 8 quality rows | xtask `parity-gate` CLI (final bundle) | `quality-rows-dryrun.sh` step 0: `xtask specialize parity-gate --manifest <copy of ROOT>/manifest.json --samples [] --quality <copy>/quality.json` | PASS: 8 `missing quality row` | A1 |
| S2 | Builder emits 8 rows in `QualityRow` schema | python CLI | `python3 quality-rows-build.py EV MANIFEST BUNDLE TOKENIZER` | PASS: 8 rows, completed, exit 0 | A1, A3 |
| S3 | Merge, then the collector's quality validation shows 0 missing and 0 failing rows | merge CLI + xtask `parity-gate` | `quality-rows-merge.sh <scratch ROOT> EV <bundle>/xtask` | PASS: `quality_failures=0 quality_incomplete=0`, `QUALITY_GATE_COMPLETE`, 68 rows | A1, A2 |
| S4 | The real ROOT is untouched | sha256sum | `sha256sum -c root-before.sha256` and no `quality.json.pre-qrows` | PASS: `ROOT_UNCHANGED` | A1 |
| S5 | Producer CPU precheck and full command plan resolve against the final bundle, ROOT and adapter | bash CLI | `PRECHECK_ONLY=1 EVIDENCE_ROOT=RT/tmp/qrows-precheck-2 bash inputs/quality-rows-run.sh RT/final-bundle-42800f6278 ROOT` | PASS: `QUALITY_ROWS_PRECHECK_PASS`, 49 commands | A4, A5 |
| S6 | Earlier dry run (pre-fix) exposed a schema defect, since fixed | xtask `parity-gate` | dry run 2: `unknown variant memcheck`. Fixed with the `sanitizer` tag mapping and rerun as dry run 3/4 | PASS (fix verified in S3) | A7, A6 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
|---|---|---|---|---|---|
| X1 | generation | degenerate output (novel 8-gram loop) | quality threshold FAIL | PASS | A1 |
| X2 | generation | runaway special tokens | FAIL | PASS | A1 |
| X3 | generation | truncated output (255 IDs) | FAIL | PASS | A1 |
| X4 | generation | receipt from the wrong build (PTX hash) | FAIL (exit) | PASS | A1 |
| X5 | generation | missing artifact | unfinished row, merge refuses | PASS | A1 |
| X6 | task | wrong candidate answer | FAIL | PASS | A1 |
| X7 | operator | out-of-bound report | FAIL | PASS | A1 |
| X8 | operator | a guard field false | FAIL | PASS | A1 |
| X9 | state | state hash mismatch run vs skip | FAIL | PASS | A1 |
| X10 | state | missing boundary receipt | INCOMPLETE (gate) | PASS | A1 |
| X11 | state | identity-only harness error under quality mode | still complete (waiver) | PASS | A1 |
| X12 | sanitizer | a different harness error | INCOMPLETE | PASS | A1 |
| X13 | racecheck | nonzero hazard summary | FAIL | PASS | A1 |
| X14 | synccheck | missing completion summary | INCOMPLETE | PASS | A1 |
| X15 | memcheck | sanitizer exit 3 | FAIL | PASS | A1 |
| X16 | merge | double merge | refused | PASS | A1 |
| X17 | merge | ROOT already ran | refused | PASS | A1 |
| X18 | merge | tampered evidence file | refused (sha) | PASS | A1 |
| X19 | merge | unfinished row | refused | PASS | A1 |
| X20 | producer | reuse of an existing EVIDENCE_ROOT | exit 2 | PASS | A4 |
| X21 | producer | GPU lock contention or skip | not_applicable: not exercised on CPU. The script uses a blocking `flock 9` with no `-w` (verified by reading the source) | n/a | - |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | log | dry run 4: baseline, build, merge, gate, 19 adversarial cases, ROOT unchanged | `.omo/notes/quality-rows/dryrun-4.out` (Carrack `RT/tmp/qrows-dryrun-4.out`) |
| A2 | log | merge output, gate counts, provenance block | `.omo/notes/quality-rows/dryrun-4-gate-and-merge.txt` |
| A3 | json | placeholder-evidence rows (format only, NOT quality evidence) | `.omo/notes/quality-rows/dryrun-placeholder-quality-rows.json` |
| A4 | log | producer PRECHECK_ONLY output | `.omo/notes/quality-rows/precheck-2.out` |
| A5 | text | all 49 planned GPU command lines | `.omo/notes/quality-rows/precheck-2-commands.txt` |
| A6 | log | dry run 3, the run before the gate regex fix (3 adversarial cases misclassified by the harness regex, not the rows) | `.omo/notes/quality-rows/dryrun-3.out` |
| A7 | log | dry run 2 plus its gate log: `unknown variant memcheck` (schema defect found before the fix) | `.omo/notes/quality-rows/dryrun-2-schema-defect.out` |
