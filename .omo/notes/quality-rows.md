# The 8 missing quality rows of the final parity ROOT (2026-10-30)

ROOT `/data/parity4-evidence-20261025/final-parity-42800f6278` has 60 NLL rows, and 8 required non-NLL keys have no row. Because of those 8 keys, `parity-run` can only end `INCOMPLETE` (`quality.rs:111-115`).

This note adds a producer, a merge step and a CPU dry run for those rows. Nothing in the real ROOT was changed. No GPU work ran: the GPU lock mtime stayed at `1793397742` across every run.

| File | Role |
|---|---|
| `quality-rows-run.sh` | GPU producer. Parent queues it. Takes a blocking `flock` on `/tmp/mesh-specialize-gpu0.lock` with no `-w`. Requires `EVIDENCE_ROOT`. Arguments are `BUNDLE ROOT`. `PRECHECK_ONLY=1` writes every command and runs nothing. |
| `quality-rows-build.py` | Turns the raw artifacts into rows using the exact `QualityRow` schema (`model.rs:271-282`). The producer calls it at the end. |
| `quality-rows-merge.sh` | Appends the rows to `ROOT/quality.json`, regenerates `quality-provenance.json` and `INPUTS.sha256`, then runs the CPU `parity-gate`. |
| `quality-rows-dryrun.sh` | CPU dry run plus adversarial cases, all in a scratch directory. |
| `quality-rows/` | Local copies of the dry-run and precheck outputs, the planned command lines, and the QA matrix. |

Copies of all four scripts are in `RT/inputs/`.

## Row format and what the collector checks

- **Row fields:** `{schema:"ninfer-parity-v2", key, receipt_id, source_sha256, raw_output_sha256, exit_code, completed, dispatch_count, evidence}`.
- **`evidence` tag:** serde uses the variant name as the tag (`model.rs:230`). All three sanitizer kinds therefore use `"kind":"sanitizer"`, not the tool name. The first dry run failed on exactly this (`unknown variant memcheck`), and the builder now maps it.
- **`source_sha256`:** the manifest's ours `source_tree_sha256` (`quality.rs:62-67`).
- **`raw_output_sha256`:** the sha of a per-row evidence file `EVIDENCE_ROOT/rows/<receipt_id>.json`. That file lists the sha of every raw artifact, the per-process exit codes, and the bundle identity. The merge step re-hashes it.
- **Bundle check:** the builder stops if the bundle's xtask, PTX or `SOURCE_REVISION` differ from the manifest's `builds.ours`.
- **Exit codes:** `exit_code` is the first nonzero process exit. A receipt whose prompt or build does not match is recorded as exit 1, which makes the row FAIL (`quality.rs:96-101`).
- **Missing artifacts:** a missing artifact produces `completed:false`, which the gate scores INCOMPLETE. The merge step refuses such a row.
- **`speculative_identity`:** the manifest declares `quality` (`final-parity-gen.sh` inherits it, `matched-runner-contract.md:12-25`). Generation therefore does not require MTP IDs to equal the control (`quality.rs:182-184`). It still requires 256 IDs, no runaway special tokens, and no novel repeated 8-gram.

## Binding decisions

The case names stay `unbound-*` / `256-token-continuation`.

The collector would accept a rename. The key is compared verbatim against `manifest.required_quality` (`quality.rs:59`), and `validate_required` (`quality.rs:5-41`) checks only kinds and NLL domains, never case strings. A rename, however, means editing the inherited manifest in `final-parity-gen.sh` and regenerating `manifest.json` (a new manifest sha) and therefore the whole ROOT.

Keeping the names leaves `manifest.json` and `commands.json` byte-identical. The concrete scenario is recorded in each row's evidence file (`scenario`) and in `quality-provenance.json.produced_rows_20261030`. If you prefer descriptive names, change the jq in `final-parity-gen.sh`, regenerate the ROOT, and the builder picks the names up from the manifest. No other code changes.

| Key | Scenario bound | Why (file:line) | Existing producer? |
|---|---|---|---|
| generation bf16 / fp8, mtp4, `256-token-continuation` | Same frozen matrix commands as the parity run (`commands.json` pair-0 jobs, same env vector), but `--output` points under `EVIDENCE_ROOT/gen`. `{kv}-mtp4` is the candidate and `{kv}-off` (plain MTP0) is the control. Row IDs come from the 512-token cell. The 106-token cell is checked with the same flags and must also emit 256 outputs. Flags: any 8-gram repeated 3x in a row that the control lacks (`loop8`), and 8 consecutive IDs ≥ 248044 (`runaway`). `dispatch_count` is the MTP4 rounds. | The 8-gram and special-token predicates are copied from `run-qualification.sh:452-457` and `quality-gates.md:78-85`. The prompts are the same story-128 / pg19-512 IDs as the gate's generation procedure; I checked that the cell prompts equal `inputs/story-128.txt` and `pg19-512.txt`. The rows must exist before the run, because `parity-run` archives `quality.json` at start (`execute.rs:141`). | No row producer existed. `generation-quality-checkpoint.json` is on/off for an older stack and has no flags (`quality-json.md:99`). |
| task bf16 `unbound-task` | Exact-match first answer token on the 4 pinned short chat fixtures (`inputs/short-eos-fixtures`): "OK"→3793, "4"→19, "Earth"→42373, "Yes"→9175. The IDs are looked up in the pinned tokenizer (sha `0997f410…` = manifest `tokenizer_sha256`). Control is ours bf16 plain, candidate is ours bf16 MTP4, both `qwen-model-bench` with 16 outputs. Reference is the pinned NInfer adapter (bf16, plain, `--sequence`). An arm counts as correct only if all 4 items are correct. | **Gap: no task or accuracy set exists in the repo** (`quality-gates.md:87-90`, `quality-json.md:100`). NInfer's `eval/` (EvalScope AIME/GPQA/BFCL) needs a served OpenAI endpoint, which our engine does not expose. This is a 4-item smoke task. It is not a capability eval. The gate needs `!control_correct \|\| candidate_correct` and `candidate ≥ reference` (`quality.rs:186-198`, `116-120`). | None. |
| operator bf16 `unbound-operator` | The independent operator-check suite on the final bundle, 28 checks: the 22 in `run-qualification.sh:5-14 operators()`, plus the checks that qualified promoted defaults (`verify-attention-mma`, `fp8-prefill-mainloop`, `prefill-fused-quant`, `native-mtp-q8-fc-mma`, `mtp-ops`, `fp8-swiglu-tma`). `within_bound` is true when every report has `all_passed`. `guards_intact` is true when no guard-like boolean (`guard*`, `*intact`, `*untouched`, `*unchanged`) is false anywhere and at least one exists. | All 28 subcommands exist in `42800f6278:tools/xtask/src/specialize.rs` (checked by grep). The guard field names were checked against real reports (`guards`, `guards_intact`, `guard_intact`, `workspace_untouched`, `inputs_unchanged`, `omitted_plane_untouched`). | Yes, per check (`run-qualification.sh run_operator`). No row exporter. |
| state bf16 `unbound-state` | `qwen-prefill-boundary-check`, default target (`CANONICAL_TARGET=off`), BF16, graphs auto, depth 4, 16 outputs. Cases are `fresh` and `retained_fused` × 2047/2048/2049, which covers the target-only state and draft append/initialize at the chunk boundary. `boundaries_expected` is Σ 2·(chunks+1) = 28, covering run and skip. `observed` counts receipts whose index, first row, rows and target frontier match, plus the `draft_initialized` receipt at past = prompt length. `equal` means the harness passed, and an independent comparison of run vs skip finds identical target, draft, hidden, logits, terminal token and final target/draft state hashes. | The harness definition is `compare.rs:349-480` and `551-603`. The boundaries are the ones the task names. | Harness yes (`run-qualification.sh boundary_cases`). No row exporter. |
| memcheck / synccheck / racecheck bf16 `unbound-*` | `compute-sanitizer --tool T --error-exitcode 3` on the 2049-token fresh depth-4 BF16 graphs-auto boundary case. This is the case used by `run-qualification.sh:465-469 stack_safety`, `vattnfix-run.sh` and `pdlv-run.sh`. Racecheck is filtered with `--kernel-name kns=…`: 22 verify/draft entry prefixes, a superset of `pdlv-run.sh:34-39`, plus `native_mtp_`/`mtp_` and the GDN verify/record entries. It excludes the prefill GEMMs, because whole-model racecheck was OOM-killed at 48G (notepad 04:45, and 06:42 with `fp8_a8_`). `errors` is the largest error/hazard/warning summary in the log. `completion_summary` requires the tool's summary line and a passing case. | The parsing rule follows `run-qualification.sh:202-214`. | Yes, scripts. No row exporter. |

**Waiver for the state and sanitizer rows.** On the default stack, the boundary harness also requires ordinary == speculative IDs (`compare.rs:586-593`). The default target already fails that at 2047 (`canonical-target-boundary-identity.json` default_stack; `qualification-runner-contract.md` "2047-row depth variants at output index 14").

The manifest's `quality` mode waives exactly this equality. So when a case's **only** harness error is `ordinary/speculative continuation mismatch`, the builder still counts it, and the process exit 1 caused by it is not counted as a failure. Any other harness error fails the row.

The cost of the waiver: for such a case the harness returns before `validate_rounds` and its final-state checks. The builder's own run-vs-skip comparison still covers the final target/draft state hashes, but the per-round cursor trace is not re-validated.

## Merge step

`bash quality-rows-merge.sh ROOT EVIDENCE_ROOT [XTASK]`, CPU only.

It refuses in these cases:
- `ROOT/parity.json` or `parity-run/` exists;
- the rows were already merged;
- the row keys differ from `quality-provenance.json.unproduced_required_keys`;
- a row is unfinished;
- a row evidence file's sha changed.

What it writes:
- It keeps `quality.json.pre-qrows` and `quality-provenance.json.pre-qrows`.
- It writes `quality.json` with 68 rows.
- In the provenance it empties `unproduced_required_keys` and adds `produced_rows_20261030`: the evidence root, producer and builder paths, the `inputs.sha256` sha, the rows sha, and each row's evidence file and sha.
- It rewrites `INPUTS.sha256`.

With `XTASK` set, it also runs the CPU `parity-gate` and requires 0 quality failures and 0 missing quality rows (`QUALITY_GATE_COMPLETE`).

## CPU dry run (Carrack, scratch only)

`bash RT/inputs/quality-rows-dryrun.sh RT/tmp/qrows-dryrun-4`, exit 0. Log: `quality-rows/dryrun-4.out`.

The dry run builds rows from placeholder evidence, merges them into a scratch copy of ROOT, and runs the real xtask `parity-gate` from the final bundle.

Placeholder evidence:
- **gen/task:** fabricated receipts.
- **operator:** 8 real older-bundle reports.
- **state:** 6 real boundary receipts from `qualification-core-head-fb5ae9ecbc` (canonical target).
- **sanitizers:** the real `vattnfix3-20261030` san-auto receipts and logs.

```
baseline (real ROOT): verdict=INCOMPLETE quality_incomplete=[8 x "missing quality row ..."]
MERGED rows=68 (nll=60, produced=8)
GATE verdict=INCOMPLETE failures=0 incomplete=385 quality_failures=0 quality_incomplete=0
QUALITY_GATE_COMPLETE
remaining incomplete = 245 missing pair N + 35 insufficient pairs + 3x35 missing metric pairs (GPU parity run)
ROOT_UNCHANGED
```

Adversarial cases, all rejected or scored as expected (`ADV_PASS`, 19/19):
- Generation:
  - novel 8-gram loop → FAIL;
  - runaway specials → FAIL;
  - 255 IDs → FAIL;
  - wrong PTX in receipt → FAIL (exit);
  - missing receipt → merge refuses.
- Task: wrong candidate answer → FAIL.
- Operator: `all_passed:false` → FAIL; a false guard → FAIL.
- State:
  - one state hash differs → FAIL;
  - a boundary receipt dropped → INCOMPLETE;
  - identity-only harness error → still complete (waiver works);
  - a different harness error on memcheck → INCOMPLETE.
- Sanitizers:
  - racecheck with 2 hazards → FAIL;
  - summary line removed → INCOMPLETE;
  - sanitizer exit 3 → FAIL.
- Merge:
  - second merge → refused;
  - merge after run → refused;
  - tampered evidence → refused;
  - unfinished row → refused.

The producer's own CPU precheck passes: `PRECHECK_ONLY=1 … quality-rows-run.sh` → `QUALITY_ROWS_PRECHECK_PASS`. It plans 49 commands; see `quality-rows/precheck-2-commands.txt`. A second invocation on an existing `EVIDENCE_ROOT` exits 2.

## Running it (parent)

`parity-run` archives `quality.json` when it starts, so the rows must be merged **before** `final-parity-run.sh` launches. `flock` is not FIFO, so chain the steps in one unit instead of queueing them as separate units:

```
systemd-run --user --unit=parity-qrows --working-directory=$RT -p MemoryMax=48G -p MemorySwapMax=8G /usr/bin/bash -c \
 "EVIDENCE_ROOT=/data/parity4-evidence-20261025/quality-rows-42800f6278 bash inputs/quality-rows-run.sh \
    $RT/final-bundle-42800f6278 /data/parity4-evidence-20261025/final-parity-42800f6278 > tmp/quality-rows.out 2>&1 && \
  bash inputs/quality-rows-merge.sh /data/parity4-evidence-20261025/final-parity-42800f6278 \
    /data/parity4-evidence-20261025/quality-rows-42800f6278 $RT/final-bundle-42800f6278/xtask >> tmp/quality-rows.out 2>&1"
```

Then queue `final-parity-run.sh`. After the merge, the hash table in `final-parity-prep.md` for `quality.json` and `quality-provenance.json` is stale; `INPUTS.sha256` is regenerated.

If the bundle is rebuilt after further promotions, regenerate the ROOT first. Then pass the new `BUNDLE` and `ROOT`; the builder refuses a bundle that differs from the manifest.

**Expected GPU runtime: about 1-1.5 h (range 45 min-2.5 h).** This is an estimate; the script has never run on the GPU.

| Step | Estimate | Basis |
|---|---|---|
| 8 generation jobs | about 8 min | about 64 s each, from fiverow `harness_elapsed_seconds` 65/64 s |
| 9 task processes | about 7 min | |
| 28 operator checks | 15-60 min | about 1 min each, from qualification-rest2 log spacing |
| 6 state cases in one process | about 5-10 min | core qualification bf16/auto ran about 45 s/case including 32767 |
| Sanitizers | 10-40 min | vattnfix3 took about 1.5 / 3 / 2 min with a narrower racecheck filter; this filter is broader |

Disk: the state and sanitizer runs store state-byte sidecars, about 0.5-0.6 GB per 2049 case (vattnfix3 memcheck dir 601 MB). Expect about 5 GB in total. `/data` had 101 GB free.

## Open risks

1. **Task row:** the 4-item set is my binding, not an established eval. If NInfer gets an item right and our candidate does not, the row fails (`candidate ≥ reference`). The other 3 fixtures' answers were never observed; only "ok"→3793 was seen, on the canonical bf16 stack. If you want a real task set, it has to be built.
2. **Operator row:** it is all-or-nothing over 28 checks. `fp8-swiglu-tma-check`, the canonical-* checks and several others have no run on a HEAD-era bundle, and one failure fails the row. If that happens, check the individual report in `operator/<check>.json` before treating it as a regression.
3. **Racecheck filter:** it covers the verify/draft entries only, not the prefill GEMMs or GDN prefill (OOM). The row claims what it ran, and the filter is saved in `san/racecheck.filter`.
4. **Waiver:** the identity-only waiver in the state and sanitizer rows depends on `speculative_identity=quality`. With an `exact` manifest, remove `IDENTITY_ONLY` from the builder.
5. **Dry-run evidence:** the dry run's state, sanitizer and operator inputs come from older bundles, and its gen/task inputs are fabricated. It proves only the format and the merge/gate path. It is not quality evidence.
