# Resumed parity work, 2026-11-02

## How to resume (written 2026-11-06, work paused by the user)

The user paused all work after the racecheck pilot v3 stage. When the pause
was written, only pilot v3 and its armed dedupe/admission check were running.
Nothing else was queued. Everything below this section is the 2026-11-02 state
and is historical.

The objective is still C1-C4 (see "Remaining acceptance" at the end). None of
the four is complete. C3 cannot pass before C2, because `verify-techniques.sh`
binds every technique report to the final C2 parity report.

### First checks on resume

1. **Pilot v3 passed** (finished after this section was first written), so the
   collector stack is proven on real data.
   - Root: `$E/coherent-race-family-pilot-bf16-off-polaris-20261106-v3`, status
     `0/0/0`, 4092 s.
   - All three families had 0 racecheck hazards: the heavy whole-kernel family,
     the windowed `fp8_gemm_tail_partial_producer:549:74` and the light
     `gdn_fold_batched_fma`.
   - The light family's coverage memcheck hit the known memcheck-only drift.
     families-v5 admitted it through the drift waiver and wrote
     `gdn_fold_batched_fma.coverage.memcheck-drift.json`.
2. **Deduplication is proven admissible.** The dedupe check hard-linked 6950
   chunks in that root, cutting it from 4.0 GB to 0.94 GB on disk.
   `SHA256SUMS` verified both before and after. The v9
   `fresh_family_inventory.inventory` result was byte-identical before and
   after (sha256 `6e91804d...`).
3. Confirm GPU0 is idle. It was idle at pause, with the lock free and no
   processes of this work running. `/tmp/mesh-specialize-gpu0.lock` must be free and
   `nvidia-smi` must show no compute apps.
4. Look for leftover long-running waiters
   (`ps -eo pid,etimes,args | grep -E 'until \[|while \[|sleep 30'`). Several
   orphaned watch loops from earlier sessions had to be cleaned up. Stop only
   processes you can prove are this work's own.

### Repo cleanup (pinned, nothing moved)

A cleanup subagent was cancelled at 17:16 on 2026-11-06 while still in its
inventory phase. It moved nothing: no `MANIFEST.tsv`, no quarantined items,
and `git status` was unchanged. Its candidate lists are in
`/Users/ndizazzo/dev/repo-cleanup-quarantine-20261106/_analysis/`. That folder
is outside the repo, holds 5.3 MB of path lists and contains no evidence.

### Where things are

All Carrack paths are under `RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`:

| What | Path |
| --- | --- |
| Scratch root | `R=$RT/tmp/ulw-resume-20261102.sg9xp3` |
| Evidence roots | `E=$RT/evidence` |
| GPU lock | `/tmp/mesh-specialize-gpu0.lock` |

Pinned inputs:

| Input | Path | SHA-256 prefix |
| --- | --- | --- |
| Current product xtask | `$R/coherent-coefficient-build-v1/product/xtask` | `e637d1d8` |
| Current product PTX | `$R/coherent-coefficient-ptx-closure-build-v3/probes.ptx` | `90182bee` |
| Model | `/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer` | `74d2c571` |
| Replay tool | `$R/replay-tool-v10/xtask` | |
| Runner overlay | `$R/inputs/qualification-coherent-runner-v9` | trust file `$R/inputs/coherent-current-v9-executable-trust-20261106-r2.sha256` |

The v9 runner overlay is a byte copy of v8 with four validator files fixed.
Use it as `RUNNER_E`.

Durable findings (committed, read these first):

- `KNOWLEDGE/findings/racecheck-trace-collection-20261106.md`: collector and
  validator defects, the four trace roots, and the v9 overlay.
- `KNOWLEDGE/findings/optin-seven-pair-ab-20261106.md`: split-loop, warp-query
  and t64r64 A/B.
- `KNOWLEDGE/findings/cold-ttft-and-family-pilot-20261106.md`: cold TTFT, the
  filtered-dump defect, and state-chunk deduplication.
- `KNOWLEDGE/findings/memcheck-state-drift-20261031.md`: the user decision
  behind the memcheck drift waiver.

The working scripts live in `.omo/notes/`, which is gitignored and so not in
the repo. Each Carrack copy is pinned by hash in its manifest.

- **Collectors and admission tools:**
  - `racecheck-default-policy-collect-v4.sh`: the trace collector.
  - `racecheck-default-policy-families-v5.sh`: the family collector, whose
    coverage contract understands windowed dumps. Its 35-test suite is
    `test-racecheck-default-policy-families-v5.py`.
  - `native-command-supervisor-retire.py`
  - `racecheck-request-builder.py`
  - `family-chunk-dedupe.py`
- **Review packages:** `race-review-{bf16,fp8}-{off,auto}-20261106/review/`
  hold the family lists, alignments, judgment documents and summaries for each
  partition.
- **C2 candidate:**
  - `nvfp4-r128-fragment-prefetch.apply_patch` and its review note.
  - `prefetch-seven-pair-ab.sh` and `prefetch-sanitizers.sh`.
  - `nvfp4-short-down-pipeline-analysis-20261106.md`
- **Inventories:** `full406-readiness-inventory.md`,
  `c2-c3-remaining-gap-inventory.md` and
  `cold-ttft-session-init-analysis-20261106.md`.

The session notepad (outside the repo, under `/var/folders/...`) holds the
full running log. If it is gone, the committed findings above are the record.

### Open work, in order

**C1, stack racecheck rows.** The partition reviews are done and their
`config`/`manifest` sidecars exist in `$R/inputs/racecheck-sidecars-v1`.

1. **Restage the inputs first.** `$R/inputs/coherent-current-racecheck-families-full-v1`
   was staged with families-v4 (`db6c2cdc`) before v5 existed. Before
   launching, restage it with families-v5 (`e4a2ebc5`) and rebuild the four
   `family-inputs-<partition>.sha256` manifests.
2. **Run the family collections.** Run one per partition, serially, adapting
   `/tmp/race-family-pilot-v3.sh`.
   - Families per partition: bf16/off 114, bf16/auto 140, fp8/off 130,
     fp8/auto 175.
   - The calibrated estimate is about 146 GPU-hours in total. Every family is
     under the 7200 s command limit.
3. **Deduplicate after each partition.** Run `family-chunk-dedupe.py ROOT`.
   Without it, each partition needs about 137 GB, against about 60 GB free on
   `/home`. Hard-linked chunks were proven admissible on a real receipt.
4. **Admit each partition.** Run the request builder's `families`, `review` and
   `request` steps, then `fresh_admission.py`, then pin the
   `FRESH_RACECHECK_REQUEST_*` variables.
5. **Run the full 406** through `run-qualification.sh` with `RUNNER_E` set to
   the v9 overlay.

The six reference quality windows are already authenticated in
`$E/reference-isolated-quality-polaris-20261102-v1`; use that root as
`NINFER_QUALITY_ROOT`.

**C2, performance.**

- **Cold TTFT:** still about 1.06-1.09x behind NInfer, and the remaining gap is
  prefill compute, not session setup.
- **NVFP4 prefetch candidate:** the opt-in short-prompt candidate
  (`MESH_SPECIALIZE_NVFP4_SMALL_R128_PREFETCH`) passed every Linux gate
  (`$R/prefetch-gates-v1`: xtask `f6feaed5`, PTX `c0ec3464`, 102 registers,
  0 spill). Its A/B was cancelled before it started. Run
  `prefetch-seven-pair-ab.sh` with `XTASK_SHA` and `PTX_SHA` set, then
  `prefetch-sanitizers.sh`, before any promotion.
- **Opt-ins:** split-loop and warp-query are small, consistent wins. t64r64
  showed no gain.

**C3.** Needs the final C2 bundle plus 15 two-sided runtime harnesses. Most of
the NInfer-side harnesses do not exist yet. The inventory worker was stopped
before it wrote anything.

**C4.** Final builds, lints, sanitizers, cleanup inventory, report and atomic
commits.

### Rules that still apply

- Create a new `-vN` evidence root for every attempt. Never overwrite or delete
  failed or interrupted evidence.
- Run GPU, Cargo and SSH work serially under the GPU lock.
- Do not push.
- comfyui-mcp stays off, and unrelated services must stay unchanged.
- Deleting anything beyond the approved rebuildable Cargo caches needs
  explicit user approval.
- The memcheck drift waiver applies only under the recorded rule.
- Every collector change gets tests on real-shaped dumps and a pilot before a
  full run. Each of the three pilots found a real format gap.

The user explicitly resumed the original C1-C4 parity objective after checkpoint
`475bbbc14d`. The earlier instruction not to dispatch further work remains in
force: no new subagent was spawned or resumed. Parent owns the remaining work.
The paused handoff is historical; its interrupted evidence remains unchanged.

## Applied sanitizer correction

Applied `notes/sliced-sanitizer-verdict-coverage.apply_patch` to the GDN and
attention launchers. Actual verdict processes no longer use launch dumps and
must exit zero with a clean tool summary and no explicit diagnostic. Separate
memcheck inventories bind workload/dispatch/filter and require positive target
launches. Dump error accounting is admitted only as inventory; it never becomes
a clean safety verdict or proof of instrumentation by each other tool.

The parent ran the 121 fixtures against temporary patched copies before
application, then against the applied scripts through the new `--applied`
fixture option. Both passed syntax and ShellCheck. The unchanged attention
timing contract passed all 59 fixtures. These are CPU plumbing checks, not GPU
safety results. The old `attention-safety-contract-tests.sh` targets the retired
combined dump/verdict format; it is retained as historical evidence.

## New execution channels

All jobs use the existing exclusive GPU lock. New roots are under the owned
Carrack workspace `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/evidence`.

| Monitor | Work | New evidence root basename |
| --- | --- | --- |
| `mon_Y58QWG4D7CQ2GFA4` / `bash_12` | Corrected GDN safety | `gdn-separate-sanitizers-61d5e2a4f1-resume-20261102` |
| `mon_JR31F9E4NQXV3RRA` / `bash_13` | Actual NInfer token observation | `reference-token-observation-resume-20261102` |
| `mon_FC6PWTM8WBK2DRXA` / `bash_14` | Default ordinary/speculative identity | `default-identity-2047-d712-resume-20261102` |

## First native results

Token observation completed with exit 0, unchanged input checksums, and zero
service/container postcheck status. All four actual vectors match 12,288 frozen
IDs each. `observation.json` SHA-256 is
`d31c8b63c56b170c21bc163dcf819d79f46d091f19898ea4852648d586f2f239`.
This is an observer result, not a completed scoring run.

The default d712 BF16 eager 2047/depth4 native case exits 1 at ordinary versus
speculative output index 14. Same-state serial/batched verify IDs agree, while
accepted-prefix GDN history differs from round 0. Do not waive this C1 failure.
Three bounded existing-selector isolation cases are queued under
`mon_K8X6PGYMXSEGEAC3` / `bash_24`: separate-gdn, verify-gdn-off, fiverow-off.

The first separated GDN memcheck verdict was clean but its route parser used
the wrong report root. Actual counters are nested beneath
`execution.stream_forward.fp8_prefill_sliced`; its native report has 192 target
dispatches. The producer validator and fixtures now use this real schema and
reject the former misplaced path. Applied sanitizer fixtures (121) and GDN
producer/timing fixtures pass; fixture LSP errors were corrected without
suppressions. A new run under `mon_HAZCK0W4JMFZSFWT` / `bash_20` passes nine-row
memcheck and synccheck with 192 inventory target launches; racecheck is pending.
Retain the first rejected attempt unchanged. No safety result covers other
rows until those verdicts complete.

Nine-row GDN racecheck also reports zero hazards/errors/warnings. Whole-report
inventory equality then rejected unrelated graph capture and decode enqueue
counts, not the sliced-K target route. Target-specific binding now retains
strict selectors/prompt/capacity/output/executable/PTX/device equality, with 125
passing fixtures. Fresh run `mon_WYXT4C0E1EWN13CP` / `bash_36` uses
`inputs/sanitizers-target-binding-20261102` and
`evidence/gdn-target-binding-sanitizers-61d5e2a4f1-20261102`.
The already active attention safety script is not modified in place; retain its
results and replace it through a fresh root if its overbroad join rejects.

The separate-gdn identity control passes the one native 2047/depth4 case but
still records small diagnostic accepted-state differences. This is a narrowing
observation, not a default promotion or full canonical-state proof.
Its ordinary output also changes to the former speculative vector at index 14;
do not call this an exact repair of the default ordinary target.

GDN timing (42 alternating pairs) followed by 24 producer-transition runs is
queued under `mon_5XJ7NE3RB3TWC0NV` / `bash_42`, with fresh roots
`evidence/gdn-paired-timing-resume-20261102` and
`evidence/gdn-producer-transitions-resume-20261102`. Safety remains an independent
gate; queued or completed timing alone cannot promote the candidate.

The frozen/candidate QK operator check is resumed in operator-only mode under
`mon_26EX7Q2VWCKYHMBV` / `bash_50`, root
`evidence/qk-operator-only-resume-20261102`. The validated v4 host and isolated
candidate PTX checksums verify. The new mode runs the complete 168-case
dual-module exactness oracle and default single-module sanity only; sanitizer
and model-performance acceptance remain unrun. This avoids spending on later
gates before exactness is established. The full-mode coverage parser now
separates dump accounting from clean verdicts, retaining explicit-diagnostic
rejection. The kernel candidate remains unapplied.
The parent exercised the full-mode inventory parser with eight CPU cases:
clean and dump-counted inventories pass; wrong status/counts, explicit invalid
access, missing producers, and unexpected producers reject. The parser's
per-module instrumentation flag stays false. The fixture initially selected
the earlier artifact-hash Python block; selecting the final coverage block
fixed the test harness, and all eight cases then passed. This is parser
validation only, not a device safety result.

Fresh pinned reference scoring is queued under `mon_B7G77N6GX673MX74` /
`bash_57`, root `evidence/reference-quality-resume-20261102`. It records original
commands, process statuses, source/build inputs and device evidence for all six
KV/window combinations, with no scorer rebuild. The proven corpus token-vector
observation remains separate; no completed scoring or NLL export is implied.

The original attention safety stage holds the GPU lock across its whole matrix.
That delayed the already queued identity diagnostics. A boundary watch
`mon_X6FQY7MCCXYHNGPX` / `bash_64` waits for the complete fused-off row10
racecheck route receipt, then stops only old wrapper PIDs 3212753/3212754 and
their children. Preserve the completed row9/row10 branches; any newly started
next case remains interrupted and unqualified. The old timing chain is not
expected to continue after this intentional stop.

The runner now supports explicit `SAFETY_CASE=fused:rows:tool` for bounded
paired checks, without changing the default full-matrix path. Invalid tuples
and non-memcheck boundary smoke cases reject. Actual selected case is recorded
in invocation.txt and the completion line. Applied sanitizer fixtures (125)
and unchanged timing fixtures (59) pass. One fused-on row9 memcheck is queued
under `mon_7Z6SX5DANR2DK1TX` / `bash_67`, root
`evidence/attention-safety-on-r9-memcheck-bounded-20261102`. Remaining safety
cases still need individual receipts and a complete union; no gate is dropped.
The boundary watch completed: fused-off row10 racecheck passed, all six row10
verdict exits were checked zero, and its three inventories each show 288 target
launches per arm. Old PIDs 3212753/3212754 are absent. The verify-gdn-off native
diagnostic now holds the GPU lock; queued bounded jobs remain serialized.

No job is passed until its retained result and exit are reviewed. No frozen
bundle or source archive was modified. The interrupted matrix remains at 16
finished process receipts and cannot be overwritten or represented as complete.
Attention NLL 9/10/11 remains complete in its bounded scope; its default stays
off until safety and timing pass. The QK kernel candidate remains unapplied.

## Remaining acceptance

Small-row safety/performance, the complete fresh 35-cell matrix, current-stack
racecheck coverage, all 406 qualification rows, technique coverage, final
regression/evidence packing, approved cleanup, and service restoration remain
open. Do not recreate original receipt metadata or waive token identity to
complete an exporter. Reuse only authentic retained evidence for the same frozen
configuration. The previous `.omo/PAUSED-HANDOFF-20261102.md` records exclusions,
historical console-print findings, and checkpoint-artifact whitespace limits.
