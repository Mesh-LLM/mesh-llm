# Resumed parity work, 2026-11-02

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
