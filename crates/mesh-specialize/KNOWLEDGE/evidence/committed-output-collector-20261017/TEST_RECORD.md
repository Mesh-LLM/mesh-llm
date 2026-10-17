# Pre-implementation test record

Read before collector implementation on 2026-10-17 at supplied HEAD ef160ec19:

- `src/kernels/committed_output_timing.rs` tests empty, singleton,
  simultaneous, grouped, empty-group, stable endpoint, and plain commits.
- `src/kernels/cuda/stream_forward/speculation/accounting.rs` tests retained
  stop tokens and pending EOS, including one retained output and zero wall.
- `src/kernels/cuda/resident_model_bench/speculation.rs` tests serialization
  of the new timing contract alongside historical fields.
- `../matched-runner-20261017/test_contract.py` checks actual top-level
  `request_body`, missing/changed bodies, prompt ID mismatch, and warmup plans.

No Cargo tests or historical runners were executed. They remain unchanged.
Read-only SSH inspected four instrumented local receipts and one NInfer trial,
its map, and its request JSONL. Additional bounded startup inspections confirmed
NInfer off uses backend `none`, window 0, and MTP4 uses backend `mtp`, window 4.

New regressions will exercise realistic compact plain/MTP1/MTP4/EOS and NInfer
receipts, mutate each admitted binding and timing field, reject duplicate JSON
keys and nonfinite numbers, and invoke the CLI for success and invalid paths.
These fixtures are test data, not measurements. Real archive replay is separate QA.

## Admission repair regressions

Before the four fixes, the unchanged suite passed all 18 tests on Homebrew
Python 3.15.0. The plain fixture incorrectly included a nested mode. Read-only
archive inspection found 14 successful top-level `off` reports, all 14 missing
`execution.speculation_mode`. The fixture now reproduces that omission.

With the corrected fixture and new `test_admission.py`, before production edits,
full discovery ran 30 tests and exited 1 with 9 failures and 5 errors. Subtests
exposed plain omission rejection, pinned FP8 name rejection and false admission
of the unrecognized `fp8` alias, optional float conversion rejection and false
admission of unconverted decimals, and acceptance of late output or contradictory
finishes. Existing plain admission and CLI success tests also failed on the
corrected fixture. No existing tests were removed or weakened.

New tests stay in a separate module to keep `test_collector.py` below 250 pure
LOC. They cover required MTP nested modes, exact storage names/mismatches,
binary32 matches and neighboring-value mismatches, bool/nonfinite/range rejection,
integer top-k, pinned finish-before-usage ordering, and late-output/finish checks.
An additional compatibility case permits a matching finish-only record after
timing, without imposing a new fixed finish/usage position.

At the repair-test checkpoint, archive replay and independent review were still
pending. That historical checkpoint is now superseded by the
[completed real-archive QA](../committed-output-collector-qa-20261017/README.md):
52/52 ours and 245/245 NInfer passed, with 297 independent checks, 52 rejected
controls, two rejected probes, and ten rejected mutations. All 31 tests passed
remotely on Python 3.14.7 and again locally on Homebrew Python 3.15.0 during
evidence integration. Exact local commands/output and implementation hashes are
retained in the sibling QA record. The parent reports narrow admission-delta
APPROVE in session `ses_eb6f42a3cffekY9htoIFScOM4U`.
These regressions and replay do not qualify comparisons, TTFT, full-request
metrics, or warmup policy. No Python LSP or Python 3.10 run is claimed.
