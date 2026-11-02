# Offline gate receipt

Source HEAD: f001625a15851426fe10176d58c9947f4cede576, plus the combined
mtpops.patch (including vattn dependency). CPU-only Carrack archive.

The final resource-repair gate process returned exit 0 and emitted PASS for fmt,
test, check, clippy, build and ptx. Library test result: 1831 passed,
0 failed, 1 ignored (10.11 seconds). The same monitored process emitted
MTPOPS_PTXAS_PASS after checking all five retained entries have zero stack,
zero spill stores and zero spill loads. `candidate-resources.txt` retains
that check. The empty fmt and ptx-export logs mean no diagnostics.
Full nonempty logs and artifact hashes are adjacent. No GPU gate was run.

Pristine HEAD `git apply --check ../mtpops.patch` and `bash -n` on all
three scripts returned exit 0. No git index operation or commit occurred.

Rejected initial and compact-loop FP8 resources remain in `initial/` and
`compact-attempt/`. FP8 candidate device entries, dispatch and check wrapper
were withdrawn. The parent runner now executes 42 model runs: norms in
both KV modes, BF16 attention only. No candidate is promoted.
