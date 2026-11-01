# Full-depth speculative rejection witness

Run `bash check.sh REPORT EXPECTED_SINGLE_CASE_JSON`. Both paths are explicit.
The expected file is the one-element case array supplied to the native boundary
command. Preserve the native report and its provenance independently; this
checker does not authenticate files or rerun native validation.

The checker accepts only a `prefill-boundary-v2` report with a passing native
comparison, matching request identity, matching ordinary and speculative IDs
under both head policies, a complete output budget, no stop tokens or stop
discard, and consistent round/cursor accounting. It requires at least one
round with `proposals == depth` and `accepted < proposals`. A shortened
output-budget tail alone cannot satisfy the witness.

Sources:

- `src/kernels/prefill_boundary_check.rs` defines and serializes the request,
  continuation, round evidence, report schema, and native verdict.
- `src/kernels/cuda/stream_forward/prefill_boundary_check/execution.rs`
  captures each real round's proposal vector length and accepted prefix.
- `src/kernels/cuda/stream_forward/prefill_boundary_check/compare.rs`
  validates native identity, round counts, cursors, and stop accounting.
- `src/kernels/cuda/stream_forward/speculation/decode.rs` verifies proposals
  before applying stop truncation. `speculation/accounting.rs` defines the
  shorter tail proposal count.
- `run-qualification.sh` supplies case identity and retains full reports.

Run `bash contract-tests.sh` for synthetic admission cases. They test the
checker, not GPU execution, native numerical validation, or provenance.
This unit doesn't change the qualification inventory or replace any existing
qualification gate.
