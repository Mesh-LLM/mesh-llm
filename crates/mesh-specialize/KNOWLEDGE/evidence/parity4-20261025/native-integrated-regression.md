# Complete native library regression

## Current integrated suites, 2026-10-26

The current owned Carrack source passed both serial suites:
`just with-lld cargo test -p mesh-specialize --lib`, with 1,810 passed and zero
failed in 10.08 seconds, and `just with-lld cargo test -p xtask`, with 192 passed
and zero failed in 4.51 seconds. The source manifest verified unchanged after
both commands. These tests ran alongside the independent GPU quality process
without acquiring a GPU context or changing its executable.

Each suite has one explicitly invoked subprocess fixture marked ignored in
the ordinary sweep: the engine's `fatal_child_entry` and xtask's
`producer_child`. Parent tests select those entries for fatal cleanup and
receipt-failure checks. No product regression was newly skipped.

Retained warnings concern the existing unused workspace dependency, missing
inherited lint declarations, redundant manifest homepage fields, and unavailable
mold linker probe. They are not suppressed or corrected by this evidence update.
The result is CPU regression coverage, not model, safety, or parity evidence.

Receipts live under the owned remote
`integrated-regression-20261026/` directory. SHA-256 bindings are:

- `source-before.sha256`, 925 Rust files: `79580507cf8adae83a0b993e7f38a801435485994cd90a409f6cff322b0f4f51`
- `engine.log`: `9932eeb3812ca42b81267fc71551d82c88bc9458856b1f2600aeb1c1a6b28cb8`
- `xtask.log`: `308fb38df955f42a79ac9df58e2edaaaadb8c7490e1b416bee40ac85254ec0ad`
- `result.json`: `9e256cab5c4cc7b1f4f1c1ee1554b21af3506e6c1f03b78781c9b818e4919940`

## Earlier integrated library checkpoint

The integrated Carrack source passed `just with-lld cargo test -p
mesh-specialize --lib`: 1,804 passed, zero failed, one ignored, in 10.14 seconds.
This includes Linux-only VMM ABI/frontier, executor, stochastic mapping, prefix,
and boundary tests that the macOS host run cannot execute.

The ignored entry is the existing `fatal_child_entry` subprocess fixture under
native MTP completion guard tests. Parent tests explicitly select that child to
verify fatal cleanup; it is not a newly skipped product regression.

The command held the serial Cargo build lock and used the owned parity4 target
and temporary roots. It did not launch inference or GPU kernels. Native test
success does not replace the pending real context, safety, quality, and
performance proof. The active GPU boundary job remained unchanged.
