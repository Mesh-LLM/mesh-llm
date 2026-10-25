# Registered statistics certification

The v3 Rust statistical algorithm is certified against the independent archived
Python algorithm's numeric fixtures. This certifies the reducer, not performance,
semantic receipts, missing quality evidence, or the complete parity goal.

## Actual Rust execution

Parent ran `just with-lld cargo test -p xtask
specialize::parity_contract::tests -- --nocapture` on macOS arm64: 20 passed,
zero failures. The same source then ran natively on Carrack Linux x86_64 through
`build-native.sh`: 20 passed, zero failures. Both include exact binary64 log/exp
probes, exact fraction roots, reduction and interval endpoints, CPython seed 1393
across MT twists, bootstrap indices, metric traversal and threshold neighbors.
No floating tolerance was widened. The earlier parser regression remains recorded
in `integration-progress.md` and is fixed with serde_json `float_roundtrip`.

The parent macOS command also ran 1,031 library tests successfully and a Linux
cross-check successfully. Its later Clippy failure concerned the separate warmup
function length; that was corrected by extracting the owning warmup routine, then
warning-denying cross-Linux and xtask Clippy and workspace formatting passed.
Native Carrack additionally passed 18 head-contract tests and 15 timing tests.

## Algorithm and independent oracle

`reference.py` extracts the actual archived `stats.py` functions by AST, and uses
actual CPython `math`/`statistics` to emit exact binary64 fixtures. The archived
source SHA256 is
`7ac864afef4d938be95c65d7a6553c267f3557bac189cfe216fe2447a02e5cea`.
Its arithmetic, seed, lexical cell order and 12-metric insertion order remain the
registered contract. New primary metrics use an independent RNG stream and do not
consume archived attribution draws.

Exact sums of finite binary64 logs and their squares use BigRational. fmean rounds
the sum before division; sample variance remains rational through square root.
Square-root rounding compares the exact rational with the square of adjacent
binary64 midpoints and selects the even significand at a tie. This independently
derived algorithm does not copy CPython's round-to-odd implementation.

The former two-pass standard deviation's one-ULP mismatch is retained as a
regression witness. Fixtures cover 17 reductions, 18 rational roots, 17 log/exp
probes and seven interval cases. The generator also replayed 250 seeded variance
datasets, but that derivation check is not substituted for the actual Rust runs.

This is a finite, at-most-seven-log-value benchmark contract, not an implementation
of Python's arbitrary NaN/infinity or intermediate-overflow fsum behavior. Platform
transcendental probes are exact and continue running as tests. A future platform
that disagrees must resolve the disagreement, not loosen endpoint assertions.

The source `VERIFIED` flag now permits a complete valid receipt set to reach PASS.
Missing, failed, or malformed semantic/quality/runtime receipts still prevent it.
No real benchmark matrix is supplied by these synthetic reducer tests.
