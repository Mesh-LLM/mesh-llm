# Raw-request clock contract

`kernels::request_timing` owns the versioned raw-ID call-return clock. A single
monotonic origin is shared by warmup and measured requests. Entry precedes
request preparation; result return follows typed result construction and
precedes JSON or memory reporting. Accepted-output groups carry actual retained
counts and caller-supplied completion witnesses. Repeated token values are
legal; duplicate publication ordinals are not.

The state machine rejects backwards timestamps, missing terminal/result events,
decreasing counts, empty nonterminal groups, and duplicate return/cleanup events
without mutating its state. Reader completion and owner release are separate
optional diagnostics. They do not imply equivalent device-completion policies
across engines or require persistent engine caches to be destroyed at return.

Deterministic tests cover ordinary/MTP grouping, output tails, EOS, failure
cleanup, delayed release, equal timestamps, nanosecond extremes, and warmup joins.
The later native engine suite passed 1,816 tests, including these timing tests
and all three pending-request ownership tests; native and cross-Linux Clippy
passed. The eight-cell raw producer/collector proof completed separately and
correctly remained incomplete without reference and peak-memory evidence.
The new speculative lifecycle diagnostics now await fresh/reused hardware
application in a shared Carrack batch. This contract alone supplies neither
reference timing equivalence nor performance qualification.
