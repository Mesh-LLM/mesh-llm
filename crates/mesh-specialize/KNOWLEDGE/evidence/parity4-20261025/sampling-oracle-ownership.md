# Sampling oracle compilation ownership

The independent probability oracle belongs to engine tests and the explicit live
sampling diagnostic. Registering it in every Linux engine library exposed four
dead-code warnings in isolated increments before the live diagnostic was committed.
The same warning-denying Clippy failure reproduced on clean HEAD, independently
of the canonical operator changes.

The engine now includes the oracle only for tests. The Linux live diagnostic
includes the unchanged reference source directly in non-test builds and reuses
the engine test registration under tests. Both consumers retain the same analytic
and full-vocabulary comparisons. No warning is suppressed, no arithmetic changes,
and no oracle test is removed. Current-tree and isolated prerequisite validation
passed: 34 current-tree and 32 isolated focused sampling tests, Linux checks,
warning-denying Clippy, and workspace formatting. The isolated native library
suite passed 1,690 tests with zero failures, and native check, Clippy, and
`just specialize-tools-build` all exited zero. Its child fixture is exercised
by parent completion-failure tests. The earlier four dead-code failures are
preserved in the canonical operator checkpoints; this repair resolves their
registration cause without changing independent reference arithmetic.

The live diagnostic's direct include remains with its separate, uncommitted
integration. This atomic prerequisite changes only the engine registration and
retains every analytic oracle test.
