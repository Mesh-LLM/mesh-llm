# Scheduler and prefix sequence diagnostics

Implemented from HEAD `3fdac5aefddd459f4218c8c178c34379c1b04e24`.
`xtask specialize qwen-request-sequence` takes an ordered prompt list, retains one
identity-bound cache, and routes requests through Scheduler and SerialExecutor.
The opt-in report includes lifecycle offsets, first-kernel CUDA event duration,
TTFT, actual reused/computed prompt counts, eviction deltas, cancellation,
capacity rejection, drain, and independent-owner prefill rotation outcomes.

Host gates passed on Carrack with nightly-2026-09-25: 1826 library tests, 13
focused xtask tests, formatting, warning-denying Clippy, reference adapter build,
and shell syntax. GPU execution is NOT RUN. Synchronous cancellation only proves
publication suppression after backend completion. In-flight retirement remains
incomplete, as do full cross-engine contract comparisons absent NInfer observers.

NInfer pin: `2c94555b8a74c3feff25df8a50b767c22961e559`. References:
`src/runtime/executor/execution_pool.h`,
`src/models/common/qwen/prefix_identity.cpp::recovery_prefix_matches`, and
`src/runtime/engine/context_cache/capture_policy.cpp::intermediate_capture`.

The reference adapter's optional `--sequence JSON` retains one Engine. The
technique reducer now records explicit incomplete checks without invented cases.
First-kernel event synchronization perturbs timing; do not present these runs as
unperturbed model throughput. A prefix match is not proof that an intermediate
checkpoint exists. Inspect actual restore counts and identity outcomes.

Parent artifacts and reproduction: `.omo/notes/sched-prefix.md`,
`.omo/notes/sched-prefix-run.sh`, `.omo/notes/sched-prefix-gate-logs/`.
Remote gate logs: `helper-schedprefix/tmp/gates-LOezNvSN` under
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`.
