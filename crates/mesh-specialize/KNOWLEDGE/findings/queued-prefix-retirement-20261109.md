# Queued prefix retirement

Status: Rust diagnostic implementation completed; native execution and full
Cargo validation are unrun. No runtime defaults changed. This note covers the
resumed partial implementation, not a claim of C3 or NInfer parity.

The opt-in request-sequence field `queued_prefix_retirement` requires
`prompts[1] = prompts[0] + nonempty suffix`. P must also align with the effective
prefill chunk so the control can reuse P without changing cold chunk boundaries.
Each arm owns an isolated cache. It warms P, admits K, submits K, then enqueues B.
K owns the sole scheduler charge and executor slot. B remains a token-only Work
outside the executor; it holds no retained prefix checkpoint.

The retired arm uses K's existing split backend: submit restores P and completes
prefill, the first poll retires P and returns Pending, and the next poll decodes.
Before and after retirement, admission returns empty, executor reservation is
Busy, and B is absent from active scheduler membership. After K commits and
retires its capacity, the same B ID admits and its existing Work submits.
The control must restore exactly P and compute only the suffix. The retired arm
must restore zero tokens and compute all of B. Both generated ID vectors must
match the requested output length and have zero mismatches.

The final checks require zero scheduler charge, no executor work, closed drain,
and zero reported boundary readers. Dropping each arm's executor drops its cache.
This proves neither complete CUDA resource teardown nor physical driver lifetime
safety. K holds logical capacity; this diagnostic uses no asynchronous GPU gate.
There is no NInfer `SourceRevoked` receipt or retained-source equivalence claim.

Focused CPU coverage exercises the shared queued orchestration with the real
Scheduler, SerialExecutor, and PrefixCache, and a deterministic CPU backend.
It checks submission order, cache lookup after release, the retained waiter ID,
and final accounting. Report-checker negative cases reject missing control reuse,
warm retired reuse, incorrect computed rows, truncated output, and ID mismatches.
Request validation also covers strict suffix matching and default-off behavior.
CPU arithmetic is synthetic and supplies no model-generation evidence.

Workstation: macOS arm64; GPU, driver, model recipe, revision, clocks and PTX
identity were not measured. Git, Cargo, SSH and GPU execution were excluded by
the task. No driver lifecycle source was edited.

Targeted formatting uses `rustfmt --edition 2024 --config skip_children=true`
on the owned queued-retirement module, its tests, and public request-sequence
module. Standalone request validation can run with `rustc --edition 2024 --test`
and cached anyhow/serde/serde_json dependencies. The orchestration tests live
under the Linux CUDA module and still need the parent's Linux test slot, followed
by real BF16/FP8 model runs of both arms with aligned P, sufficient cache bytes,
and the report checks above. Until those runs pass, model identity and native
cleanup remain unverified.

Durable rule: enqueue B before retiring P, leave its original Work unsubmitted,
then require both positive control reuse and complete cold accounting after
admission. Output equality alone cannot prove that retirement changed reuse.
