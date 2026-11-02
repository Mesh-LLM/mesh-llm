# Native boundary replay rejected current producer metadata

The parent attempted CPU-only native replay of all56 recovered BF16 eager
reports with the immutable v7 tool. Every attempt exited1 before comparison:
`unknown field context_state`, because replay's strict top-level schema admitted
only identity/model_source metadata while the current producer also emits
execution, interleaving, executor, scheduler, prefix, stochastic, context_vmm,
context_state and conditional chunk_head_equivalence.

The failed replay root is retained at
`RT/evidence/boundary-bf16-off-v7-native-replay-polaris-20261102-v1`.
The input report hashes, all native reports and state sidecars remain unchanged.
This is a replay-reader schema failure, not a new inference state mismatch or
a successful native replay. Original strict native/recovery results remain
separately scoped and cannot substitute for passing replay.

The narrow fix explicitly declares those producer-owned optional metadata
fields in `kernels/prefill_boundary_check/replay.rs`. It retains typed
ModelIdentity, deny_unknown_fields, recorded all_passed/error checks and the
production `compare::trials` call. Auxiliary metadata is not comparator proof.
Existing regression fixtures now include the actual producer metadata while
retaining unknown-field, aggregate-failure, state/cursor and raw snapshot
tamper/missing/writable rejection checks.

Parent reviewed producer field ownership and the complete patch, applied it,
checked Rust diagnostics (none), formatted and synced only replay.rs into the
mutable build tree. Serial Linux validation and separate replay-tool build are
active under `mon_68VCV1KM8C6RGGTW` / `bash_25`; no pass is claimed yet.
The v7 native chain and all frozen v7/v8/v9 products are unchanged. The repaired
tool must replay untouched original reports into a new output root and bind
its separate tool identity. It does not become the original inference binary.

Serial Linux validation subsequently completed0: format, check,1939 passing
library tests with0 failures and1 existing ignored, warning-denying Clippy for
mesh-specialize and xtask, and `just specialize-tools-build`. The existing mold
fallback warning remains. Separate replay tool `replay-tool-v10/xtask` SHA256:
`6baf98e708aa87a0fa20b4bb7172fb1c7ca0cdeafa9291e1ac116e24311f01a3`.
All logs are copied locally under
`/tmp/ulw-ninfer-resume-20261102.lvBlne/replay-metadata-v1-logs`.

Replay of all untouched56 reports is now active under
`mon_E4PW5W9M208PEXVS` / `bash_28`, writing a distinct fresh root
`RT/evidence/boundary-bf16-off-v7-native-replay-polaris-20261102-v2`.
The earlier failed replay root is preserved. No successful replay is claimed
until actual command exits and every returned comparator verdict are checked.

The required console gate was also rerun. It failed only on the same preserved
archival println calls at
`KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs`
lines78/266/284; no new replay-reader finding appeared. That failure remains
reported, not suppressed or edited away.

The repaired native replay completed0 for all56 recovered BF16 eager reports.
Parent independently checked every per-case exit0, every verdict's all_passed
and error fields, the production comparator name, and each input_report_sha256
against the untouched original report. The separate replay tool checksum also
rechecked. This supplies actual persisted target/draft state, boundary, hidden,
cursor and continuation replay for that partition; explicit per-round ordinary
state diagnostics remain separately enforced by the strict boundary audit.
The other three partitions still require their own replay after completion.
