# Matched raw-receipt execution

Every manifest must declare `speculative_identity` as `"exact"` or `"quality"`.
There is no serde default: manifests omitting the field are rejected. The
canonical stack uses `"exact"`, retaining local MTP/ordinary-target ID equality
in collection, target joins, and Generation quality evidence. The default
NInfer-style CHANGED arithmetic stack uses `"quality"`. NInfer 2c94555b itself
diverges between MTP4 and ordinary output on the frozen pg19-8k prompt, at
token 4 for BF16 and token 40 for FP8. That observation motivates the declared
quality mode; it does not qualify our stack by itself.

Quality mode drops only speculative ID equality. It still requires the ordinary
target receipt to join the same local build, prompt IDs, KV type, and pair,
and binds the copied target IDs to that receipt. Collection records
`ordinary_target_identity` with `matches` and `first_divergence_index`. The
index is zero-based, null for equality, or the shorter length for a length-only
difference. The gate checks this evidence against the actual receipt and
includes it in `speculative_identity_comparisons`. Its top-level
`speculative_identity` identifies the declared mode, including runner failures
after manifest parsing; null means no manifest mode was successfully parsed.

Generation still requires 256 outputs, no runaway special tokens, and no novel
repeated eight-gram. NLL thresholds, repeatability hashes, task accuracy, and
all other gates are unchanged. CHANGED candidates still need the established
overall NLL limit of +0.1%, determinism/repeatability, and no degeneration.
Use `.omo/notes/parity-manifest-quality.json` for the quality-mode copy; the
original frozen manifest is preserved. This contract change is CPU-tested,
not new model-quality or performance evidence.

`bash run-parity.sh ROOT` requires a new evidence root with frozen
`manifest.json`, `commands.json`, and `quality.json`. It requires absolute
`OURS_XTASK`, `PTX`, `NINFER_XTASK`, and `NINFER_SOURCE_ROOT`, plus
`EXPECTED_NINFER_HEAD=2c94555b8a74c3feff25df8a50b767c22961e559`.
The wrapper verifies binary/PTX hashes, the pinned reference checkout, the
35-cell final claim, capacity 40960, chunk size 2048, and 256 outputs. It holds
the existing GPU0 lock and checks that comfyui-mcp remains off. It never starts
or stops a service. A failed preflight writes an incomplete `parity.json`;
existing output is rejected without replacement.

The Rust `parity-bench-ours` producer runs the native model benchmark in the
same executable, then emits `raw.json`, `launch.json`, `warmup.json`, and
`measured.json`. It receives the frozen manifest, profile, input length, pair,
observed position, artifact, PTX, and new output directory. Selectors remain
explicit process environment supplied by the command plan. The importer
checks their observed report rather than manufacturing settings from the plan.

The serial `parity-run` command-plan implementation is integrated. Its
`ninfer-parity-commands-v1` plan contains `schema` and `jobs`. Every job binds
an absolute `executable`, literal `args`, explicit `env` key/value pairs, `cell`,
`side`, `pair`, observed `pair_position`, and absolute `receipt_directory` under
the new run root. Each pair is adjacent and alternates which engine runs first.
All 490 final-matrix process slots must be present exactly once. The child gets
only its explicit environment. Executable digests are checked before launch.

Both emitted receipts must match the actual child PID, serial position, process
exit, build, input IDs, cell, and timing contract. Attempt commands, stdout,
stderr, statuses, raw producer files, collector inputs, samples, and final gate
results are retained. A zero exit without valid receipts stays incomplete.
The runner saves the gate's actual FAIL or INCOMPLETE verdict before returning
nonzero. It sets `complete` only for final-engine-parity plus the existing PASS
verdict. Allocator payload peaks cannot satisfy missing device-memory evidence.

No frozen live command plan or qualified NInfer raw-token adapter exists yet. The wrapper
does not make an unavailable reference command usable, and a negative or
incomplete run cannot be reported as performance parity.

Shell syntax, ShellCheck, and deterministic preflight tests pass. All 41 current
parity-contract tests, xtask check, and warning-denying Clippy pass locally and
on Carrack. Workspace formatting passes. The one ignored `producer_child`
fixture is explicitly invoked by parent tests for actual subprocess failure
and malformed/missing-receipt evidence. No product test is skipped to pass.
This entry records runner behavior, not a model measurement or permission to
build a C++ adapter. Live successful producer-to-runner qualification is pending.

A further synthetic protocol test launches 16 real Rust child processes,
collects their checked warmup/measured receipts, joins ordinary targets, writes
all samples, and reaches the final validator. Its evidence-only claim and
missing peak measurements correctly retain an INCOMPLETE verdict. This is not
model evidence. The current host and native suites pass 42 tests, with clean
xtask check and warning-denying Clippy. The immutable release tool build passed
with all source hashes unchanged across compilation.

The importer separately checks configured `stream_max_rows` and the allocated
active `max_rows`. A 106-token prompt uses a 106-row workspace under the required
2048-row chunk ceiling. Treating the workspace extent as the configured chunk
size incorrectly rejected valid short cells. The corrected regression keeps
the 106-row active extent but rejects a changed 512-row configured ceiling.

The actual producer proof completed all eight BF16/FP8, ordinary/MTP4, and
106/8192-token cells with the immutable verified runner tool. Every measured
request emitted 16 output IDs. Parent checked every raw/launch/warmup/measured
receipt, same-process warmup linkage, exact prompt vectors, ordered clocks,
wall subtraction, and the actual ordinary-target joins. Its evidence-only gate
correctly remained INCOMPLETE with missing reference/peak observations and no
qualified comparison metrics. `live-producer-collector-proof.json` binds the
observed results. This is not the final 35-cell benchmark or a reference adapter.

NVIDIA process accounting is currently disabled on Carrack GPU0. This was a
read-only query; accounting mode was not changed. Allocator counters and
periodic device-memory samples remain distinct from a proven process/device
high-water receipt. Missing peak evidence still cannot qualify final parity.
