# Boundary batch loader, 2026-10-26

Status: extraction implemented; command and hardware validation UNRUN. No
throughput, arithmetic-parity, or sanitizer claim. Revision was not queried
because this worker has no Git authorization. GPU, driver, clocks, and toolchain
were not measured.

## Interface and ownership

`packages::qwen3_8_27b::prefill_boundary_check::Batch::open(artifact: &Path)
-> anyhow::Result<Batch>` opens and verifies one `ModelArtifact`, validates its
inventory, and calls `schedule::text_objects`. The returned list's actual type
is `Vec<artifact::schema::Object>`. Batch has exactly those two private fields.

`Batch::run(&mut self, sidecars: &Path, ptx: &str, device: i32,
case: &BoundaryCheckRequest) -> anyhow::Result<serde_json::Value>` performs the
existing structural, device, process KV/graph/chunk, decoder-capacity, prompt-ID,
and stop-ID checks for every case. It calls the unchanged kernel loader for each
case. CUDA context, module, resident weights, native weights, recorded stream,
engines, and sessions remain local to that call. No GPU owner, tensor state, or
session crosses cases.

The existing `Request` and free `run(Request)` remain available. The wrapper
performs process admission before opening, preserving its previous admission
error precedence, then delegates through Batch open/run. Batch repeats admission
so direct batch callers receive the same per-case checks.

The CLI opens Batch once after its existing shared-process checks and creation
of the output directory and `state-bytes`. It retains the open Result so a failed
open still produces every numbered error receipt and the failing summary instead
of returning early or reopening. Per-case admission errors remain receipts;
kernel-load/execution errors still include identity and model-source reporting.
Frozen input-ID parsing, scenario binding, request serialization, case filenames,
summary schema, and the terminal failure message are unchanged.

## Retained-source guarantees

This removes repeated full startup verification and semantic selection across
cases, not transfer verification. Each case still loads weights through the
retained artifact. `NativeModelSource::copy_object` hashes canonical output
against the retained directory's expected digest on every copy. It uses the
original open descriptor. Path replacement cannot redirect a batch to a new
source. There is no pathname-keyed verification cache or descriptor reopen.

Any failed native copy, including a destination failure, permanently marks the
retained native source dirty. Later cases cannot reset that poison by reopening;
subsequent copies fail closed. The unchanged loaders must discard partial
destinations and never execute failed loads. Startup verification timing in each
native receipt now describes the same one-time batch open. Existing lazy native
MTP metadata remains inside the retained ModelArtifact under its existing copy
and poison contract.

## Expected parent validation

No tests were added. The CLI's existing small test covers frozen-ID parsing,
not batch lifetime. A publicly admitted Batch needs the full compiled Qwen
inventory; bypassing that admission for a tiny synthetic fixture would not test
the new contract. Existing native-source tests naturally cover descriptor
retention after pathname replacement, changed-source poison, destination-failure
poison, and canonical transformed hashing. Run those existing tests in the
parent's serial validation slot together with the affected crate checks.

For actual model validation, run the existing multi-case
`qwen-prefill-boundary-check` invocation with frozen IDs, matching process KV,
graph and chunk settings, retained PTX, and a new output directory. Expect one
startup source verification, fresh CUDA ownership and verified transfers per
case, unchanged request/scenario fields and verdicts, and retained numbered
receipts plus summary on failures. Compare semantic fields rather than elapsed
startup timing. Also exercise an invalid artifact and confirm every case error
and the failing summary remain on disk. Mutation/poison behavior requires the
existing source tests or a parent-owned controlled fixture; it was not exercised
with a live model by this worker.

UNRUN: Cargo checks, builds, Clippy, tests, formatting checks, PTX commands, SSH,
GPU jobs, services, and Git commands. No running scripts or queues were changed.
The patch tool automatically reported rustfmt on the package file despite the
worker issuing no formatting command. Its automatic LSP refresh timed out for
both Rust files, so it supplied no successful diagnostic result.
