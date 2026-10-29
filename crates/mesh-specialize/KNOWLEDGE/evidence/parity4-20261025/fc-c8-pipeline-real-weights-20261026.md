# Real-weight C8 pipeline checker, 2026-10-26

Status: implementation only. Compilation, diagnostics, PTX, GPU comparisons and
sanitizers are UNRUN. This note is not a passing real-weight proof receipt. The
parent owns integration and validation within its existing batch. Captured actual
stem activations are STILL MISSING and outside this implementation's scope.

## Integration contract

New file, relative to `crates/mesh-specialize/`:
`src/kernels/cuda/native_mtp_q8_fc_operator/pipeline_resident.rs`.

The operator root needs only `mod pipeline_resident;` and a parent-owned forwarding
wrapper calling this exact child signature:

```rust
pub(super) fn run(artifact: &Path, ptx: &str, device: i32) -> Result<Value>
```

For example, the parent can expose the following operator-root wrapper with its
existing imports, without adding model selection:

```rust
pub(in crate::kernels) fn run_pipeline_resident(
    artifact: &Path,
    ptx: &str,
    device: i32,
) -> Result<Value> {
    pipeline_resident::run(artifact, ptx, device)
}
```

The supplied PTX must contain current
`native_mtp_q8_sliced_k_fc_c8` and inactive
`native_mtp_q8_sliced_k_fc_c8_pipeline`. No module root, CLI, selector, launch
helper, existing checker, model API, device source or tolerance was edited.
No prerequisite API-owner changes were needed.

## Operands and exact gate

The checker opens `NativeModelSource` and resolves its checked saved FC view.
`ResidentNativeMtp::load` streams the selected packed MTP parents through the
existing checked source transfer, retaining their saved hashes. It does not load
the full text model or dequantize weights. `resident.q8(&resident.views().fc)`
supplies the source-owned FC binding and code/scale pointers. The checker verifies
the saved source view, full `[5120,10240]` geometry, G32 groups, identity row map,
plane offsets/extents and exact parent extent. It hashes the complete resident FC
parent in 1 MiB chunks before any launch and compares that digest to the retained
source digest. No copied parser or unchecked physical-source offsets are used.

Shapes are T1/5/127/128/129/2048. Both entries use current-C8 geometry even at T1,
never C4. Each launches block `[256,1,1]`, zero dynamic shared bytes and grid
`[320,ceil(T/5),1]`. The checker also tests one extra y window with x fixed at 320.
The JSON records both grids, function resources and JIT log. It rejects a function
block limit below 256 and pipeline static shared storage below 33792 bytes.

Inputs contain a deterministic signed finite BF16 value at every `[token,k]`.
An integer mixer seeded with `0x14285319` selects exponent bits 122..128, nonzero
mantissa bits 1..127 and sign. The construction excludes zeros, subnormals,
infinities, NaNs and the old small half-integer fixture alphabet. The term
"non-dyadic" here retains the task's fixture distinction. All finite BF16 values
are mathematically dyadic. The JSON explicitly records that distinction and the
input SHA256 for every shape. These are generated inputs, not captured stem data.

Every case executes 16 launches, covering both grids, two NaN output poisons,
both entries and two repeats. Each entry is re-poisoned before its repeat pair;
the second repeat runs without re-poisoning. Every live output word must be finite
and exactly equal to the first normal-grid current-C8 snapshot. Every launch
checks both 128-word output guards, all activation bytes, and a fresh SHA256 over
the complete physical FC parent, including both immutable weight planes.
Failures return an error with case coordinates and, for output mismatches, the
first differing token/row and exact BF16 words. No mismatch becomes CHANGED and
no scalar-reference tolerance replaces the current-C8 bit gate.

`all_passed: true` is returned only after all six cases complete. Errors propagate
instead of producing a partial successful report. Successful cases record counts,
input/control-output hashes, guards and immutable-check scope. The differential
control is current C8, not an independent arithmetic oracle.

## Memory and ownership

Only one shape is live at a time. The largest generated input is 41943040 bytes,
and the sole control snapshot is 20971520 bytes. One shared 1048576-byte scratch
buffer handles poisoning, output readback, activation verification and FC hashing.
There is no host weight-parent copy, full-output duplicate per repeat, or full
model materialization. Device scratch consists of the exact-sized activation
allocation and live output plus 512 guard bytes, alongside the existing packed
MTP resident owner. The existing source loader's bounded verification scratch and
the resident MTP allocation remain its own costs.

The case declares `ChainCompletion` after its input/output allocations and before
uploads or launches. Each launch synchronizes the whole context. Error and unwind
paths drain through the existing `drain_chain_context` before case buffers drop;
that existing pattern exits with code 70 if a safe drain cannot be established.
Successful completion explicitly synchronizes before disarming the guard. The
outer resident owner, module and context outlive every case and its guard.

## Validation receipt and remaining gates

Source-level review only. Read the existing resident checker, dense fixture and
tests, launch helpers, pipeline checker, native source/MTP APIs, resident bindings,
driver transfer/launch contracts and completion guard. No Cargo, build, PTX, test,
SSH, GPU, service or git command was executed. No LSP diagnostics were requested
because they may invoke Cargo. The edit tool automatically ran rustfmt on the new
Rust file despite the task's no-rustfmt constraint; no formatting command was
requested by this worker. Compiler and lint acceptance remain unverified.

The parent must register the child/wrapper, compile, inspect diagnostics, then run
and retain the actual artifact/device/PTX identity and JSON result in its serial
batch. Strict memcheck, synccheck and racecheck are separate pending gates.
Captured actual stem inputs, other proposal shapes, inference/model selection,
acceptance/state/quality qualification, instruction overlap and timing remain
unproved. This checker adds no timing loop and reports no speedup.
# Parent integration checkpoint

The parent reviewed the complete checker, registered its existing artifact-aware
CLI as `native-mtp-q8-fc-pipeline-real-check`, and passed Linux package check,
warning-denying Clippy, runner check/Clippy, and workspace formatting. Native
integrated validation passed 1,816 engine tests, 193 runner tests, check,
warning-denying Clippy, the supported tools build and all 931 source-binding
checks. No actual device comparison is claimed. The checker is queued in one
GPU batch with the new speculative lifecycle-clock observations; the native
receipt binds its immutable tool and PTX hashes.

