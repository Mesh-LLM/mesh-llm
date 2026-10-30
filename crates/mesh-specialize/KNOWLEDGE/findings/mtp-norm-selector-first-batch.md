# MTP norm selector, first batch

Status on 2026-10-13: private selector, host admission contract and scoped tests
written. Not registered, compiled or executed. Source completion is not GPU
qualification. No measured speed, memory benefit, numerical parity or default
promotion is claimed.

## Frozen parent-facing contract

New source is `src/kernels/mtp_norm_schedule.rs`, with basename children
`mtp_norm_schedule/admission.rs` and `mtp_norm_schedule/tests.rs`. Nothing in an
existing file was changed. Parent registration should be a private
`mod mtp_norm_schedule;` in `src/kernels.rs`; verify the actual owning module
before adding the declaration. This assignment does not modify shared registries.

`current() -> Result<Kernel, Error>` reads only
`MESH_SPECIALIZE_MTP_NORM_KERNEL`. Absence and exact `legacy` select
`Kernel::Legacy`; exact `v2` selects `Kernel::V2`. Empty, unknown, whitespace,
case variants and non-Unicode values fail closed. A process-static `OnceLock`
caches the first success or error. Later environment changes cannot retry a
failed parse or switch an admitted kernel. Start a fresh process for each variant.
There is no dependency on `MESH_SPECIALIZE_MTP_NORM_INPUT`, the target norm
selector, teacher selectors, or Q8 selectors.

| Kernel | Embedding symbol | Residual symbol | Block | Width | Raw FP32 slot |
| --- | --- | --- | --- | --- | --- |
| Legacy | `embedding_norm_bf16` | `residual_norm_bf16` | `[256, 1, 1]` | `1..=32768` | Written by device contract |
| V2 | `embedding_norm_bf16_v2` | `residual_norm_bf16_v2` | `[512, 1, 1]` | Even `2..=6144` | Ignored, never certified as written |

`Kernel` exposes `embedding_symbol`, `residual_symbol`, `threads`, `raw_output`
and `parameters`. Every variant match is exhaustive. No rejection falls back to
legacy. No new device source or arithmetic was added.

`Kernel::parameters(Shape { rows, width, epsilon }) -> Result<Parameters, Error>`
checks rows in `1..=2048`, the selected width domain and positive finite epsilon.
`Parameters` has private fields, so callers cannot create an unchecked plan.
`Parameters::launch(Operands) -> Result<Launch, Error>` admits operand addresses.
`Launch` has private fields and read-only `entry`, `grid`, `block`, `pointers`,
`width`, `epsilon` and `raw_output` accessors. Grid is always `[rows, 1, 1]`;
use zero dynamic shared-memory bytes, as the existing kernels declare static
shared storage. Pass six u64 addresses followed by u32 width and f32 epsilon.

The exact `Operands` variants follow existing ABI order:

```text
Embedding { table, tokens, weight, residual, normalized, unrounded }
Residual  { residual, branch, weight, sum, normalized, unrounded }
```

All dereferenced addresses must be nonzero. Legacy BF16 operands require two-byte
alignment; v2 requires four-byte alignment for every BF16 input and output.
Embedding token IDs always require four-byte alignment. Legacy FP32 `unrounded`
requires four-byte alignment. V2 skips all checks of that ignored slot, which may
be zero, unaligned or any other u64 value. Reading it as an output is invalid.
The address checker rejects u64 end-address overflow for matrix operands, weight,
tokens and legacy raw output. The embedding table check covers only a minimum
single-row span; the parent must validate vocabulary and selected token spans.
Scalar bounds keep row/matrix byte products representable even on a 32-bit host.

## Parent integration order and scope

1. Resolve `current()` and scalar admission before constructing native-MTP Norm
   objects or allocating operation storage. Propagate cached selector errors.
2. Only `Norm::from_native_mtp` objects should opt in. Existing native construction
   uses hidden, input, post-attention and final norm bindings in
   `cuda/resident_native_mtp_forward.rs`. `Norm::new`, including the target-owner
   norm in that file, and all other Norm callers stay explicitly legacy. Do not
   redirect the already-default-v2 target stream norm selector.
3. Validate context identity, exact extents, finite inputs/weights, selected token
   IDs, permitted aliases and producer completion. Obtain existing or pre-reserved
   output addresses and call `Parameters::launch` before any operation-owned
   allocation, upload or enqueue. Every invalid supplied contract returns `Err`
   without those side effects. No host checker can validate addresses of future
   allocations. If integration uses fresh `Buffer::new` outputs, it must instead
   establish their alignment/range by the allocator contract; do not claim that
   checking them after allocation satisfies the strict pre-allocation rule.
4. Pack the checked launch's exact pointers/scalars and use its entry, grid and
   block. Retain allocations, native weight owner and module through completion;
   enforce stream ordering and prevent concurrent overwrites.
5. Keep the borrowed-row API independently qualified. Its current legacy scalar
   row alignment and odd-width admission cannot silently advertise v2. A v2 row
   adapter needs explicit selected-row address checks, output admission and its
   own lifetime/ordering, numerical and sanitizer evidence. This selector does not
   change `queued_rows`, `row_input`, pool behavior or their safety repair.

The integer-address contract does not create host references or claim ownership,
allocation lengths, initialization, alias safety, finite device data, completion,
or graph safety. Residual operands must be mutually disjoint. Embedding permits
only the device contract's `table == residual` identity-token alias; every other
overlap is forbidden. The parent must enforce those obligations separately.

## Arithmetic and independent references

Read device contracts in `kernels/nvptx/norm_v2.rs`, `embedding_norm.rs` and
`residual_norm.rs`, the resident adapter in
`src/kernels/cuda/resident_norm/norm.rs`, and independent references
`reference/embedding_norm.rs`, `reference/residual_norm.rs` and
`reference/native_mtp_norm.rs`.

V2 uses BF16x2 one-pass loads, per-warp butterfly reduction and ascending warp
totals. It preserves the legacy `div.rn` mean, `add.rn` epsilon, `sqrt.rn` root
and `div.rn` reciprocal epilogue, followed by separate `mul.rn` normalization and
zero-centered `1 + weight` scaling with BF16 RNE. This is not rsqrt-faithful to
NInfer. Embedding residual copies and rounded residual sums retain the existing
per-element contract, but normalized outputs are not guaranteed bit-identical
because reduction order changes. The scalar FP64 references are independent
numerical evidence, not bitwise v2 oracles. The native-MTP reference models the
256-thread legacy schedule and admits only widths 256 and 5120.

## Prepared tests and validation limits

Fourteen tests cover default/explicit legacy, both enabled v2 symbols and block
sizes, exact ABI metadata, width boundaries 0/1/2/3/6144/6145/32768/32769 and
usize overflow candidates, invalid rows/epsilon, malformed Unicode and Unix
non-Unicode values, cached defaults/success/unknown failures/non-Unicode failures,
every v2 dereferenced operand's misalignment, legacy two-byte BF16 admission,
v2 ignored raw slots, and null/misaligned/overflowing addresses. Tests use local
instances of the same `fixed_choice` cache routine used by `current`, without
mutating global environment or CUDA. Unix non-Unicode tests apply on macOS/Linux.

Parent should register the production module, list tests with the
`mtp_norm_schedule::tests::` filter and require 14 cases before running them.
Zero discovered tests is a wiring failure. Parent owns serial Cargo checks,
Clippy and test execution, then independent arithmetic comparisons, poison checks
of outputs that are actually written, graph/eager sanitizers, model quality and
matched timing. The raw FP32 slot cannot be included as a written v2 output.

This worker used Read, read-only `rg`, `apply_patch`, Rust Analyzer diagnostics
and `rustfmt --edition 2024 --config skip_children=true` on owned new files only.
Rust Analyzer reports `unlinked-file`; that is not type-check evidence. Formatting
passed. All three source files remain below 250 pure LOC. No Cargo, Rust test
execution, GPU, SSH, installation or Git mutation occurred. GPU architecture,
driver, clocks and compiler execution are not measured. The plan's recorded
`20315d79ba8bc74f1f7d35049638247335ff9e03` is a historical checkpoint, not an
assertion of this dirty worktree's current revision. Unrelated teacher and row-guard
qualification do not gate writing this private contract and were not awaited.

Source removed in this change (refactor(mesh-specialize): drop unregistered host trial sources); see git history.
