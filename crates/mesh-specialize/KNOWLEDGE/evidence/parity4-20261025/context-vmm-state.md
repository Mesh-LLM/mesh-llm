# Target resident-state VMM backing

Parent checkpoint, 2026-10-25: actual target stream execution maps the pending
KV frontier before cursor transaction, graph capture, or enqueue. Legacy target
execution rejects paged state. Native resident-state and VMM ABI tests passed,
as did native Clippy/release and all 1,141 host tests. Raw request reports expose
actual physical backing. Dense/paged model identity and memory proof is queued;
no GPU qualification or complete context parity is claimed yet.

The recovered BF16 eager and graph model partitions subsequently passed both 32-output
repetitions with IDs exactly equal to its dense control. Physical target backing
was 228,589,568 bytes versus logical/dense 2,838,298,624 bytes, or 8.05% mapped.
The FP8 partitions are still being adjudicated. This is actual bounded model
evidence, not complete context ownership, graph lifetime, sanitizer, or latency
qualification; no default changes follow from these two partitions.

A real optional checker now forks the three-token target owner, compares every
defined state byte, continues both owners through the same two-token suffix,
and compares full hidden/logits/selection and defined state again. It also checks
distinct stable virtual addresses and equal physical coverage. This is authored
and native-built; hardware proof remains pending. The explicit `execution=graph`
binding also maps the next row before capture/replay, rather than bypassing the
ordinary stream frontier hook. Its new native build is in progress.

## Selection and ownership

`MESH_SPECIALIZE_CONTEXT_STORAGE=dense|paged` is read directly with `std::env::var`
and cached process-wide, including errors. Unset selects `dense`. Unknown values,
empty strings, whitespace variants, and non-Unicode values fail. The parent owns
top-level selector registration and reporting integration.

Dense state retains `Buffer::new_accounted`, existing KV/other attribution, the
existing zero helpers, full-buffer fork copying, and canonical region offsets.
Paged target state owns a real `driver::vmm::Vmm`; it never falls back to Buffer.
Construction requires `MESH_SPECIALIZE_SESSION_ZERO=selective` before reserving
VMM memory. Driver capability or mapping failures propagate.

Paged selection admits target `layers.<numeric index>` regions only: known KV
suffixes plus `gdn.history` and `gdn.recurrent`, with at least one KV plane.
Unknown/mixed layouts fail. Layouts entirely under `mtp.attention.` remain dense,
which covers the existing BF16 and native draft naming contract. The private
`SessionVFormat` scope is not inspected; the constructor namespace is the guard.
Forks preserve the original backing and V-format rather than reselecting them.

## Mapping and initialization

At construction, selective initialization maps and zeroes only the regions
returned by `session_zero::initial_regions`. Mapping rounds to driver page
boundaries but zeroing does not: adjacent KV bytes and padding remain uninitialized.
The completed zero path synchronizes the context. All physical pages, including
recurrence/history pages, use the driver's TargetKv accounting category.

`ResidentState::ensure_frontier(past, rows, capacity)` is a dense no-op. For VMM,
it plans every known KV plane independently before mapping any range. Each
region must divide into `capacity` nonempty rows. Its logical map interval is
`region.offset .. region.offset + (region.length / capacity) * (past + rows)`.
Zero capacity, overflow, past/end beyond capacity, malformed stride, and arena
overflow fail. K/V, FP8 scales, and status planes all follow their own stride.
There is no zero/upload of the new prefix or unused tail: append kernels must
write new rows before readers expose them. The VMM driver alone rounds map ranges.

Base virtual addresses and canonical offsets remain stable as backing grows.
The driver rejects mapping under graph capture. The parent must call
`ensure_frontier` before actual stream-forward graph capture/replay or eager
execution, before any KV reader/writer. In the inspected `execute_checked`, the
step is established after the cursor transaction and before KV planning or graph
dispatch; mapping belongs before those consumers. Legacy target execution shares
`Session::new` and cannot be distinguished from stream execution by its layout.
The parent must therefore reject paged legacy execution before any kernel launch.
Calling `pointer` intentionally does not require the whole KV region to be mapped.

## Transfers and qualification

- Host downloads and device-copy sources check the complete requested range for
  backing. An unmapped read fails without filling holes.
- Uploads, zero operations, and copy destinations map the exact destination
  interval before invoking the driver. Driver methods still enforce context,
  bounds, distinct owners, and graph-operation constraints.
- Paged forks reserve an equal logical extent, map only `mapped_ranges()`, and
  device-copy those ranges. Driver ranges coalesce adjacent pages and clip the
  final logical tail. Padding or unused KV bytes on mapped pages may be
  uninitialized; these are physical device copies, not host reads or assertions
  that the copied bytes are defined model state.
- `poison_and_initialize` explicitly materializes the full logical arena before
  poisoning. This qualification path intentionally forfeits sparse-memory savings.
- `verify_zero` checks whole-logical-arena backing before its first download and
  rejects a sparse arena. It does not map holes. This remains a zero qualification
  operation, not a comparator for selectively initialized state.
- Defined-state snapshots must continue using the comparator's active KV prefixes
  and recurrence/history ranges. Being mapped is not proof of initialization;
  ordinary callers must not download unused mapped capacity or padding.
- Request reset retains mapped pages and addresses while zeroing recurrence and
  history through the existing reset-region policy. No decommit is introduced.

`storage_report()` returns `kind`, `logical_bytes`, and `physical_mapped_bytes`.
For dense state the last field is Buffer length. For paged state it is
`Vmm::mapped_bytes()`, including allocated page-tail padding, never the virtual
reservation size or sum of initialized model bytes.

## Evidence and limits

Source inspection covered the actual VMM allocation/transfer methods,
`resident_state`, `session_zero`, canonical `Layout`, Qwen schedule and KV suffix
recognition, comparator `defined_ranges`, target/draft session constructors, and
stream `execute_checked`. The parent supplied the VMM transfer methods before
this backing was written; the worker did not edit either driver file.

Five pure tests in `resident_state/backing.rs` cover actual BF16/FP8 schedule
prefixes, independent K/V/scale/status strides, three-row tails, exact boundary
and final-tail ranges, zero-row prefixes, invalid/overflowing geometry, target
versus draft admission, and strict process-fixed selector behavior. Prefix tests
exclude recurrence regions and assert the plan does not materialize full KV or
the whole arena. Existing canonical-layout tests remain in `resident_state.rs`.

No Cargo command, build, GPU run, SSH command, service change, commit, or child
task was run. The patch tool formatted both Rust files. Source review is the only
worker validation; tests are added but unrun, and type/lint diagnostics are not
claimed. Parent integration must compile and test the Linux CUDA module, exercise
mapping growth and unmapped-read errors on hardware, compare defined state and
outputs, qualify sparse forks and graph boundaries, and report actual physical
allocation. No memory reduction, performance result, sanitizer pass, or numerical
equivalence is established by this source change.
