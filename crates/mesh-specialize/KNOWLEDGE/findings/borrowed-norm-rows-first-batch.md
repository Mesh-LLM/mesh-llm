# Borrowed norm rows, first batch

Status on 2026-10-13: lifetime correction sources and tests prepared for parent review.
Not compiled or executed. No GPU, numerical identity, sanitizer, allocation,
transfer, memory, or speed qualification is claimed.

This implements the bounded input/completion part of continuation items 6 and 9.
The arithmetic remains `embedding_norm_bf16`, not v2. No selector, teacher,
target-chunk schedule, driver, pool, registry, or manifest changes are included.
`extents.rs` remains unchanged; the new input checker reuses `matrix_extents`.

## Module placement and interface review

`row_input.rs` and `queued_rows.rs` are intended children of `resident_norm::norm`,
not siblings of `norm`. That placement lets the launch code use the existing
private width, epsilon and weight without making them independently configurable.
If the parent proceeds with CUDA integration after review, the declarations in
`resident_norm/norm.rs` are:

```rust
#[path = "row_input.rs"]
pub(super) mod row_input;
#[path = "queued_rows.rs"]
mod queued_rows;

pub(in crate::kernels::cuda) use queued_rows::QueuedNormRows;
pub(in crate::kernels::cuda) use row_input::Bf16RowRange;
```

The parent may re-export those two types from `resident_norm.rs` alongside `Norm`
when adding callers. Existing calls to `run` and `add` need no edits.

```rust
struct Bf16RowRange {
    source_rows: usize,
    first_row: usize,
    rows: usize,
}

// Possible parent-owned integration after safety review; not implemented here:
unsafe fn enqueue_rows<'borrow>(
    &'borrow self,
    context: &'ctx Context,
    module: &'borrow Module<'ctx>,
    source: &'borrow Buffer<'ctx>,
    range: Bf16RowRange,
) -> Result<QueuedNormRows<'borrow, 'w, 'ctx>>;

// Implemented helper:
unsafe fn queued_rows::enqueue<'borrow, 'weights, 'ctx>(
    norm: &'borrow Norm<'weights, 'ctx>,
    context: &'ctx Context,
    module: &'borrow Module<'ctx>,
    source: &'borrow Buffer<'ctx>,
    range: Bf16RowRange,
) -> Result<QueuedNormRows<'borrow, 'weights, 'ctx>>;

fn QueuedNormRows::normalized(&self) -> &Buffer<'ctx>;
fn QueuedNormRows::complete(self) -> Buffer<'ctx>;
```

The explicit arguments preserve the requested call shape. They are independent
owners and a checked range, not an extensible options object. The context lifetime
is shared by the allocations; the shorter `'borrow` lasts through queued work.
The CUDA adapter declarations retain their existing restricted visibility. The
pure completion helper uses `pub(super)` so the same file can be host-tested.

The parent decides whether and how to expose an interface. This correction adds
no `Norm` method, root declaration, selector or caller. In particular, it does not
provide or recommend a safe synchronous wrapper. A context drain does not prove
that `Buffer::new` storage was ever initialized. Nor does a shared `&Buffer`
exclude writes through `upload`, `copy_from_at`, raw device pointers, or aliases.
Those obligations remain with the unsafe caller even if both ends synchronize.

The earlier recommendation that an initial synchronization failure could simply
return `Err` was incorrect. Previously submitted work may still use the borrowed
owners, and returning an error can let the caller release them. Any future entry
drain must fail-stop on error or unwind unless a separate prior completion owner
retains every dependency and independently establishes completion. This helper
does not add an initial drain; its existing unsafe producer-completion contract
remains required. The final drain is unconditional, including with pooling.

## Why queued entry is unsafe

A fully safe returning borrowed guard cannot establish the requested lifetime
guarantee with these driver contracts. `mem::forget(guard)` is safe Rust and
bypasses `Drop`; after that the caller can drop the source or unload the module
while a kernel still uses them. Keeping only owned scratch alive does not retain
those borrowed dependencies. In addition, `Buffer::upload` and `copy_from_at`
accept `&self`, so an immutable source borrow cannot forbid overwrites.

The queued entry therefore has an explicit unsafe contract. Complete any
explicit-stream source producer before enqueue, use initialized BF16 data, and
prevent writes to source or weights until completion. Retain the guard through
downstream output consumption. If deliberately forgetting the guard, independently
keep every borrowed owner alive until all submitted work completes. Do not begin
graph capture while a guard needs draining. Consumer kernels use the legacy
stream or establish a separate ordering dependency; a context drain at the end
cannot repair a producer/consumer race that already happened.

Making the queued method safe by merely wrapping the unsafe helper would hide
these obligations. A fully safe asynchronous alternative would require a scoped
submission API or retained allocation/module ownership and write exclusion in the
driver. Both exceed this assignment. No pool behavior is used as completion proof.

## Validation and ownership

Before any device allocation or row-ID host allocation, the helper checks exact
context identity for the norm's weight owner, module and source using their
existing `belongs_to` methods. Those methods ultimately use `std::ptr::eq`, not
device ordinal equality. It checks the full `[source_rows, width]` byte extent,
selected rows in `1..=2048`, width in `1..=32768`, row-end addition, byte
multiplications, byte-end addition, full device-end addition, selected pointer
addition, and selected device-end addition. The full source may exceed 2048 rows.

The input uses scalar BF16 alignment, two bytes, including odd widths and nonzero
row starts. Weight alignment is two bytes. Newly allocated row IDs and FP32
scratch need four-byte alignment; BF16 outputs need two. The full weight extent
was bound by `Norm` construction, and the queued helper also checks its address
range before allocation. No device integer is converted into a host reference.

The checked view contains a backing `&Buffer`, checked pointer and checked extents.
It never creates another owning `Buffer`. Uploaded row IDs are exactly local
`0..rows`, independent of `first_row`. The launch passes the offset table pointer,
IDs, weights, residual, normalized output and unrounded output in the original
six-pointer order, followed by width and epsilon. Grid and block remain
`[rows, 1, 1]` and `[256, 1, 1]`.

`QueuedNormRows` cannot be cloned. Its completion field owns the source/norm/module
borrows and drops before its separate owned storage field. This places the borrows
inside a type with a destructor, so drop checking retains them until the drain.
The storage contains four disjoint allocations: normalized output, residual,
FP32 unrounded scratch and uploaded IDs. All four allocations and their pointer
checks now finish before `PendingRows::new` takes ownership. Only then does its
consuming `submit` method invoke the callback containing row-ID upload and launch.
An upload error or panic therefore drains while all four buffers remain owned.
Function resolution, launch instrumentation and post-launch errors use the same
armed path. No submitting operation occurs during allocation or pointer checks
in the driver implementation inspected for this correction.

The host `ids` vector is declared before the guard, and the submission callback
borrows it rather than moving it. Error propagation or unwinding drops the guard
before that vector. Successful upload uses the driver's synchronous host-copy
contract; the guard continues retaining device IDs and every kernel dependency.
Error return, ordinary drop and consumer unwinding all drain before storage can
return to the pool. Explicit `complete` drains once before returning storage.

## Fail-closed completion correction

The review found two blockers in the first batch. Upload preceded guard creation
and the later fallible allocations/checks. Also, the destructor formatted and
logged an error before exit, and did not catch a panic in the drain or its current
context cleanup. Either unwind could reach storage destruction without completion.
The similar implementation in `device_tokens/completion.rs` was inspected but
is not a safety precedent and remains outside this correction's ownership.

`queued_rows/completion.rs` now owns the production generic completion and storage
types, with only `anyhow` and the standard library as dependencies. Its private
fields prevent the parent adapter from replacing storage or removing completion.
Shared accessors let the adapter submit against the already-retained owners.
The completion destructor wraps the entire drain invocation in `catch_unwind`,
including drain-local context-restoration destructors. Only `Ok(Ok(()))` permits
normal field destruction. `Ok(Err(_))` and `Err(_)` immediately call
`std::process::exit(70)` without formatting, tracing, allocation, retry, payload
destruction, or resuming unwinding. `AssertUnwindSafe` is justified only because a
caught panic terminates the process; damaged drain state is never reused.

This is the explicit non-unwinding fail-stop mechanism. The failing match arm
never returns, so neither an `anyhow::Error` destructor nor a panic-payload
destructor can run before exit. Completion remains the first field, storage the
second. The source, norm, module, context and scratch all remain retained during
the drain. The same mechanism works during explicit completion and while cleaning
up an earlier submission or consumer panic. No leak or pool parking is treated as
proof that CUDA completed. Completion has no diagnostic callback left to panic.

Status 70 applies to ordinary `Result::Err` and catchable Rust unwinds in a
`panic=unwind` build. A `panic=abort` build, aborting/double-panicking panic hook,
foreign abort, or external process termination cannot be converted to status 70
by `catch_unwind`; those paths terminate without Rust storage unwinding. The
guard does not replace the process panic hook. This does not claim recovery from
arbitrary process corruption, or a status-70 guarantee for an aborting runtime.

## Prepared evidence and remaining gates

`resident_norm/tests.rs` adds 13 cases for offset selection, large backing
matrices, scalar alignment, full source mismatch, invalid rows, integer/device
overflow, context admission and local row IDs. Context tests exercise admission
from identity results; they do not instantiate two real CUDA contexts.

The five existing guard regressions remain, moved into `completion/tests.rs`
and its children without weakening their assertions. Thirteen guard tests are
now prepared: five ownership/drop tests, three submission tests, and five fatal
subprocess cases. Each fatal case runs ordinary drop, explicit complete, consumer
unwind, submission error and submission unwind, for 25 child processes. The
children retain four storage sentinels plus borrowed-source and local-host
sentinels whose destructors exit 71. The failure variants are drain `Err`, drain
panic, a panic in drain-local cleanup/diagnostics, an error with hostile formatting
and destruction, and a panic payload whose destructor exits 71. Every child must
exit 70, never 71 or an abort signal. These are prepared tests, not executed receipts.

### Exact host-only parent wiring

The parent can add this declaration to `crates/mesh-specialize/src/lib.rs`. This
worker did not edit that file. The path includes the exact production completion
module and its real test children, not a copied model of the guard. macOS needs no
CUDA, `tracing`, feature flag, new dependency, or substitute driver module.

```rust
#[cfg(all(test, not(target_os = "linux")))]
#[path = "kernels/cuda/resident_norm/queued_rows/completion.rs"]
mod queued_norm_rows_completion;
```

After adding that declaration, the parent runs serially from the workspace root:

```bash
cargo test -p mesh-specialize --lib queued_norm_rows_completion::tests:: -- --list
cargo test -p mesh-specialize --lib queued_norm_rows_completion::tests::
cargo clippy -p mesh-specialize --all-targets -- -D warnings
```

The list must show 13 tests. Zero tests is a wiring failure, not a passing result.
The fatal helper strips only the crate prefix from `module_path!` and invokes its
own exact libtest name. It sets the child marker only on `Command`, so parallel
parent tests do not mutate process-wide environment state. A bad exact filter
returns zero instead of 70 and fails the parent assertion. Use the normal libtest
executable with unwind panics; no panic-abort test setting or custom panic hook.

### Failing regression expectations

| Deliberate regression, parent-owned experiment | Required failing observation |
| --- | --- |
| Drop storage before completion | Existing ordinary-drop and owner-order tests observe release before drain; fatal children exit 71 |
| Remove the drain from `complete` | Existing completion test sees no drain; fatal explicit-complete children exit 71 |
| Return or propagate after drain `Err` | `exits_before_releasing_storage_when_drain_fails` fails with child status 71 |
| Remove the unwind catch | Drain-panic and cleanup-panic ordinary-drop/complete children reach release 71; nested-unwind children may abort, also failing the exact-70 assertion |
| Format or destroy the failed result before deciding to exit | Hostile-error child panics or exits 71 instead of 70 |
| Destroy a caught panic payload before exit | Hostile-panic child exits 71 |
| Bypass armed submission cleanup | Upload-error/upload-panic traces lack drain before four device releases and host release |

The upload tests use the production `PendingRows::submit` implementation and keep
host IDs in the caller, as the CUDA adapter does. Their expected error/unwind
sequence is upload, drain, four device releases, then host release. They do not
execute `Buffer::new`, pointer checks, or CUDA upload on macOS. Static review must
also preserve the adapter's allocation/check/arm/upload order; moving upload out
of `submit` in the CUDA-only file is not detected by these host-only tests. Real
driver failure injection and GPU qualification remain parent work. None of the
deliberate regression experiments above has been executed by this worker.

The following is an in-crate compile-fail fixture for the parent's integrated
helper. It must fail with E0505 at `drop(source)`; the companion with that line moved
after `drop(queued)` must compile. A private-API import failure is not evidence.

```rust,compile_fail
fn source_cannot_drop<'w, 'ctx>(
    norm: &Norm<'w, 'ctx>,
    context: &'ctx Context,
    module: &Module<'ctx>,
    source: Buffer<'ctx>,
) -> anyhow::Result<()> {
    let range = Bf16RowRange { source_rows: 1, first_row: 0, rows: 1 };
    let queued = unsafe { queued_rows::enqueue(norm, context, module, &source, range)? };
    drop(source);
    drop(queued);
    Ok(())
}
```

Also compile a fixture where `queued` simply falls out of scope after an early
`drop(source)`, with no later explicit use. That checks drop checking rather than
just a later-use borrow. Repeat for norm/module, and check that dropping a guard
while a later-use `normalized()` reference exists fails. None of these fixtures
was executed in this batch. There is no existing compile-fail test runner here;
the CUDA module is private and Linux-only, so an external rustdoc snippet importing
it would fail for visibility rather than prove the lifetime contract.

Tools used were file reads, read-only `rg` searches, `apply_patch` and
`lsp_diagnostics`. Rust Analyzer reported `unlinked-file` for `queued_rows.rs` on
this macOS checkout and returned no diagnostics for the new helper/test files.
Those empty results do not establish type checking without parent wiring. No
Markdown LSP was configured. Static `rg` counting found 104 pure lines in the CUDA
adapter, 42 in completion, and 66/92/129 in its test modules, all below 250. The
count excludes blank, comment and attribute lines. No formatter was executed.
Parent wiring and Linux validation remain required. Cargo,
rustc execution, Miri, SSH, GPU work, installation and Git mutation were not run.
No compiler, driver or GPU version was measured. The continuation's recorded
`20315d79ba8bc74f1f7d35049638247335ff9e03` is historical; this batch does not claim
it as the current dirty worktree revision.

Parent qualification still needs compile/check/Clippy, the prepared tests and
paired compile-fail fixtures, exact copy-versus-view output comparison, pool
on/off lifetime checks, and sanitizer runs. DtoD/allocation counters and memory
measurements must precede a copy-removal benefit claim. Do not integrate target
chunk reuse until producer completion and source overwrite ordering are proven.

## Host-only registration update

The exact production completion module is now registered in `src/lib.rs` under
`cfg(all(test, not(target_os = "linux")))`. This lets the parent list and run
its 13 real guard tests on macOS without a CUDA module substitute. The 25 fatal
subprocess actions are prepared but remain `NOTRUN` pending parent execution.
This registration is not CUDA or API validation; CUDA Norm APIs remain unchanged
and unqualified.

## Linux all-target import repair

The parent's Linux `cargo check --all-targets --all-features --target
x86_64-unknown-linux-gnu` failed with E0432 at `resident_norm/tests.rs:5` because
`super::norm::row_input` is not declared by `norm.rs`. The pure `Bf16RowRange`,
`RowExtents`, `validate_contexts`, and `checked_pointer_end` implementation now
lives in test-registered sibling `resident_norm/row_selection.rs`, importing
`super::extents::matrix_extents`. `row_input.rs` keeps only the unregistered CUDA
`Buffer`-borrow wrapper and re-exports those symbols from the intended future
child-of-`Norm` location. Existing tests import `super::row_selection`; test bodies
and expectations are unchanged. Queued rows and CUDA Norm APIs remain unregistered
and unchanged. This source repair does not qualify CUDA.

The parent reports 13 HOST production completion tests and five pure target-chunk
planner tests completed. Neither result is CUDA Norm/API qualification. The
post-repair Linux compiler rerun, resident-norm tests, and runtime checks are
NOTRUN by this worker and remain parent-owned. Rust formatting and editor
diagnostics are reported separately; an unlinked-file diagnostic is not compiler
evidence.

## Host compilation child-module paths

The parent's first host compile of the registered suite exited 101 with E0583:
the inline `completion` module resolved bare `mod fatal;` and `mod submission;`
relative to `completion/`, but the existing files are under `completion/tests/`.
`completion/tests.rs` now gives those unchanged modules explicit
`#[path = "tests/fatal.rs"]` and `#[path = "tests/submission.rs"]` paths.
No test bodies or failure expectations changed. The suite remains `NOTRUN` until
the parent reruns it; no passing test or CUDA validation is claimed.

Source removed in this change (refactor(mesh-specialize): drop unregistered host trial sources); see git history.
