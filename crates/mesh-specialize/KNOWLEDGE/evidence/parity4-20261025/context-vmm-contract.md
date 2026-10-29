# Bounded CUDA virtual allocation owner

Parent checkpoint, 2026-10-25: native ABI/page geometry tests and actual target
resident-state frontier tests pass. The owner and safe synchronous transfers
compile under native/cross-Linux Clippy and native release build. Sparse-driver
and actual dense/paged model checks are queued. No runtime memory-saving,
performance, sanitizer, or complete parity claim is established yet.

The new `src/kernels/cuda/driver_vmm.rs` owns a real CUDA virtual reservation
and physical allocations through dynamically resolved system-driver functions.
The parent must register it inside `driver.rs` with
`#[path = "driver_vmm.rs"] mod vmm;` and expose `Vmm` to its integration code.
This change does not edit the parent, `ResidentState`, manifests, or kernels.

## Interface and mapping contract

`Vmm<'ctx>::new(&Context, bytes)` reserves a fixed virtual extent rounded to
the driver's minimum allocation granularity. It allocates no physical memory.
It requires a nonzero logical size and the 64-bit Linux CUDA ABI. Unsupported
symbols, hardware, reservation sizes, and driver operations return concrete
errors; there is no dense-allocation fallback or simulated device pool.

`ensure_range(&mut self, offset, bytes)` checks overflow and logical bounds,
rounds outwards to physical-page boundaries, and creates only missing pages.
Each page gets one `cuMemCreate`, one `cuMemMap` at physical offset zero, and
one `cuMemSetAccess` granting read/write access to the context's exact device
ordinal. The address never changes. There is no mapping replacement, shrinking,
sharing, export, copy-on-write, or speculative aliasing.

An empty range within the logical extent maps nothing. A nonempty tail range
maps a complete physical page; the padding does not enlarge `len()`.
`pointer()` returns the integer CUDA base address, `len()` the requested logical
extent, and `mapped_bytes()` the physical backing including rounded tail pages.
`check_mapped(start..end)` rejects reversed, out-of-bounds, or partially unmapped
ranges. It does not initialize memory or synchronize a copy.

`ensure_range` is intentionally incremental, not transactional across pages.
If page N fails, earlier successful pages stay owned and accessible. The failed
page's local owner retires its mapping and handle before returning the error.
Retrying the same range skips all previously successful pages. Preallocated
page slots prevent a host-vector allocation failure after physical acquisition.
CUDA output handles are adopted only after the corresponding operation reports
success; an error does not establish a valid handle that can safely be released.

## SDK ABI evidence

The inspected source is the parent's retained SDK header:
`/tmp/ninfer-parity-ulw.eusdSw/cuda-vmm-header.h`.
This temporary path is source provenance, not a build dependency.

- Lines 4362..4424 define the unsigned-long-long generic allocation handle,
  allocation/location/access/handle enums, and granularity option.
- Lines 4490..4665 include `CUmemLocation_v1`, `CUmemAllocationProp_v1`, its
  nested allocation flags, and `CUmemAccessDesc_v1`.
- Lines 13200..13760 specify the exact reserve/free/create/release/map/unmap/
  set-access/granularity signatures and their preconditions.

The module uses `unsafe extern "C"` function pointers, `usize` for `size_t`,
`c_ulonglong` for handles and API flags, `c_int` for the SDK enum ABI, and
`#[repr(C)]` structs. The DEVICE location selects the union's `int id` arm;
representing that arm directly retains the union's four-byte size and alignment.
No C wrapper, generated bindings, or new dependency is involved.

Expected layout on the supported Linux 64-bit CUDA ABI:

| Type | Size | Alignment | Field offsets |
| --- | ---: | ---: | --- |
| `Location` | 8 | 4 | type 0, id 4 |
| `AllocationFlags` | 8 | 2 | compression 0, RDMA 1, usage 2, reserved 4 |
| `AllocationProp` | 32 | 8 | type 0, handles 4, location 8, metadata 16, flags 24 |
| `AccessDesc` | 12 | 4 | location 0, flags 8 |

The allocation requests PINNED=1, HANDLE_TYPE_NONE=0, LOCATION_TYPE_DEVICE=1,
minimum granularity option=0, read/write access=3. Metadata is null; compression,
RDMA, usage, reserved bytes, and all API flags are zero. In particular, the
access descriptor's flags field is a four-byte enum, not the eight-byte output
type of the different `cuMemGetAccess` function.

The page plan checks power-of-two granularity and overflow before reservation.
The driver enforces its host-page-size reservation precondition; this owner
passes its queried minimum allocation granularity as the reservation alignment
and rounds the reservation size to that value. No page size is guessed.
Returned address alignment and integer extent are checked after establishing
reservation ownership, so a validation error still has a cleanup owner.

## Lifetime and failure contract

`Vmm` and each physical-page owner borrow the existing thread-bound `Context`.
That context owns the loaded `libcuda` library; copied VMM function pointers
cannot outlive it. No new `Send`/`Sync` implementation is added. CUDA device
addresses remain integers and are never dereferenced as Rust host pointers.

Retirement first enters the owning context and obtains successful
`cuCtxSynchronize` completion while retaining the current-context guard. This
drains all streams, including nonblocking graph replay. Only then can it unmap
each complete page, release its retained physical handle, and finally free the
exact original reservation. Handles are deliberately not released early even
though CUDA permits release while mappings still exist.

The same drain precedes cleanup of a partially constructed page after map or
access failure. A failed drain, activation, unmap, release, or address-free call
logs the error and calls `std::process::abort()`. It does not unwind and destroy
other borrowed resources, assume a failed synchronization completed work, or
continue releasing a handle after unmap failure. Successfully retired page
handles are disarmed before their field destructors run.

Reserve and map use the existing thread-local graph-capture exclusion before
driver calls. Drop also requires no active capture because it synchronizes;
dropping during capture is a fatal retirement failure. The exclusion covers
captures registered through the existing driver wrappers, not foreign capture
activity outside those wrappers.

A context drain proves completion of submitted work, not the destruction of
graphs or executables that could submit work later. The parent must retain the
arena through all such objects and destroy them before dropping it. This is
the existing unsafe graph/launch lifetime contract, not a new claim that raw
graph addresses have Rust-enforced lifetimes.

## Accounting and canonical state integration

The owner charges only successfully mapped physical pages to
`Category::TargetKv`, including physical-page padding, and subtracts them after
successful unmap and release. Reservations and unmapped holes count as zero
VRAM. A transient successful mapping whose access grant fails is charged and
then retired, so it may affect the accounting high-water mark. There is no
device-pool parking. The create-to-map interval is not included in these
mapped-byte counters; they are not driver-wide peak-VRAM telemetry.

This bounded owner intentionally attributes its entire physical backing to
TargetKv. It does not infer mixed target/draft/recurrence payload attribution
from logical layout bytes. The parent must decide whether this accounting
category is sufficient for its resident-state integration before relying on
category comparisons; passing a full virtual-size `Attribution` would be wrong.

The inspected canonical `engine/layout.rs` sorts named regions, aligns starts
and total extent to 256 bytes, and uses checked byte offsets. VMM preserves that
logical layout without inserting per-region padding. Kernel arguments can
continue to use base plus canonical offset, provided the parent maps every
physical page touched by each access. Dense strides across separated regions
still require mapping each actual range, not merely a single global prefix.

The parent owns initialization, pointer-frontier integration, bounds checks for
both sides of copies, overlap/context checks, and write-before-read discipline.
Existing `resident_state.rs` performs full-arena initialization/copies in some
paths; those cannot copy through unmapped holes. Use `check_mapped` for every
parent-owned transfer and adapt zero/read/poison/fork paths explicitly. Mapping
does not imply zero-filled memory. Newly mapped pages must be initialized before
their first read, without overwriting live bytes in existing pages.

## Validation status and remaining device evidence

The module includes eleven host-only tests covering SDK structure sizes and
offsets, nonzero device ordinal properties, aligned and unaligned ranges,
partial tails, empty ranges, overflow, repeated/overlapping mappings, and an
exhaustive small-range page-intersection check. These test geometry and ABI
declarations only; slot markers in planning tests are not fabricated GPU memory.

No Cargo command, build, test execution, GPU call, SSH session, service change,
dependency change, or commit was performed for this bounded worker task.
The module is not registered by this change, so those tests remain unexecuted
until parent integration. `rustfmt --edition 2024 --check
crates/mesh-specialize/src/kernels/cuda/driver_vmm.rs` exited 0. Source inspection
counted 573 lines, eleven tests, and no `allow` attributes. Compiler-backed LSP
diagnostics were not requested because this worker has no Cargo/build slot and
the module is not registered. Compilation, Clippy, and device behavior remain
unverified. Miri cannot execute system CUDA
FFI and cannot establish physical mapping or asynchronous retirement safety.

Parent checked installed components for `nightly-2026-09-25` on the workstation:
Miri is not installed. No Miri pass is claimed. Native ABI/page-plan tests passed
eleven cases, and resident-state tests passed six. Real CUDA mapping, model
identity, and sanitizer receipts remain required because an interpreter cannot
execute the dynamically loaded driver functions.

Parent validation must cover real sparse mapping and repeated growth, host-copy
round trips across page boundaries and the logical tail, stable addresses after
growth, correct-device access, capture rejection, graph/eager retention, physical
accounting before/after drop, and cleanup after failures. Device memcheck and
actual asynchronous drain evidence are still required. The abort path should be
exercised in an isolated process if a controllable retirement failure is available.
No runtime or parity result follows from this source contract.
