//! Stable CUDA virtual addresses with independently owned physical pages.
//!
//! Mapping is not initialization. Callers must initialize every byte a kernel
//! reads, validate copy ranges with `check_mapped`, and retain this owner through
//! every graph/executable that embeds its address. Drop drains the whole context;
//! failure to drain or retire aborts rather than freeing borrowed GPU resources.

#[path = "driver_vmm/reservation.rs"]
mod reservation;

use super::{
    Attribution, Category, Context, CuDevicePtr, CuResult, CurrentContextGuard, Resource,
    ResourceKind, check_cuda, checked_device_pointer_offset, graph, load_symbol,
};
use crate::engine::context_budget::Lease;
use anyhow::{Context as _, Result, ensure};
use std::ffi::{c_int, c_uchar, c_ulonglong, c_ushort, c_void};
use std::ops::Range;
use std::ptr;

// CUDA SDK cuda.h:4362..4424 and 4513..4651, retained in the evidence contract.
// C enums use the Linux CUDA ABI's 32-bit int representation. Keeping integer
// fields also avoids Rust enum validity assumptions at the foreign boundary.
const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
const CU_MEM_HANDLE_TYPE_NONE: c_int = 0;
const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;
type AllocationHandle = c_ulonglong;

/// DEVICE selects the SDK union's `id` arm, which sets its size/alignment to four.
#[repr(C)]
#[derive(Clone, Copy)]
struct Location {
    kind: c_int,
    id: c_int,
}

#[repr(C)]
struct AllocationFlags {
    compression_type: c_uchar,
    gpu_direct_rdma_capable: c_uchar,
    usage: c_ushort,
    reserved: [c_uchar; 4],
}

#[repr(C)]
struct AllocationProp {
    kind: c_int,
    requested_handle_types: c_int,
    location: Location,
    win32_handle_metadata: *mut c_void,
    flags: AllocationFlags,
}

impl AllocationProp {
    fn for_device(ordinal: c_int) -> Self {
        Self {
            kind: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
            location: Location {
                kind: CU_MEM_LOCATION_TYPE_DEVICE,
                id: ordinal,
            },
            win32_handle_metadata: ptr::null_mut(),
            flags: AllocationFlags {
                compression_type: 0,
                gpu_direct_rdma_capable: 0,
                usage: 0,
                reserved: [0; 4],
            },
        }
    }
}

#[repr(C)]
struct AccessDesc {
    location: Location,
    flags: c_int,
}

type AddressReserve =
    unsafe extern "C" fn(*mut CuDevicePtr, usize, usize, CuDevicePtr, c_ulonglong) -> CuResult;
type AddressFree = unsafe extern "C" fn(CuDevicePtr, usize) -> CuResult;
type MemCreate = unsafe extern "C" fn(
    *mut AllocationHandle,
    usize,
    *const AllocationProp,
    c_ulonglong,
) -> CuResult;
type MemRelease = unsafe extern "C" fn(AllocationHandle) -> CuResult;
type MemMap =
    unsafe extern "C" fn(CuDevicePtr, usize, usize, AllocationHandle, c_ulonglong) -> CuResult;
type MemUnmap = unsafe extern "C" fn(CuDevicePtr, usize) -> CuResult;
type MemSetAccess = unsafe extern "C" fn(CuDevicePtr, usize, *const AccessDesc, usize) -> CuResult;
type AllocationGranularity =
    unsafe extern "C" fn(*mut usize, *const AllocationProp, c_int) -> CuResult;

#[derive(Clone, Copy)]
struct VmmApi {
    reserve: AddressReserve,
    free: AddressFree,
    create: MemCreate,
    release: MemRelease,
    map: MemMap,
    unmap: MemUnmap,
    set_access: MemSetAccess,
    granularity: AllocationGranularity,
}

impl VmmApi {
    fn load(context: &Context) -> Result<Self> {
        // Every owner of this table borrows Context, which retains this library.
        let library = &context.api._library;
        Ok(Self {
            reserve: load_symbol(library, b"cuMemAddressReserve\0")?,
            free: load_symbol(library, b"cuMemAddressFree\0")?,
            create: load_symbol(library, b"cuMemCreate\0")?,
            release: load_symbol(library, b"cuMemRelease\0")?,
            map: load_symbol(library, b"cuMemMap\0")?,
            unmap: load_symbol(library, b"cuMemUnmap\0")?,
            set_access: load_symbol(library, b"cuMemSetAccess\0")?,
            granularity: load_symbol(library, b"cuMemGetAllocationGranularity\0")?,
        })
    }
}

/// Checked geometry, independent of CUDA and of which pages have been mapped.
struct PagePlan {
    bytes: usize,
    granularity: usize,
    reserved_bytes: usize,
}

impl PagePlan {
    fn new(bytes: usize, granularity: usize) -> Result<Self> {
        ensure!(
            bytes > 0,
            "CUDA VMM allocation size must be greater than zero"
        );
        ensure!(
            granularity.is_power_of_two(),
            "CUDA VMM minimum granularity must be a nonzero power of two"
        );
        let reserved_bytes = bytes
            .checked_next_multiple_of(granularity)
            .context("CUDA VMM reservation rounding overflows usize")?;
        Ok(Self {
            bytes,
            granularity,
            reserved_bytes,
        })
    }

    fn page_count(&self) -> usize {
        self.reserved_bytes / self.granularity
    }

    fn pages(&self, range: Range<usize>) -> Result<Range<usize>> {
        ensure!(
            range.start <= range.end && range.end <= self.bytes,
            "CUDA VMM range {range:?} exceeds logical extent {}",
            self.bytes
        );
        if range.is_empty() {
            return Ok(0..0);
        }
        // The validated nonempty end is at most bytes, whose rounding succeeded.
        Ok(range.start / self.granularity..range.end.div_ceil(self.granularity))
    }
}

fn byte_range(offset: usize, bytes: usize) -> Result<Range<usize>> {
    let end = offset
        .checked_add(bytes)
        .context("CUDA VMM range overflows usize")?;
    Ok(offset..end)
}

fn missing_pages<T>(slots: &[Option<T>], pages: Range<usize>) -> impl Iterator<Item = usize> + '_ {
    pages.filter(move |&page| slots[page].is_none())
}

/// A successful context drain with its activation guard still held.
/// No kernel submissions occur between obtaining this proof and retirement.
struct DrainedContext<'ctx> {
    _current: CurrentContextGuard<'ctx>,
}

impl<'ctx> DrainedContext<'ctx> {
    fn new(context: &'ctx Context) -> Result<Self> {
        graph::ensure_driver_operation_allowed("retire CUDA VMM memory")?;
        let current = context.activate()?;
        // SAFETY: Context is live, current, and thread-bound. This waits for all
        // streams, including nonblocking graph replay, before any resource release.
        check_cuda(
            unsafe { (context.api.cu_ctx_synchronize)() },
            "cuCtxSynchronize before CUDA VMM retirement",
        )?;
        Ok(Self { _current: current })
    }
}

/// Converts a retirement failure into termination without unwinding other owners.
fn retire_or_abort<T>(result: Result<T>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => {
            tracing::error!(error = %error, "CUDA VMM retirement failed; aborting before owner teardown");
            std::process::abort();
        }
    }
}

/// Owns the physical handle immediately after create, including failed map/access paths.
struct PhysicalPage<'ctx> {
    context: &'ctx Context,
    api: VmmApi,
    pointer: CuDevicePtr,
    bytes: usize,
    handle: Option<AllocationHandle>,
    mapped: bool,
    physical: Option<Resource>,
    mapping: Option<Resource>,
    credit: Option<Lease>,
}

impl<'ctx> PhysicalPage<'ctx> {
    fn create(arena: &Vmm<'ctx>, pointer: CuDevicePtr, credit: Option<Lease>) -> Result<Self> {
        let bytes = arena.plan.granularity;
        let mut handle = 0;
        // SAFETY: Caller holds this context current; output is writable, properties
        // have SDK layout, and bytes is the queried minimum allocation granularity.
        check_cuda(
            unsafe { (arena.api.create)(&mut handle, bytes, &arena.prop, 0) },
            "cuMemCreate",
        )?;
        let mut page = Self {
            context: arena.context,
            api: arena.api,
            pointer,
            bytes,
            handle: Some(handle),
            mapped: false,
            physical: arena
                .context
                .observe_acquired(ResourceKind::PhysicalAllocation),
            mapping: None,
            credit,
        };
        // SAFETY: The page owns handle, and pointer covers one unused, aligned page
        // of arena's reservation. Offset zero maps the entire physical allocation.
        check_cuda(
            unsafe { (page.api.map)(pointer, bytes, 0, handle, 0) },
            "cuMemMap",
        )
        .inspect_err(|error| page.context.observe_error("cuMemMap", error))?;
        page.mapped = true;
        page.mapping = page.context.observe_acquired(ResourceKind::Mapping);
        page.context
            .memory_accounting
            .allocate(Attribution::new(Category::TargetKv, bytes));
        let access = AccessDesc {
            location: arena.prop.location,
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: The whole page is mapped; descriptor is live for this call and
        // grants read/write access only to the context's exact device ordinal.
        check_cuda(
            unsafe { (page.api.set_access)(pointer, bytes, &access, 1) },
            "cuMemSetAccess",
        )?;
        Ok(page)
    }

    fn retire(&mut self, _drained: &DrainedContext<'_>) -> Result<()> {
        if let Some(handle) = self.handle {
            if self.mapped {
                // SAFETY: All work has drained; this is exactly the complete range
                // used by this page's one successful cuMemMap call.
                let result = unsafe { (self.api.unmap)(self.pointer, self.bytes) };
                self.context.observe_released(self.mapping.take(), result);
                check_cuda(result, "cuMemUnmap")?;
            }
            // SAFETY: This owner retains the valid create reference until here.
            // All mappings owned by it have been successfully unmapped above.
            let result = unsafe { (self.api.release)(handle) };
            self.context.observe_released(self.physical.take(), result);
            check_cuda(result, "cuMemRelease")?;
            self.handle = None;
            if self.mapped {
                self.context
                    .memory_accounting
                    .free(Attribution::new(Category::TargetKv, self.bytes));
                self.mapped = false;
            }
            // Only a successful unmap AND physical handle release refund credit.
            drop(self.credit.take());
        }
        Ok(())
    }
}

impl Drop for PhysicalPage<'_> {
    fn drop(&mut self) {
        if self.handle.is_some() {
            let drained = retire_or_abort(DrainedContext::new(self.context));
            retire_or_abort(self.retire(&drained));
        }
    }
}

/// A bounded virtual reservation with lazily mapped, uninitialized physical pages.
///
/// The context borrow keeps the driver library alive and makes this owner neither
/// Send nor Sync. Addresses never move, mappings never shrink, and physical pages
/// are never shared. Logical extent excludes the rounded reservation tail.
pub(in super::super) struct Vmm<'ctx> {
    context: &'ctx Context,
    api: VmmApi,
    prop: AllocationProp,
    pointer: CuDevicePtr,
    plan: PagePlan,
    pages: Vec<Option<PhysicalPage<'ctx>>>,
    mapped_bytes: usize,
    reservation: Option<Resource>,
}

impl<'ctx> Vmm<'ctx> {
    /// Reserve a stable address range without allocating device memory.
    /// Missing symbols and unsupported device/driver capabilities return errors.
    pub(in super::super) fn new(context: &'ctx Context, bytes: usize) -> Result<Self> {
        graph::ensure_driver_operation_allowed("reserve CUDA VMM memory")?;
        ensure!(
            bytes > 0,
            "CUDA VMM allocation size must be greater than zero"
        );
        ensure!(
            cfg!(all(target_os = "linux", target_pointer_width = "64")),
            "CUDA VMM requires the 64-bit Linux CUDA driver ABI"
        );
        let api = VmmApi::load(context)?;
        let prop = AllocationProp::for_device(context.info.ordinal);
        let _current = context.activate()?;
        let mut granularity = 0;
        // SAFETY: Both pointers reference live, correctly laid out host objects;
        // prop requests pinned device memory, no export handles and no flags.
        check_cuda(
            unsafe { (api.granularity)(&mut granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) },
            "cuMemGetAllocationGranularity",
        )?;
        let plan = PagePlan::new(bytes, granularity)?;
        let mut pages = Vec::new();
        pages.try_reserve_exact(plan.page_count())?;
        pages.resize_with(plan.page_count(), || None);
        let mut pointer = 0;
        // SAFETY: Nonzero rounded extent and power-of-two minimum granularity
        // satisfy the reservation alignment contract. Zero address is no hint.
        check_cuda(
            unsafe { (api.reserve)(&mut pointer, plan.reserved_bytes, granularity, 0, 0) },
            "cuMemAddressReserve",
        )?;
        // Establish ownership before any fallible validation of the returned address.
        let arena = Self {
            context,
            api,
            prop,
            pointer,
            plan,
            pages,
            mapped_bytes: 0,
            reservation: context.observe_acquired(ResourceKind::VirtualReservation),
        };
        ensure!(
            pointer != 0,
            "cuMemAddressReserve returned a null device address"
        );
        ensure!(
            pointer.is_multiple_of(u64::try_from(granularity)?),
            "cuMemAddressReserve returned a misaligned device address"
        );
        checked_device_pointer_offset(pointer, arena.plan.reserved_bytes, "CUDA VMM reservation")?;
        Ok(arena)
    }

    /// Singleton callers share the same whole-request admission path.
    pub(in super::super) fn ensure_range(&mut self, offset: usize, bytes: usize) -> Result<()> {
        self.ensure_ranges(&[byte_range(offset, bytes)?])
    }

    /// Reserve all missing physical pages before the first driver allocation.
    /// Quota denial maps nothing. Driver errors retain successful pages/credits;
    /// unused reservation credit drops, but this is not an allocation rollback.
    pub(in super::super) fn ensure_ranges(&mut self, ranges: &[Range<usize>]) -> Result<()> {
        graph::ensure_driver_operation_allowed("map CUDA VMM memory")?;
        let mut reservation = reservation::Reservation::new(
            &self.plan,
            &self.pages,
            ranges,
            self.context.target_vmm_budget.as_ref(),
        )?;
        let _current = self.context.activate()?;
        for position in 0..reservation.indices.len() {
            let index = reservation.indices[position];
            let offset = index
                .checked_mul(self.plan.granularity)
                .context("CUDA VMM page offset overflows usize")?;
            let pointer = checked_device_pointer_offset(self.pointer, offset, "CUDA VMM page")?;
            let mapped_bytes = self
                .mapped_bytes
                .checked_add(self.plan.granularity)
                .context("CUDA VMM mapped byte count overflows usize")?;
            let credit = reservation.page_credit(self.plan.granularity)?;
            let page = PhysicalPage::create(self, pointer, credit)?;
            self.pages[index] = Some(page);
            self.mapped_bytes = mapped_bytes;
        }
        Ok(())
    }

    /// Validate bounds and physical backing before a parent-owned copy or read.
    /// This does not establish initialization, stream ordering, or graph lifetime.
    pub(in super::super) fn check_mapped(&self, range: Range<usize>) -> Result<()> {
        let pages = self.plan.pages(range)?;
        ensure!(
            missing_pages(&self.pages, pages).next().is_none(),
            "CUDA VMM range includes unmapped memory"
        );
        Ok(())
    }

    /// Base address for existing dense-offset kernel arguments; not a host pointer.
    pub(in super::super) fn pointer(&self) -> CuDevicePtr {
        self.pointer
    }

    /// Requested logical extent, excluding any physical-page tail padding.
    pub(in super::super) fn len(&self) -> usize {
        self.plan.bytes
    }

    /// Physical backing bytes, including mapped tail padding, never virtual size.
    pub(in super::super) fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    /// Host-only owner facts; granularity was queried from CUDA at construction.
    pub(in super::super) fn storage_report(&self) -> serde_json::Value {
        let budget = self
            .context
            .target_vmm_budget_usage()
            .map(|(limit, used)| serde_json::json!({"limit_bytes":limit,"used_bytes":used}));
        serde_json::json!({
            "page_granularity_bytes":self.plan.granularity,
            "mapped_bytes":self.mapped_bytes,
            "target_vmm_budget":budget,
        })
    }

    pub(in super::super) fn context(&self) -> &'ctx Context {
        self.context
    }

    pub(in super::super) fn belongs_to(&self, context: &Context) -> bool {
        std::ptr::eq(self.context, context)
    }

    pub(in super::super) fn mapped_ranges(&self) -> Vec<Range<usize>> {
        let mut ranges: Vec<Range<usize>> = Vec::new();
        for (index, page) in self.pages.iter().enumerate() {
            if page.is_none() {
                continue;
            }
            let start = index * self.plan.granularity;
            let end = (start + self.plan.granularity).min(self.plan.bytes);
            match ranges.last_mut() {
                Some(previous) if previous.end == start => previous.end = end,
                _ => ranges.push(start..end),
            }
        }
        ranges
    }

    pub(in super::super) fn zero_at(&self, offset: usize, bytes: usize) -> Result<()> {
        graph::ensure_driver_operation_allowed("zero CUDA VMM memory")?;
        self.check_mapped(byte_range(offset, bytes)?)?;
        if bytes == 0 {
            return Ok(());
        }
        let pointer = checked_device_pointer_offset(self.pointer, offset, "VMM zero")?;
        let memset = self
            .context
            .api
            .cu_memset_d8_v2
            .context("CUDA driver lacks cuMemsetD8_v2")?;
        let _current = self.context.activate()?;
        // SAFETY: The complete checked interval is mapped in this current device
        // context; no host pointer is formed, and completion precedes return.
        check_cuda(unsafe { memset(pointer, 0, bytes) }, "cuMemsetD8_v2 VMM")?;
        self.context.synchronize()
    }

    pub(in super::super) fn copy_from_buffer(
        &self,
        offset: usize,
        source: &super::Buffer<'_>,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        ensure!(
            source.belongs_to(self.context),
            "VMM source context mismatch"
        );
        self.check_mapped(byte_range(offset, bytes)?)?;
        super::check_transfer_range(source.len(), source_offset, bytes, "VMM buffer source")?;
        self.copy_addresses(offset, source.pointer(), source_offset, bytes)
    }

    pub(in super::super) fn copy_to_buffer(
        &self,
        offset: usize,
        destination: &super::Buffer<'_>,
        destination_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        ensure!(
            destination.belongs_to(self.context),
            "VMM destination context mismatch"
        );
        self.check_mapped(byte_range(offset, bytes)?)?;
        super::check_transfer_range(
            destination.len(),
            destination_offset,
            bytes,
            "VMM buffer destination",
        )?;
        copy(
            self.context,
            destination.pointer(),
            destination_offset,
            self.pointer,
            offset,
            bytes,
        )
    }

    pub(in super::super) fn copy_from_vmm(
        &self,
        offset: usize,
        source: &Vmm<'_>,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        ensure!(
            source.belongs_to(self.context) && source.pointer != self.pointer,
            "VMM copy needs distinct same-context owners"
        );
        self.check_mapped(byte_range(offset, bytes)?)?;
        source.check_mapped(byte_range(source_offset, bytes)?)?;
        self.copy_addresses(offset, source.pointer, source_offset, bytes)
    }

    fn copy_addresses(
        &self,
        offset: usize,
        source: CuDevicePtr,
        source_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        copy(
            self.context,
            self.pointer,
            offset,
            source,
            source_offset,
            bytes,
        )
    }

    pub(in super::super) fn upload_at(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        graph::ensure_driver_operation_allowed("upload CUDA VMM memory")?;
        self.check_mapped(byte_range(offset, bytes.len())?)?;
        if bytes.is_empty() {
            return Ok(());
        }
        let pointer = checked_device_pointer_offset(self.pointer, offset, "VMM upload")?;
        let _current = self.context.activate()?;
        // SAFETY: The checked range is physically mapped, the source is live and
        // immutable through this synchronous driver copy, and Context owns libcuda.
        check_cuda(
            unsafe {
                (self.context.api.cu_memcpy_htod_v2)(pointer, bytes.as_ptr().cast(), bytes.len())
            },
            "cuMemcpyHtoD_v2 VMM",
        )
    }

    pub(in super::super) fn download_at(&self, offset: usize, bytes: &mut [u8]) -> Result<()> {
        graph::ensure_driver_operation_allowed("download CUDA VMM memory")?;
        self.check_mapped(byte_range(offset, bytes.len())?)?;
        if bytes.is_empty() {
            return Ok(());
        }
        let pointer = checked_device_pointer_offset(self.pointer, offset, "VMM download")?;
        let _current = self.context.activate()?;
        // SAFETY: The checked range is mapped and initialized by the caller;
        // mutable host output remains exclusively borrowed through synchronous copy.
        check_cuda(
            unsafe {
                (self.context.api.cu_memcpy_dtoh_v2)(
                    bytes.as_mut_ptr().cast(),
                    pointer,
                    bytes.len(),
                )
            },
            "cuMemcpyDtoH_v2 VMM",
        )
    }
}

fn copy(
    context: &Context,
    destination: CuDevicePtr,
    destination_offset: usize,
    source: CuDevicePtr,
    source_offset: usize,
    bytes: usize,
) -> Result<()> {
    graph::ensure_driver_operation_allowed("copy CUDA VMM memory")?;
    if bytes == 0 {
        return Ok(());
    }
    let destination =
        checked_device_pointer_offset(destination, destination_offset, "VMM copy destination")?;
    let source = checked_device_pointer_offset(source, source_offset, "VMM copy source")?;
    let _current = context.activate()?;
    // SAFETY: Safe callers prove complete mapped ranges and distinct allocation
    // ownership in this context. Both owners remain borrowed through synchronous copy.
    check_cuda(
        unsafe { (context.api.cu_memcpy_dtod_v2)(destination, source, bytes) },
        "cuMemcpyDtoD_v2 VMM",
    )
}

impl Drop for Vmm<'_> {
    fn drop(&mut self) {
        let drained = retire_or_abort(DrainedContext::new(self.context));
        for page in self.pages.iter_mut().flatten() {
            retire_or_abort(page.retire(&drained));
        }
        // SAFETY: Context drain preceded all unmaps/releases; the pointer and
        // size exactly match the successful reservation owned by this instance.
        let result = unsafe { (self.api.free)(self.pointer, self.plan.reserved_bytes) };
        self.context
            .observe_released(self.reservation.take(), result);
        retire_or_abort(check_cuda(result, "cuMemAddressFree"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn sdk_layout_matches_linux_64_bit_cuda_header() {
        assert_eq!((size_of::<c_int>(), size_of::<AllocationHandle>()), (4, 8));
        assert_eq!((size_of::<Location>(), align_of::<Location>()), (8, 4));
        assert_eq!(offset_of!(Location, kind), 0);
        assert_eq!(offset_of!(Location, id), 4);
        assert_eq!(
            (size_of::<AllocationFlags>(), align_of::<AllocationFlags>()),
            (8, 2)
        );
        assert_eq!(offset_of!(AllocationFlags, compression_type), 0);
        assert_eq!(offset_of!(AllocationFlags, gpu_direct_rdma_capable), 1);
        assert_eq!(offset_of!(AllocationFlags, usage), 2);
        assert_eq!(offset_of!(AllocationFlags, reserved), 4);
        assert_eq!(
            (size_of::<AllocationProp>(), align_of::<AllocationProp>()),
            (32, 8)
        );
        assert_eq!(offset_of!(AllocationProp, kind), 0);
        assert_eq!(offset_of!(AllocationProp, requested_handle_types), 4);
        assert_eq!(offset_of!(AllocationProp, location), 8);
        assert_eq!(offset_of!(AllocationProp, win32_handle_metadata), 16);
        assert_eq!(offset_of!(AllocationProp, flags), 24);
        assert_eq!((size_of::<AccessDesc>(), align_of::<AccessDesc>()), (12, 4));
        assert_eq!(offset_of!(AccessDesc, location), 0);
        assert_eq!(offset_of!(AccessDesc, flags), 8);
    }

    #[test]
    fn allocation_properties_preserve_nonzero_device_ordinal() {
        let prop = AllocationProp::for_device(7);
        assert_eq!((prop.kind, prop.requested_handle_types), (1, 0));
        assert_eq!((prop.location.kind, prop.location.id), (1, 7));
        assert!(prop.win32_handle_metadata.is_null());
        assert_eq!(prop.flags.compression_type, 0);
        assert_eq!(prop.flags.gpu_direct_rdma_capable, 0);
        assert_eq!(prop.flags.usage, 0);
        assert_eq!(prop.flags.reserved, [0; 4]);
    }

    #[test]
    fn aligned_range_does_not_include_adjacent_page() {
        let plan = PagePlan::new(32, 8).unwrap();
        assert_eq!(plan.pages(8..16).unwrap(), 1..2);
    }

    #[test]
    fn unaligned_range_includes_both_boundary_pages() {
        let plan = PagePlan::new(32, 8).unwrap();
        assert_eq!(plan.pages(7..17).unwrap(), 0..3);
    }

    #[test]
    fn tail_rounding_preserves_logical_extent() {
        let plan = PagePlan::new(17, 8).unwrap();
        assert_eq!(
            (plan.bytes, plan.reserved_bytes, plan.page_count()),
            (17, 24, 3)
        );
        assert_eq!(plan.pages(16..17).unwrap(), 2..3);
        assert!(plan.pages(17..18).is_err());
    }

    #[test]
    fn zero_length_range_maps_nothing_even_inside_a_page() {
        let plan = PagePlan::new(17, 8).unwrap();
        for offset in [0, 3, 17] {
            assert!(plan.pages(offset..offset).unwrap().is_empty());
        }
        assert!(plan.pages(18..18).is_err());
    }

    #[test]
    fn invalid_geometry_and_rounding_overflow_are_rejected() {
        for (bytes, granularity) in [(0, 8), (8, 0), (8, 3), (usize::MAX, 8)] {
            assert!(PagePlan::new(bytes, granularity).is_err());
        }
        let plan = PagePlan::new(usize::MAX - 7, 8).unwrap();
        assert_eq!(plan.reserved_bytes, usize::MAX - 7);
    }

    #[test]
    fn range_overflow_and_reversed_bounds_are_rejected() {
        assert!(byte_range(usize::MAX, 1).is_err());
        assert_eq!(byte_range(usize::MAX, 0).unwrap(), usize::MAX..usize::MAX);
        let plan = PagePlan::new(32, 8).unwrap();
        let reversed = Range { start: 9, end: 8 };
        assert!(plan.pages(reversed).is_err());
        assert!(plan.pages(31..33).is_err());
    }

    #[test]
    fn repeated_range_has_no_missing_pages() {
        let plan = PagePlan::new(32, 8).unwrap();
        let mut slots = vec![None; plan.page_count()];
        let pages = plan.pages(7..17).unwrap();
        for index in missing_pages(&slots, pages.clone()).collect::<Vec<_>>() {
            slots[index] = Some(());
        }
        assert!(missing_pages(&slots, pages).next().is_none());
        assert_eq!(slots, vec![Some(()), Some(()), Some(()), None]);
    }

    #[test]
    fn overlapping_ranges_select_only_unmapped_holes() {
        let plan = PagePlan::new(40, 8).unwrap();
        let slots = [Some(()), None, Some(()), None, None];
        let missing = missing_pages(&slots, plan.pages(7..25).unwrap()).collect::<Vec<_>>();
        assert_eq!(missing, [1, 3]);
    }

    #[test]
    fn all_small_ranges_cover_exactly_their_intersecting_pages() {
        for bytes in 1..40 {
            let plan = PagePlan::new(bytes, 8).unwrap();
            for start in 0..=bytes {
                for end in start..=bytes {
                    let pages = plan.pages(start..end).unwrap();
                    for index in 0..plan.page_count() {
                        let intersects = start < end && index * 8 < end && (index + 1) * 8 > start;
                        assert_eq!(pages.contains(&index), intersects);
                    }
                }
            }
        }
    }
}
