//! Context-owned CUDA storage for a finalized reusable scratch layout.

use crate::engine::workspace::WorkspaceLayout;
use anyhow::{Context as _, Result, anyhow, ensure};
use std::marker::PhantomData;

use super::{
    device_view::{self, ByteRange, DeviceWrite},
    driver::{
        Buffer, Context,
        graph::{self, Stream},
    },
};

/// One CUDA allocation for a fixed, checked scratch layout.
pub(super) struct ResidentWorkspace<'ctx> {
    context: &'ctx Context,
    allocation: Buffer<'ctx>,
    layout: WorkspaceLayout,
    poisoned: bool,
}

impl<'ctx> ResidentWorkspace<'ctx> {
    /// Allocate the exact high-water size of `layout` in `context`.
    pub(super) fn new(context: &'ctx Context, layout: WorkspaceLayout) -> Result<Self> {
        ensure!(
            layout.high_water_bytes() > 0 && layout.high_water_bytes() <= layout.capacity_bytes(),
            "workspace layout has invalid high-water or capacity accounting"
        );
        let allocation = Buffer::new(context, layout.high_water_bytes())?;
        ensure!(
            allocation.len() == layout.high_water_bytes(),
            "CUDA workspace allocation size differs from its finalized layout"
        );
        Ok(Self {
            context,
            allocation,
            layout,
            poisoned: false,
        })
    }

    /// Begin exclusive use of this arena for one sequence of device operations.
    pub(super) fn begin_step(&mut self) -> Result<WorkspaceStep<'_, 'ctx>> {
        ensure!(
            !self.poisoned,
            "CUDA workspace is poisoned and cannot be reused"
        );
        Ok(WorkspaceStep {
            owner: self,
            closed: false,
            stream: None,
        })
    }

    /// Begin a non-capturing explicit-stream lease. Producers on other streams
    /// must have completed before enqueue; this lease does not order external work.
    pub(super) fn begin_stream_step<'step>(
        &'step mut self,
        stream: &'step Stream<'ctx>,
    ) -> Result<WorkspaceStep<'step, 'ctx>> {
        graph::ensure_driver_operation_allowed("begin workspace stream lease")?;
        ensure!(
            !self.poisoned && stream.belongs_to(self.context),
            "invalid or poisoned stream workspace"
        );
        ensure!(
            !stream.is_capturing(),
            "workspace stream lease cannot capture"
        );
        Ok(WorkspaceStep {
            owner: self,
            closed: false,
            stream: Some(stream),
        })
    }

    pub(super) fn belongs_to(&self, context: &Context) -> bool {
        std::ptr::eq(self.context, context)
    }

    pub(super) fn layout(&self) -> &WorkspaceLayout {
        &self.layout
    }

    /// Copy one completed result into an owning buffer before the scratch is reused.
    pub(super) fn copy_region<'a>(&self, ctx: &'a Context, name: &str) -> Result<Buffer<'a>> {
        ensure!(
            !self.poisoned && std::ptr::eq(ctx, self.context),
            "invalid workspace result copy"
        );
        let region = self.layout.region(name)?;
        let result = Buffer::new(ctx, usize::try_from(region.length)?)?;
        result.copy_from_at(
            0,
            &self.allocation,
            usize::try_from(region.offset)?,
            result.len(),
        )?;
        Ok(result)
    }
    /// Resolve a planned region once; the layout and allocation never change for the
    /// life of this workspace, so the span stays valid for every later lease.
    pub(super) fn resolve(&self, name: &str) -> Result<RegionSpan> {
        let region = self.layout.region(name)?;
        resolve_span(name, region.offset, region.length, self.allocation.len())
    }

    /// Read a completed resolved region into caller storage of exactly its length,
    /// never during an active mutable lease.
    pub(super) fn read_span(&self, span: RegionSpan, bytes: &mut [u8]) -> Result<()> {
        ensure!(!self.poisoned, "cannot read poisoned workspace");
        ensure!(
            bytes.len() == span.bytes && span.end()? <= self.allocation.len(),
            "workspace span readback extent mismatch"
        );
        self.allocation.download_at(span.offset, bytes)
    }

    /// Read completed scratch for diagnostics, never during an active mutable lease.
    pub(super) fn read_region(&self, name: &str) -> Result<Vec<u8>> {
        ensure!(!self.poisoned, "cannot read poisoned workspace");
        let region = self.layout.region(name)?;
        let mut bytes = vec![0; usize::try_from(region.length)?];
        self.allocation
            .download_at(usize::try_from(region.offset)?, &mut bytes)?;
        Ok(bytes)
    }

    pub(super) fn is_poisoned(&self) -> bool {
        self.poisoned
    }
}

/// Mutable-borrow lease held until all work using the workspace has completed.
pub(super) struct WorkspaceStep<'workspace, 'ctx> {
    owner: &'workspace mut ResidentWorkspace<'ctx>,
    closed: bool,
    stream: Option<&'workspace Stream<'ctx>>,
}

impl<'workspace, 'ctx> WorkspaceStep<'workspace, 'ctx> {
    /// Borrow a checked, non-owning device view for one planned region.
    pub(super) fn region(&self, name: &str) -> Result<DeviceRegion<'_, 'ctx>> {
        self.span(self.owner.resolve(name)?)
    }

    /// Borrow a region resolved earlier by `ResidentWorkspace::resolve`, without a
    /// name lookup. The extent is rechecked against this workspace's allocation.
    pub(super) fn span(&self, span: RegionSpan) -> Result<DeviceRegion<'_, 'ctx>> {
        ensure!(
            span.end()? <= self.owner.allocation.len(),
            "CUDA workspace span exceeds its backing allocation"
        );
        let pointer = self
            .owner
            .allocation
            .pointer()
            .checked_add(u64::try_from(span.offset)?)
            .ok_or_else(|| anyhow!("CUDA workspace device pointer plus region offset overflows"))?;
        Ok(DeviceRegion {
            pointer,
            bytes: span.bytes,
            _workspace: PhantomData,
        })
    }

    /// Borrow every named output together. Named extents and the complete partition
    /// are checked before returning any view; the step cannot complete while borrowed.
    pub(super) fn write_regions<const N: usize>(
        &mut self,
        names: [&str; N],
    ) -> Result<[DeviceWrite<'_, 'ctx>; N]> {
        let requests = names
            .map(|name| {
                let region = self.owner.layout.region(name)?;
                Ok(ByteRange {
                    offset: usize::try_from(region.offset)?,
                    bytes: usize::try_from(region.length)?,
                    alignment: 4,
                })
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let requests: [ByteRange; N] = requests
            .try_into()
            .map_err(|_| anyhow!("workspace view count mismatch"))?;
        device_view::partition(&mut self.owner.allocation, requests)
    }

    fn drain(&self) -> Result<()> {
        match self.stream {
            Some(stream) => stream.synchronize(),
            None => self.owner.context.synchronize(),
        }
    }

    /// Complete the selected stream or legacy context before arena reuse.
    pub(super) fn complete(mut self) -> Result<()> {
        match self.drain() {
            Ok(()) => {
                self.closed = true;
                Ok(())
            }
            Err(error) => {
                self.owner.poisoned = true;
                Err(error.context("completing CUDA workspace step"))
            }
        }
    }

    /// Close a legacy-stream lease without a drain when the context pool is on.
    /// Every later lease of this arena launches on the same legacy stream, so its
    /// work runs after this step's; results left in caller memory are read later
    /// by a stream-ordered download. Without the pool, and for explicit-stream
    /// leases, this drains like `complete`.
    pub(super) fn complete_unless_pooled(mut self) -> Result<()> {
        if self.stream.is_some() {
            return self.complete();
        }
        match self.owner.context.synchronize_unless_pooled() {
            Ok(()) => {
                self.closed = true;
                Ok(())
            }
            Err(error) => {
                self.owner.poisoned = true;
                Err(error.context("completing CUDA workspace step"))
            }
        }
    }
}

impl Drop for WorkspaceStep<'_, '_> {
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        self.owner.poisoned = true;
        if let Err(error) = self.drain() {
            tracing::warn!(error = %error, "failed to drain incomplete CUDA workspace step");
        }
    }
}

/// A planned region's checked byte range inside one workspace allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RegionSpan {
    offset: usize,
    bytes: usize,
}

impl RegionSpan {
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    fn end(&self) -> Result<usize> {
        self.offset
            .checked_add(self.bytes)
            .context("CUDA workspace span end overflows usize")
    }
}

/// Check a planned region against the allocation that backs it.
fn resolve_span(
    name: &str,
    offset: u64,
    length: u64,
    allocation_bytes: usize,
) -> Result<RegionSpan> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| anyhow!("CUDA workspace region `{name}` range overflows u64"))?;
    let allocation_bytes = u64::try_from(allocation_bytes)
        .context("CUDA workspace allocation size does not fit the device pointer range")?;
    ensure!(
        end <= allocation_bytes,
        "CUDA workspace region `{name}` exceeds its backing allocation"
    );
    Ok(RegionSpan {
        offset: usize::try_from(offset)
            .context("CUDA workspace region offset does not fit usize")?,
        bytes: usize::try_from(length)
            .context("CUDA workspace region length does not fit usize")?,
    })
}

/// Checked device address and byte length, valid only while its workspace step is borrowed.
pub(super) struct DeviceRegion<'step, 'ctx> {
    pointer: u64,
    bytes: usize,
    _workspace: PhantomData<&'step ResidentWorkspace<'ctx>>,
}

impl DeviceRegion<'_, '_> {
    /// Raw CUDA pointer for kernel argument construction; retain it only within the active lease.
    pub(super) fn pointer(&self) -> u64 {
        self.pointer
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{RegionSpan, resolve_span};
    use crate::engine::workspace::WorkspaceLayout;

    #[test]
    fn resolves_planned_regions_once_against_the_allocation() {
        let layout = WorkspaceLayout::new(8192, [("a".into(), 48), ("result".into(), 16)]).unwrap();
        let bytes = layout.high_water_bytes();
        let span = |name: &str| {
            let region = layout.region(name).unwrap();
            resolve_span(name, region.offset, region.length, bytes).unwrap()
        };
        assert_eq!(
            span("a"),
            RegionSpan {
                offset: 0,
                bytes: 48
            }
        );
        let result = span("result");
        assert_eq!(result.bytes(), 16);
        assert_eq!(result.offset, 256);
        assert_eq!(result.end().unwrap(), 272);
        // A cached span is a plain copy: resolving again yields the same range.
        assert_eq!(span("result"), result);
    }

    #[test]
    fn rejects_spans_outside_or_overflowing_the_allocation() {
        assert!(resolve_span("r", 256, 16, 271).is_err());
        assert!(resolve_span("r", 256, 16, 272).is_ok());
        assert!(resolve_span("r", u64::MAX, 1, usize::MAX).is_err());
    }
}
