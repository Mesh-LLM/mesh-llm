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
        let region = self.owner.layout.region(name)?;
        let end = region
            .offset
            .checked_add(region.length)
            .ok_or_else(|| anyhow!("CUDA workspace region `{name}` range overflows u64"))?;
        let allocation_bytes = u64::try_from(self.owner.allocation.len())
            .context("CUDA workspace allocation size does not fit the device pointer range")?;
        ensure!(
            end <= allocation_bytes,
            "CUDA workspace region `{name}` exceeds its backing allocation"
        );
        let pointer = self
            .owner
            .allocation
            .pointer()
            .checked_add(region.offset)
            .ok_or_else(|| anyhow!("CUDA workspace device pointer plus region offset overflows"))?;
        Ok(DeviceRegion {
            pointer,
            bytes: usize::try_from(region.length)
                .context("CUDA workspace region length does not fit usize")?,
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
