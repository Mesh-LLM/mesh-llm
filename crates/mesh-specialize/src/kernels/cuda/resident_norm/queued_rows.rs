//! Legacy-default-stream norm work retaining its dependencies until a context drain.

use self::completion::PendingRows;
use super::Norm;
use super::row_input::{Bf16RowRange, Bf16Rows, checked_pointer_end, validate_contexts};
use crate::kernels::cuda::driver::{Buffer, Context, Module};
use anyhow::{Context as _, Result};
use std::ffi::c_void;

#[path = "queued_rows/completion.rs"]
mod completion;

struct RowOwners<'borrow, 'weights, 'ctx> {
    context: &'ctx Context,
    source: Bf16Rows<'borrow, 'ctx>,
    norm: &'borrow Norm<'weights, 'ctx>,
    module: &'borrow Module<'ctx>,
}

struct RowStorage<'ctx> {
    normalized: Buffer<'ctx>,
    residual: Buffer<'ctx>,
    unrounded: Buffer<'ctx>,
    row_ids: Buffer<'ctx>,
}

/// A non-cloneable completion owner for a borrowed source row range.
///
/// Dropping this guard drains the context before any storage can enter the pool.
/// Keep it through downstream consumption of `normalized()`. Explicit-stream
/// producers must finish before enqueue; source writes must wait for completion.
#[must_use = "keep the guard until its normalized output has been consumed"]
pub(in crate::kernels::cuda) struct QueuedNormRows<'borrow, 'weights, 'ctx> {
    pending: PendingRows<RowOwners<'borrow, 'weights, 'ctx>, RowStorage<'ctx>>,
}

impl<'ctx> QueuedNormRows<'_, '_, 'ctx> {
    /// Borrow the output for legacy-stream consumers while retaining the guard.
    pub(in crate::kernels::cuda) fn normalized(&self) -> &Buffer<'ctx> {
        &self.pending.storage().normalized
    }

    /// Drain all submitted context work, then release the borrows and return output.
    /// A failed drain exits with the prototype's status 70 before releasing storage.
    pub(in crate::kernels::cuda) fn complete(self) -> Buffer<'ctx> {
        self.pending.complete().normalized
    }
}

/// Enqueue the unchanged six-pointer BF16 norm ABI on the legacy default stream.
///
/// # Safety
/// Source data must be initialized and any explicit-stream producer completed.
/// Do not overwrite source or weights until this guard completes. Consumers of
/// `normalized()` must use legacy-stream ordering or an explicit dependency.
/// If the guard is forgotten, its borrowed source, norm and module must still
/// outlive all submitted work; Rust permits `mem::forget` to bypass `Drop`.
/// Graph capture must remain inactive from entry until completion.
pub(super) unsafe fn enqueue<'borrow, 'weights, 'ctx>(
    norm: &'borrow Norm<'weights, 'ctx>,
    context: &'ctx Context,
    module: &'borrow Module<'ctx>,
    source: &'borrow Buffer<'ctx>,
    range: Bf16RowRange,
) -> Result<QueuedNormRows<'borrow, 'weights, 'ctx>> {
    validate_contexts(
        norm.belongs_to(context),
        module.belongs_to(context),
        source.belongs_to(context),
    )?;
    let source = Bf16Rows::new(source, range, norm.width)?;
    let weight_bytes = usize::try_from(source.extents.width)?
        .checked_mul(2)
        .context("resident norm weight extent overflows usize")?;
    checked_pointer_end(norm.weight, weight_bytes, 2)?;
    // Declared before the guard: host upload bytes survive error/unwind draining.
    let ids = super::super::extents::row_ids(range.rows)?;
    let row_ids = Buffer::new(context, ids.len())?;
    let normalized = Buffer::new(context, source.extents.bf16_bytes)?;
    let residual = Buffer::new(context, source.extents.bf16_bytes)?;
    let unrounded = Buffer::new(context, source.extents.fp32_bytes)?;
    checked_pointer_end(row_ids.pointer(), row_ids.len(), 4)?;
    checked_pointer_end(normalized.pointer(), normalized.len(), 2)?;
    checked_pointer_end(residual.pointer(), residual.len(), 2)?;
    checked_pointer_end(unrounded.pointer(), unrounded.len(), 4)?;
    let pending = PendingRows::new(
        RowOwners {
            context,
            source,
            norm,
            module,
        },
        |owners| owners.context.synchronize(),
        RowStorage {
            normalized,
            residual,
            unrounded,
            row_ids,
        },
    );
    let pending = pending.submit(|pending| {
        pending.storage().row_ids.upload(&ids)?;
        launch(pending)
    })?;
    Ok(QueuedNormRows { pending })
}

fn launch(pending: &PendingRows<RowOwners<'_, '_, '_>, RowStorage<'_>>) -> Result<()> {
    let owners = pending.owner();
    let storage = pending.storage();
    let mut pointers = [
        owners.source.pointer,
        storage.row_ids.pointer(),
        owners.norm.weight,
        storage.residual.pointer(),
        storage.normalized.pointer(),
        storage.unrounded.pointer(),
    ];
    let [table, ids, weight, residual, normalized, unrounded] = &mut pointers;
    let mut width = owners.source.extents.width;
    let mut epsilon = owners.norm.epsilon;
    let mut args: [*mut c_void; 8] = [
        std::ptr::from_mut(table).cast(),
        std::ptr::from_mut(ids).cast(),
        std::ptr::from_mut(weight).cast(),
        std::ptr::from_mut(residual).cast(),
        std::ptr::from_mut(normalized).cast(),
        std::ptr::from_mut(unrounded).cast(),
        std::ptr::from_mut(&mut width).cast(),
        std::ptr::from_mut(&mut epsilon).cast(),
    ];
    let function = owners.module.function("embedding_norm_bf16")?;
    // SAFETY: FFI arguments match the legacy ABI. Checked rows use local IDs;
    // aligned, disjoint allocations and borrowed owners survive the armed drain,
    // including launch/profile errors and unwind. The enqueue caller orders writes.
    unsafe { function.launch([owners.source.extents.rows, 1, 1], [256, 1, 1], 0, &mut args) }
}
