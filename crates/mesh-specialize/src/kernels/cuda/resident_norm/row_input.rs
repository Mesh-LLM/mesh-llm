//! Checked BF16 row selection without taking ownership of the source allocation.

pub(in crate::kernels::cuda::resident_norm) use super::super::row_selection::{
    Bf16RowRange, RowExtents, checked_pointer_end, validate_contexts,
};
use crate::kernels::cuda::driver::Buffer;
use anyhow::Result;

pub(super) struct Bf16Rows<'source, 'ctx> {
    _source: &'source Buffer<'ctx>,
    pub(super) extents: RowExtents,
    pub(super) pointer: u64,
}

impl<'source, 'ctx> Bf16Rows<'source, 'ctx> {
    pub(super) fn new(
        source: &'source Buffer<'ctx>,
        range: Bf16RowRange,
        width: usize,
    ) -> Result<Self> {
        let extents = RowExtents::new(source.len(), range, width)?;
        let pointer = extents.pointer(source.pointer())?;
        Ok(Self {
            _source: source,
            extents,
            pointer,
        })
    }
}
