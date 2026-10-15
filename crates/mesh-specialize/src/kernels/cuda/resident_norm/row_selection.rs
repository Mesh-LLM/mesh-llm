use super::extents::matrix_extents;
use anyhow::{Context as _, Result, ensure};

/// Consecutive rows of a complete row-major BF16 source matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct Bf16RowRange {
    pub(in crate::kernels::cuda) source_rows: usize,
    pub(in crate::kernels::cuda) first_row: usize,
    pub(in crate::kernels::cuda) rows: usize,
}

pub(in crate::kernels::cuda::resident_norm) struct RowExtents {
    pub(in crate::kernels::cuda::resident_norm) rows: u32,
    pub(in crate::kernels::cuda::resident_norm) width: u32,
    pub(in crate::kernels::cuda::resident_norm) bf16_bytes: usize,
    pub(in crate::kernels::cuda::resident_norm) fp32_bytes: usize,
    source_bytes: usize,
    byte_offset: usize,
}

impl RowExtents {
    pub(in crate::kernels::cuda::resident_norm) fn new(
        source_bytes: usize,
        range: Bf16RowRange,
        width: usize,
    ) -> Result<Self> {
        let (_, bf16_bytes, fp32_bytes) = matrix_extents(range.rows, width)?;
        let end_row = range
            .first_row
            .checked_add(range.rows)
            .context("resident norm row range overflows usize")?;
        ensure!(
            end_row <= range.source_rows,
            "resident norm row range exceeds source rows"
        );
        let row_bytes = width
            .checked_mul(2)
            .context("resident norm row byte extent overflows usize")?;
        let expected_bytes = range
            .source_rows
            .checked_mul(row_bytes)
            .context("resident norm source byte extent overflows usize")?;
        ensure!(
            source_bytes == expected_bytes,
            "resident norm full source extent mismatch"
        );
        let byte_offset = range
            .first_row
            .checked_mul(row_bytes)
            .context("resident norm row byte offset overflows usize")?;
        let end_byte = byte_offset
            .checked_add(bf16_bytes)
            .context("resident norm selected byte extent overflows usize")?;
        ensure!(
            end_byte <= source_bytes,
            "resident norm rows exceed source bytes"
        );
        Ok(Self {
            rows: u32::try_from(range.rows)?,
            width: u32::try_from(width)?,
            bf16_bytes,
            fp32_bytes,
            source_bytes,
            byte_offset,
        })
    }

    pub(in crate::kernels::cuda::resident_norm) fn pointer(&self, base: u64) -> Result<u64> {
        checked_pointer_end(base, self.source_bytes, 2)?;
        let pointer = base
            .checked_add(u64::try_from(self.byte_offset)?)
            .context("resident norm selected device pointer overflows u64")?;
        checked_pointer_end(pointer, self.bf16_bytes, 2)?;
        Ok(pointer)
    }
}

pub(in crate::kernels::cuda::resident_norm) fn validate_contexts(
    norm_matches: bool,
    module_matches: bool,
    source_matches: bool,
) -> Result<()> {
    ensure!(norm_matches, "resident norm belongs to another context");
    ensure!(
        module_matches,
        "resident norm module belongs to another context"
    );
    ensure!(
        source_matches,
        "resident norm source belongs to another context"
    );
    Ok(())
}

pub(in crate::kernels::cuda::resident_norm) fn checked_pointer_end(
    pointer: u64,
    bytes: usize,
    alignment: u64,
) -> Result<u64> {
    ensure!(
        pointer != 0 && pointer.is_multiple_of(alignment),
        "resident norm device pointer is null or misaligned"
    );
    pointer
        .checked_add(u64::try_from(bytes)?)
        .context("resident norm device extent overflows u64")
}
