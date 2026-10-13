use crate::packages::qwen3_8_27b::native_mtp_views::BytePlane;
use anyhow::{Context, Result, ensure};
use std::ops::Range;

pub(super) fn parent_range(parent_bytes: u64, plane: &BytePlane) -> Result<()> {
    let end = plane
        .offset
        .checked_add(plane.bytes)
        .context("native MTP parent-relative range overflow")?;
    ensure!(
        end <= parent_bytes,
        "native MTP plane exceeds physical parent"
    );
    Ok(())
}

pub(super) fn device_pointer(base: u64, offset: u64) -> Result<u64> {
    base.checked_add(offset)
        .context("native MTP device pointer overflow")
}

pub(super) fn saved_view<'owner, View: PartialEq + 'owner, const N: usize>(
    saved: [&'owner View; N],
    requested: &View,
) -> Result<&'owner View> {
    saved_position(saved, requested).map(|(_, view)| view)
}

/// The saved view `requested` names, with its position in `saved`. A reference to
/// a saved view resolves by address; any other reference falls back to a full
/// metadata comparison, so equal clones still bind and changed views are rejected.
pub(super) fn saved_position<'owner, View: PartialEq + 'owner, const N: usize>(
    saved: [&'owner View; N],
    requested: &View,
) -> Result<(usize, &'owner View)> {
    saved
        .iter()
        .position(|view| std::ptr::eq(*view, requested))
        .or_else(|| saved.iter().position(|view| *view == requested))
        .map(|index| (index, saved[index]))
        .context("native MTP view is not a saved verified selection")
}

/// The parent-row run `start..start + rows.len()` when `rows` is exactly that
/// contiguous ascending run, else `None` (also for an empty map). Computed once
/// per saved view at load so launches compare a range instead of rescanning.
pub(super) fn contiguous_rows(rows: &[usize]) -> Option<Range<usize>> {
    let start = *rows.first()?;
    let end = start.checked_add(rows.len())?;
    rows.iter().copied().eq(start..end).then_some(start..end)
}

/// Whether a load-time `run` equals `expected`. An empty `expected` never matches,
/// since `contiguous_rows` records no run for an empty map.
pub(super) fn rows_match(run: Option<&Range<usize>>, expected: &Range<usize>) -> bool {
    !expected.is_empty() && run == Some(expected)
}
