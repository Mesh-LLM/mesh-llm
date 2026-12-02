use core::arch::asm;

use super::{TILE_ELEMENTS, greedy_finish_row, greedy_tiles_row};

#[inline(always)]
fn row_index() -> usize {
    let row: u32;
    // SAFETY: Reads the calling CTA's row coordinate without accessing memory.
    unsafe { asm!("mov.u32 {row}, %ctaid.y;", row = out(reg32) row, options(nomem, nostack)) };
    row as usize
}

/// Run an independent tile selection for each contiguous BF16 logit row.
///
/// # Safety
/// Use one grid y slot per logit row. Grid x and block dimensions are those of
/// `greedy_bf16_tiles`. Every row owns `vocabulary` logits and one 16-byte record
/// per x CTA, with the same validity and lifetime requirements as the single-row entry.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn greedy_bf16_tiles_rows(
    logits: *const u16,
    partials: *mut u32,
    vocabulary: u32,
) {
    let row = row_index();
    let tiles = vocabulary.div_ceil(TILE_ELEMENTS);
    // SAFETY: The launch bounds grid y, and each row's partial records are disjoint.
    unsafe {
        greedy_tiles_row(
            logits.add(row * vocabulary as usize),
            partials.add(row * tiles as usize * 4),
            vocabulary,
        );
    }
}

/// Finish the tile reduction for each contiguous row of partials.
///
/// # Safety
/// Launch [1, rows, 1] x [128, 1, 1]. Each row in the grid owns `tile_count`
/// initialized partial records and one writable result record, under the same
/// validity and lifetime requirements as `greedy_bf16_finish`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn greedy_bf16_finish_rows(
    partials: *const u32,
    result: *mut u32,
    tile_count: u32,
) {
    let row = row_index();
    // SAFETY: The launch guarantees that each grid y selects disjoint, live records.
    unsafe {
        greedy_finish_row(
            partials.add(row * tile_count as usize * 4),
            result.add(row * 4),
            tile_count,
        );
    }
}
