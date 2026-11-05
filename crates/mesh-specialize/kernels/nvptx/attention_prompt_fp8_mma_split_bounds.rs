// SPDX-License-Identifier: Apache-2.0
//! Hoisted full/fringe key-tile boundary for the split-loop FP8 prompt producer. Pure integer
//! arithmetic, shared with host tests that compare it against v3's per-tile predicate.

/// End of the leading full key tiles of the partition `[start, stop)`.
///
/// v3 and vio treat tile `kb` as full when `q0 + 128 <= rows && (kb + 1) * 64 <= past + q0 + 1`
/// (`attention_prompt_fp8_mma_v3.rs:87`, `attention_prompt_fp8_mma_vio.rs:176`), i.e. when all
/// 128 query rows exist and `kb < (past + q0 + 1) / 64`. That is monotone in `kb`, so the full
/// tiles are exactly `[start, result)` and the fringe tiles `[result, stop)`. An empty
/// partition (`start >= stop`) returns `start`, which leaves both loops empty.
#[inline(always)]
pub(crate) fn full_end(rows: u32, past: u32, q0: u32, start: u32, stop: u32) -> u32 {
    if q0 + 128 > rows {
        return start;
    }
    ((past + q0 + 1) / 64).min(stop).max(start)
}
