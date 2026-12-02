// SPDX-License-Identifier: Apache-2.0
// Original work for this crate; not derived from NInfer or any other source.
//! Proposal token of one native-MTP device token chain step.
//!
//! One thread turns the proposal head's greedy record (written earlier on the same
//! stream by `greedy_bf16_finish`) into the target token id the next draft step
//! embeds. It uses grid dependency control around u32 loads, compares and stores;
//! there is no floating-point arithmetic.

/// Record words: selected row, status, lowest nonfinite position, selected BF16 bits.
const RECORD_WORDS: usize = 4;
const NONE: u32 = u32::MAX;
/// `bits & 0x7f80 == 0x7f80` marks a nonfinite BF16 selection value.
const BF16_EXPONENT: u32 = 0x7f80;
/// Token written for a rejected record. It is inside every vocabulary, so the next
/// step's embedding (and its FP8 row gather) never reads out of range.
const PLACEHOLDER: u32 = 0;
/// Flag word: the id is `map[row]` of a finite in-range selection.
const ACCEPTED: u32 = 0;
/// Flag word: the record is not a finite in-range selection; the id is `PLACEHOLDER`.
const REJECTED: u32 = 1;

/// The selected row of a finite selection below `rows`, or `None`. The same
/// conditions as the host's `resident_greedy::selected_row` with `rows` as the
/// vocabulary: status 0, no nonfinite position, a finite 16-bit BF16 value.
#[inline(always)]
fn accepted_row(record: [u32; RECORD_WORDS], rows: u32) -> Option<u32> {
    let [row, status, position, bits] = record;
    let finite = status == 0
        && position == NONE
        && bits <= u32::from(u16::MAX)
        && bits & BF16_EXPONENT != BF16_EXPONENT;
    (finite && row < rows).then_some(row)
}

/// Write `id = map[row]` and flag `ACCEPTED` when the record is a finite selection
/// with `row < rows`; otherwise write `id = PLACEHOLDER` and flag `REJECTED`. With
/// every proposal logit nonfinite the record's row is `u32::MAX`, so the map is read
/// only behind the range check. The host rejects a flagged slot after the round's
/// batched readback with the same error as host selection.
///
/// # Safety
/// Launch [1,1,1] x [1,1,1]. `record` holds four u32 words written earlier on the
/// same stream; `map` holds `rows` u32 words; `id` and `flag` are one writable u32
/// word each. `id` and `flag` overlap neither each other nor `record` or `map`; all
/// are 4-byte aligned and live through completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_proposal_token(
    record: *const u32,
    map: *const u32,
    id: *mut u32,
    flag: *mut u32,
    rows: u32,
) {
    crate::grid_dependency::wait();
    // SAFETY: Launch contract: `record` holds four readable u32 words.
    let words = unsafe { [*record, *record.add(1), *record.add(2), *record.add(3)] };
    // SAFETY: The launch contract gives a live map and independent id/flag outputs.
    unsafe { publish(words, map, [id, flag], rows) };
    crate::grid_dependency::launch_dependents();
}

#[inline(always)]
unsafe fn publish(words: [u32; 4], map: *const u32, [id, flag]: [*mut u32; 2], rows: u32) {
    let (token, status) = match accepted_row(words, rows) {
        // SAFETY: `row < rows` and the launch contract gives `map` `rows` words.
        Some(row) => (unsafe { *map.add(row as usize) }, ACCEPTED),
        None => (PLACEHOLDER, REJECTED),
    };
    // SAFETY: Launch contract: `id` and `flag` are disjoint writable u32 words.
    unsafe {
        id.write(token);
        flag.write(status);
    }
}

/// Finish one proposal row and publish the mapped token before the next draft step.
///
/// # Safety
/// Launch [1,1,1] x [128,1,1]. `partials` holds ceil(rows / 1024) initialized
/// greedy tile records. The record, map, id, and flag obey
/// `native_mtp_proposal_token`'s alignment, disjointness, and lifetime rules;
/// the record is writable here and need not be initialized.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_greedy_finish(
    partials: *const u32,
    record: *mut u32,
    map: *const u32,
    id: *mut u32,
    flag: *mut u32,
    rows: u32,
) {
    // SAFETY: All input extents come from the validated proposal shape; only the
    // CTA leader writes its own record and independently allocated chain outputs.
    unsafe {
        super::greedy_bf16::finish_selection(partials, rows.div_ceil(1024), |words| {
            record.cast::<[u32; 4]>().write(words);
            publish(words, map, [id, flag], rows);
        });
    }
}
