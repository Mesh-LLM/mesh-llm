//! Device-side greedy acceptance for one native-MTP speculative round.
//!
//! One thread compares the draft proposals in the arena token slot against the
//! verify forward's per-row greedy records and writes a 16-byte control block.
//! It contains no inline assembly and no floating-point arithmetic: only u32
//! loads, compares and stores, so it cannot change any existing kernel's result.

const RECORD_WORDS: usize = 4;
const MIN_ROWS: usize = 2;
const MAX_ROWS: usize = 5;
const NONE: u32 = u32::MAX;
/// `bits & 0x7f80 == 0x7f80` marks a nonfinite BF16 selection value.
const BF16_EXPONENT: u32 = 0x7f80;

/// The token of one greedy record, or `None` when the record is not a finite
/// selection. Mirrors `stream_forward::parse_selection` (record words:
/// token, status, nonfinite position, selected BF16 bits).
///
/// # Safety
/// `records` points at `row + 1` complete 16-byte records.
#[inline(always)]
unsafe fn selected_token(records: *const u32, row: usize, vocabulary: u32) -> Option<u32> {
    // SAFETY: The caller guarantees the record lies inside the result slot.
    let (token, status, position, bits) = unsafe {
        let record = records.add(row * RECORD_WORDS);
        (*record, *record.add(1), *record.add(2), *record.add(3))
    };
    let finite = status == 0
        && position == NONE
        && bits <= u32::from(u16::MAX)
        && bits & BF16_EXPONENT != BF16_EXPONENT;
    (finite && token < vocabulary).then_some(token)
}

#[inline(always)]
unsafe fn write_control(control: *mut u32, words: [u32; 4]) {
    // SAFETY: The caller guarantees `control` holds four writable u32 words.
    unsafe {
        for (index, word) in words.into_iter().enumerate() {
            *control.add(index) = word;
        }
    }
}

/// Greedy acceptance of `rows - 1` proposals against `rows` verify records.
///
/// Control words on success: `[accepted, correction, rollback_rows, stop_index]`
/// where `accepted` is the longest prefix with `tokens[r + 1] == selected[r]`,
/// `correction == selected[accepted]`, `rollback_rows` is 0 on full acceptance and
/// `accepted + 1` otherwise (the GDN rows to fold; the cursor rewinds to
/// `base + rollback_rows`), and `stop_index` is the first emitted index
/// `0..=accepted` whose token is in the stop table, or `u32::MAX`. A record that
/// is not a finite in-vocabulary selection (or `rows` outside `2..=5`) writes
/// `[u32::MAX, bad row, 0, u32::MAX]` instead; the host then re-reads the records
/// to report the same error as the host path.
///
/// # Safety
/// Launch [1,1,1] x [1,1,1]. `tokens` holds `rows` u32 words (pending token, then
/// proposals); `records` holds `rows` 16-byte greedy records written earlier on the
/// same stream; `stops` holds `stop_count` u32 words; `control` holds four u32
/// words. None of them overlap, all are 4-byte aligned and live through completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_round_control(
    tokens: *const u32,
    records: *const u32,
    stops: *const u32,
    control: *mut u32,
    rows: u32,
    vocabulary: u32,
    stop_count: u32,
) {
    let rows = rows as usize;
    if !(MIN_ROWS..=MAX_ROWS).contains(&rows) {
        // SAFETY: Launch contract: four writable control words.
        unsafe { write_control(control, [NONE, NONE, 0, NONE]) };
        return;
    }
    let mut selected = [0_u32; MAX_ROWS];
    for (row, slot) in selected.iter_mut().take(rows).enumerate() {
        // SAFETY: Launch contract: `rows` complete records.
        match unsafe { selected_token(records, row, vocabulary) } {
            Some(token) => *slot = token,
            None => {
                // SAFETY: Launch contract: four writable control words.
                unsafe { write_control(control, [NONE, row as u32, 0, NONE]) };
                return;
            }
        }
    }
    let mut accepted = rows - 1;
    for (row, token) in selected.iter().take(rows - 1).enumerate() {
        // SAFETY: Launch contract: `rows` token words and `row + 1 < rows`.
        let proposal = unsafe { *tokens.add(row + 1) };
        if proposal != *token {
            accepted = row;
            break;
        }
    }
    let mut stop_index = NONE;
    'emitted: for (index, token) in selected.iter().take(accepted + 1).enumerate() {
        for slot in 0..stop_count as usize {
            // SAFETY: Launch contract: `stop_count` stop words.
            if unsafe { *stops.add(slot) } == *token {
                stop_index = index as u32;
                break 'emitted;
            }
        }
    }
    let rollback_rows = if accepted == rows - 1 { 0 } else { accepted + 1 };
    // SAFETY: Launch contract: four writable control words.
    unsafe {
        write_control(
            control,
            [
                accepted as u32,
                selected[accepted],
                rollback_rows as u32,
                stop_index,
            ],
        );
    }
}
