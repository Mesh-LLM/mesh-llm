use anyhow::{Result, ensure};

use super::{arithmetic::decode, validation::extent};

/// Independent BF16 projected rows, not convolution results.
pub struct HistoryInput<'a> {
    /// BF16 `[3, width]` ordered oldest to newest.
    pub initial: &'a [u16],
    /// BF16 `[rows, width]` projected rows in chronological order.
    pub projected: &'a [u16],
    pub rows: usize,
    pub width: usize,
}

/// Return the last three rows of `[H0, p0, ..., p(prefix-1)]` for every prefix.
///
/// This checks shifting only, not projection or convolution arithmetic.
///
/// # Errors
/// Rejects rows outside 1..=5, width outside 1..=49152, incorrect checked
/// extents, and nonfinite BF16 words. Prefix zero copies H0 exactly.
pub fn history_prefixes(input: &HistoryInput<'_>) -> Result<Vec<Vec<u16>>> {
    ensure!((1..=5).contains(&input.rows), "history rows must be 1..=5");
    ensure!(
        (1..=49152).contains(&input.width),
        "history width must be 1..=49152"
    );
    let history_len = extent(3, input.width)?;
    let projected_len = extent(input.rows, input.width)?;
    ensure!(input.initial.len() == history_len, "H0 extent mismatch");
    ensure!(
        input.projected.len() == projected_len,
        "projected extent mismatch"
    );
    for (label, words) in [("H0", input.initial), ("projected", input.projected)] {
        for (index, &word) in words.iter().enumerate() {
            ensure!(
                decode(word).is_finite(),
                "nonfinite {label} row={} column={}",
                index / input.width,
                index % input.width
            );
        }
    }
    let mut prefixes = Vec::with_capacity(input.rows + 1);
    for prefix in 0..=input.rows {
        let mut history = Vec::with_capacity(history_len);
        for concatenated_row in prefix..prefix + 3 {
            let source = if concatenated_row < 3 {
                &input.initial[concatenated_row * input.width..(concatenated_row + 1) * input.width]
            } else {
                let row = concatenated_row - 3;
                &input.projected[row * input.width..(row + 1) * input.width]
            };
            history.extend_from_slice(source);
        }
        prefixes.push(history);
    }
    Ok(prefixes)
}
