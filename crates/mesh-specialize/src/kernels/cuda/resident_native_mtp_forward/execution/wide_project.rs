//! Row windows for the wide hidden-only draft path.
//!
//! Five or more rows run as one windowed Q8 launch and never reach this module.
//! For fewer than five rows the native Q8 projection and FC kernels have no
//! matching width, so each row runs a T1 launch and the results are stitched
//! into one `[rows, output]` BF16 buffer. `windows` still plans T5 windows for
//! five or more rows (a short tail re-runs the last full window); only its tests
//! use that branch now.
use super::super::BF16_BYTES;
use crate::kernels::cuda::{
    driver::{Buffer, Context},
    resident_speculation::copy_hidden_rows,
};
use anyhow::{Context as _, Result, ensure};

/// Rows of one T5 Q8 kernel launch.
const TOKENS: usize = 5;

/// One kernel launch over rows `start..start + tokens`, of which `keep` rows
/// starting `skip` rows in are written to the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Window {
    pub(super) start: usize,
    pub(super) tokens: usize,
    skip: usize,
    keep: usize,
}

impl Window {
    fn first_kept(self) -> usize {
        self.start + self.skip
    }
}

/// Launch windows covering `rows` rows exactly once each.
pub(super) fn windows(rows: usize) -> Vec<Window> {
    if rows < TOKENS {
        return (0..rows)
            .map(|row| Window {
                start: row,
                tokens: 1,
                skip: 0,
                keep: 1,
            })
            .collect();
    }
    (0..rows)
        .step_by(TOKENS)
        .map(|first| {
            let remaining = rows - first;
            if remaining >= TOKENS {
                Window {
                    start: first,
                    tokens: TOKENS,
                    skip: 0,
                    keep: TOKENS,
                }
            } else {
                Window {
                    start: rows - TOKENS,
                    tokens: TOKENS,
                    skip: TOKENS - remaining,
                    keep: remaining,
                }
            }
        })
        .collect()
}

/// BF16 row widths of a windowed projection.
#[derive(Clone, Copy)]
pub(super) struct Widths {
    pub(super) input: usize,
    pub(super) output: usize,
}

/// The stitched output of a windowed projection over `rows` input rows.
pub(super) struct Rows<'a> {
    output: Buffer<'a>,
    widths: Widths,
    rows: usize,
}

impl<'a> Rows<'a> {
    pub(super) fn new(context: &'a Context, widths: Widths, rows: usize) -> Result<Self> {
        ensure!(rows > 0, "wide projection needs at least one row");
        let bytes = rows
            .checked_mul(widths.output)
            .and_then(|elements| elements.checked_mul(BF16_BYTES))
            .context("wide projection output extent overflow")?;
        Ok(Self {
            output: Buffer::new(context, bytes)?,
            widths,
            rows,
        })
    }

    /// The input rows of `window`, copied into their own buffer.
    pub(super) fn chunk<'c>(
        &self,
        context: &'c Context,
        input: &Buffer<'_>,
        window: Window,
    ) -> Result<Buffer<'c>> {
        copy_hidden_rows(
            context,
            input,
            self.rows,
            window.start,
            window.tokens,
            self.widths.input,
        )
    }

    /// Copy the kept rows of one window's kernel output into place.
    pub(super) fn store(&self, window: Window, part: &Buffer<'_>) -> Result<()> {
        let row_bytes = self.widths.output * BF16_BYTES;
        self.output.copy_from_at(
            window.first_kept() * row_bytes,
            part,
            window.skip * row_bytes,
            window.keep * row_bytes,
        )
    }

    pub(super) fn finish(self) -> Buffer<'a> {
        self.output
    }
}

#[cfg(test)]
mod tests {
    use super::{Window, windows};

    fn window(start: usize, tokens: usize, skip: usize, keep: usize) -> Window {
        Window {
            start,
            tokens,
            skip,
            keep,
        }
    }

    #[test]
    fn short_tail_reruns_the_last_full_window_and_keeps_only_new_rows() {
        let planned = windows(12);
        assert_eq!(
            planned,
            [window(0, 5, 0, 5), window(5, 5, 0, 5), window(7, 5, 3, 2)]
        );
        assert_eq!(planned[2].first_kept(), 10);
    }

    #[test]
    fn exact_multiples_have_no_overlap() {
        assert_eq!(windows(5), [window(0, 5, 0, 5)]);
        assert_eq!(windows(10).len(), 2);
    }

    #[test]
    fn fewer_than_five_rows_run_one_row_at_a_time() {
        assert_eq!(
            windows(3),
            [window(0, 1, 0, 1), window(1, 1, 0, 1), window(2, 1, 0, 1)]
        );
    }

    #[test]
    fn every_row_is_kept_exactly_once() {
        for rows in [1, 4, 5, 6, 9, 64, 2047, 2048] {
            let mut kept = vec![0_u8; rows];
            for planned in windows(rows) {
                for count in &mut kept[planned.first_kept()..planned.first_kept() + planned.keep] {
                    *count += 1;
                }
            }
            assert!(kept.iter().all(|&count| count == 1), "rows {rows}");
        }
    }
}
