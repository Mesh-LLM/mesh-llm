//! Hidden-buffer slices passed to the resident scorer, independent of prefill.
use std::ops::Range;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ScoreBatch {
    pub hidden: Range<usize>,
    pub first_row: usize,
    pub targets: Range<usize>,
}

pub(crate) fn plan(rows: usize, scored: Range<usize>, batch_rows: usize) -> Vec<ScoreBatch> {
    if rows <= 2048 {
        return vec![ScoreBatch {
            hidden: 0..rows,
            first_row: scored.start,
            targets: 0..scored.len(),
        }];
    }
    scored
        .clone()
        .step_by(batch_rows)
        .map(|start| {
            let end = (start + batch_rows).min(scored.end);
            ScoreBatch {
                hidden: start..end,
                first_row: 0,
                targets: start - scored.start..end - scored.start,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ScoreBatch, plan};
    use crate::engine::teacher_scoring::plan_windows;

    fn assert_long_window_calls(context: usize, stride: usize, batch_rows: usize) {
        // Given overlapping windows, a partial tail, and both hidden layouts.
        let tokens = 20_003;
        let windows = plan_windows(tokens, context, stride).unwrap();
        for compact in [false, true] {
            // When planning the actual resident scorer calls.
            let mut positions = Vec::new();
            for window in &windows {
                let (rows, first) = if compact {
                    (window.scored(), 0)
                } else {
                    (window.input_end - window.input_begin, window.first_row())
                };
                for batch in plan(rows, first..first + window.scored(), batch_rows) {
                    // Then each call satisfies the scorer's buffer/target contract.
                    assert!(
                        (1..=2048).contains(&batch.hidden.len()),
                        "context={context}, stride={stride}, chunk={batch_rows}: scorer rows={}",
                        batch.hidden.len()
                    );
                    assert!(!batch.targets.is_empty());
                    assert!(batch.first_row + batch.targets.len() <= batch.hidden.len());
                    assert_eq!(
                        batch.hidden.start + batch.first_row,
                        first + batch.targets.start
                    );
                    positions.extend(batch.targets.map(|i| window.target_begin + i));
                }
            }
            // Then every scored position appears exactly once, in NLL order.
            assert_eq!(positions, (1..tokens).collect::<Vec<_>>());
        }
    }

    #[test]
    fn long_window_4096_2048_when_chunk_512() {
        assert_long_window_calls(4096, 2048, 512);
    }

    #[test]
    fn long_window_4096_2048_when_chunk_2048() {
        assert_long_window_calls(4096, 2048, 2048);
    }

    #[test]
    fn long_window_8192_4096_when_chunk_512() {
        assert_long_window_calls(8192, 4096, 512);
    }

    #[test]
    fn long_window_8192_4096_when_chunk_2048() {
        assert_long_window_calls(8192, 4096, 2048);
    }

    #[test]
    fn scorer_calls_stay_unchanged_when_windows_are_short() {
        // Given short, full, overlapping, and single-target tail windows.
        for tokens in [2, 7, 511, 512, 513, 700] {
            for window in plan_windows(tokens, 512, 256).unwrap() {
                for batch_rows in [1, 512, 2048] {
                    let rows = window.input_end - window.input_begin;
                    let first = window.first_row();
                    // When planning prefill and compact decode scorer calls.
                    for (rows, first) in [(rows, first), (window.scored(), 0)] {
                        let calls = plan(rows, first..first + window.scored(), batch_rows);
                        // Then the original buffer, offset, and targets are retained.
                        assert_eq!(
                            calls,
                            [ScoreBatch {
                                hidden: 0..rows,
                                first_row: first,
                                targets: 0..window.scored(),
                            }]
                        );
                    }
                }
            }
        }
    }
}
