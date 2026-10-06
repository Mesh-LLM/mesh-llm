//! Verify-mode teacher-forced scoring through `StreamForward`.
//!
//! Each window starts from a fresh session and prefills through the first scored
//! row exactly as decode mode does. The remaining scored inputs are then fed in
//! consecutive teacher-forced chunks of up to `VERIFY_CHUNK_ROWS` real input
//! tokens, the rows a fully accepted MTP round would feed, each through the
//! multi-row verify forward (small-T/SIMT projections at 2..=5 rows). A 1-row
//! tail uses the ordinary M=1 forward. Every row's full BF16 logits are
//! downloaded and reduced with the same host oracle as decode mode, so records
//! cover exactly the decode-mode targets in the same order.
use super::super::{resident_model::Session, stream_forward::StreamForward};
use super::{ScoreMode, stream};
use crate::engine::teacher_scoring::Record;
use anyhow::{Context as _, Result, ensure};
use sha2::Sha256;
use std::ops::Range;

/// Largest verify forward: the pending token plus four MTP proposals.
pub(super) const VERIFY_CHUNK_ROWS: usize = 5;

pub(super) const RECORD_ARITHMETIC: &str = "stream BF16 head logits; first scored row from the prefill, later rows from teacher-forced verify forwards of up to 5 rows (M=1 for 1-row tails), every row's full logits downloaded; host FP64 exp, sum and log, FP32 outputs";

/// Stream execution admits decode and verify; verify requires stream execution.
pub(super) fn validate_mode(use_stream: bool, mode: ScoreMode) -> Result<()> {
    let admitted = match mode {
        ScoreMode::Prefill => !use_stream,
        ScoreMode::Decode => true,
        ScoreMode::Verify => use_stream,
    };
    ensure!(
        admitted,
        "{}={} is not admitted with MESH_SPECIALIZE_EXECUTION={}: stream scoring requires decode or verify, and verify requires stream",
        super::SCORE_MODE_ENV,
        mode.name(),
        if use_stream { "stream" } else { "legacy" }
    );
    Ok(())
}

/// Stream arena rows: verify chunks need `VERIFY_CHUNK_ROWS` even when the
/// prefill chunk (`forward_rows`) is smaller, so `forward_rows` stays comparable
/// with decode-mode control runs.
pub(super) fn stream_rows(forward_rows: usize, mode: ScoreMode) -> usize {
    match mode {
        ScoreMode::Verify => forward_rows.max(VERIFY_CHUNK_ROWS),
        ScoreMode::Prefill | ScoreMode::Decode => forward_rows,
    }
}

/// Target-index ranges of the forwards after the prefill: target 0 comes from
/// the prefill; targets `1..scored` follow in consecutive chunks of at most
/// `rows`. Chunk `a..b` feeds window inputs `first_row + a..first_row + b`.
pub(super) fn plan_chunks(scored: usize, rows: usize) -> Vec<Range<usize>> {
    (1..scored)
        .step_by(rows.max(1))
        .map(|start| start..(start + rows.max(1)).min(scored))
        .collect()
}

pub(super) fn score(
    forward: &StreamForward<'_, '_, '_>,
    session: &mut Session<'_>,
    window: &stream::Window<'_>,
    prefill_rows: usize,
    mut logit_hash: Option<&mut Sha256>,
) -> Result<Vec<Record>> {
    let first = stream::prefill(forward, session, window, prefill_rows)?;
    let first_target = *window.targets.first().context("window has no targets")?;
    let mut records = Vec::with_capacity(window.targets.len());
    stream::push(
        &mut records,
        &first,
        first_target,
        logit_hash.as_deref_mut(),
    )?;
    for chunk in plan_chunks(window.targets.len(), VERIFY_CHUNK_ROWS) {
        let inputs = &window.inputs[window.first_row + chunk.start..window.first_row + chunk.end];
        let rows = if let [input] = inputs {
            vec![
                forward
                    .forward(&[*input], session, true)?
                    .logits
                    .context("stream forward returned no logits")?,
            ]
        } else {
            forward.forward_verify_logits(inputs, session)?
        };
        ensure!(
            rows.len() == chunk.len(),
            "verify logits row count mismatch"
        );
        for (logits, &target) in rows.iter().zip(&window.targets[chunk]) {
            stream::push(&mut records, logits, target, logit_hash.as_deref_mut())?;
        }
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::super::{ScoreMode, parse_score_mode, window_execution_plan};
    use super::{VERIFY_CHUNK_ROWS, plan_chunks, stream_rows, validate_mode};
    use crate::engine::teacher_scoring::plan_windows;
    use std::env::VarError;

    #[test]
    fn chunks_cover_every_target_after_the_prefill_once_in_order() {
        for (scored, expected_chunks) in [(1, 0), (2, 1), (5, 1), (6, 1), (256, 51)] {
            let chunks = plan_chunks(scored, VERIFY_CHUNK_ROWS);
            assert_eq!(chunks.len(), expected_chunks, "scored {scored}");
            let mut covered = vec![0];
            for chunk in &chunks {
                assert!((1..=VERIFY_CHUNK_ROWS).contains(&chunk.len()));
                covered.extend(chunk.clone());
            }
            assert_eq!(covered, (0..scored).collect::<Vec<_>>(), "scored {scored}");
        }
        let single = plan_chunks(2, 5);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0], 1..2);
        assert_eq!(plan_chunks(7, 5), [1..6, 6..7]);
        assert_eq!(plan_chunks(9, 5), [1..6, 6..9]);
    }

    #[test]
    fn chunk_inputs_feed_the_decode_mode_input_rows() {
        let tokens: Vec<u32> = (0..700).collect();
        for window in plan_windows(tokens.len(), 512, 256).unwrap() {
            let inputs = &tokens[window.input_begin..window.input_end];
            let decode = window_execution_plan(&window, ScoreMode::Decode);
            let fed = plan_chunks(window.scored(), VERIFY_CHUNK_ROWS)
                .into_iter()
                .flat_map(|chunk| {
                    &inputs[window.first_row() + chunk.start..window.first_row() + chunk.end]
                })
                .copied()
                .collect::<Vec<_>>();
            let expected = decode
                .decode_input_rows
                .map(|row| inputs[row])
                .collect::<Vec<_>>();
            assert_eq!(fed, expected);
        }
    }

    #[test]
    fn verify_arena_admits_five_rows_without_changing_prefill_chunks() {
        assert_eq!(stream_rows(1, ScoreMode::Verify), VERIFY_CHUNK_ROWS);
        assert_eq!(stream_rows(512, ScoreMode::Verify), 512);
        assert_eq!(stream_rows(1, ScoreMode::Decode), 1);
        assert_eq!(stream_rows(3, ScoreMode::Prefill), 3);
    }

    #[test]
    fn verify_mode_parses_and_requires_stream_execution() {
        assert_eq!(
            parse_score_mode(Ok("verify".into())).unwrap(),
            ScoreMode::Verify
        );
        assert!(parse_score_mode(Ok("Verify".into())).is_err());
        assert_eq!(ScoreMode::Verify.name(), "verify");
        assert!(validate_mode(true, ScoreMode::Verify).is_ok());
        assert!(validate_mode(false, ScoreMode::Verify).is_err());
        assert!(validate_mode(true, ScoreMode::Decode).is_ok());
        assert!(validate_mode(false, ScoreMode::Decode).is_ok());
        assert!(validate_mode(true, ScoreMode::Prefill).is_err());
        assert!(validate_mode(false, ScoreMode::Prefill).is_ok());
        assert!(matches!(
            parse_score_mode(Err(VarError::NotPresent)),
            Ok(ScoreMode::Prefill)
        ));
    }
}
