//! Decode-mode teacher-forced scoring through `StreamForward`.
//!
//! Each window starts from a fresh session. The prefix through the first scored
//! row is prefilled in chunks of at most `max_rows`; every later scored row is a
//! one-token stream forward. The stream head returns the last row's BF16 logits,
//! and records are reduced on the host with the independent FP64 oracle, so
//! control and candidate scored through this path share head and reduction.
use super::super::{resident_model::Session, stream_forward::StreamForward};
use crate::{
    engine::teacher_scoring::{Record, TOP_K},
    row_logprob_topk_reference as reference,
};
use anyhow::{Context as _, Result, ensure};
use sha2::{Digest, Sha256};

pub(super) const RECORD_ARITHMETIC: &str =
    "stream BF16 head logits; host FP64 exp, sum and log, FP32 outputs";

pub(super) struct Window<'a> {
    pub(super) inputs: &'a [u32],
    pub(super) targets: &'a [u32],
    pub(super) first_row: usize,
}

impl<'a> Window<'a> {
    pub(super) fn new(tokens: &'a [u32], window: &super::Window) -> Self {
        Self {
            inputs: &tokens[window.input_begin..window.input_end],
            targets: &tokens[window.target_begin..window.target_end],
            first_row: window.first_row(),
        }
    }
}

pub(super) fn score(
    stream: &StreamForward<'_, '_, '_>,
    session: &mut Session<'_>,
    window: &Window<'_>,
    max_rows: usize,
    mut logit_hash: Option<&mut Sha256>,
) -> Result<Vec<Record>> {
    let mut logits = Some(prefill(stream, session, window, max_rows)?);
    let mut records = Vec::with_capacity(window.targets.len());
    for (index, &target) in window.targets.iter().enumerate() {
        if index > 0 {
            let input = window.inputs[window.first_row + index];
            logits = stream.forward(&[input], session, true)?.logits;
        }
        let row = logits.take().context("stream forward returned no logits")?;
        push(&mut records, &row, target, logit_hash.as_deref_mut())?;
    }
    Ok(records)
}

/// Prefill inputs through the first scored row in chunks of at most `max_rows`;
/// returns the first scored row's BF16 logits.
pub(super) fn prefill(
    stream: &StreamForward<'_, '_, '_>,
    session: &mut Session<'_>,
    window: &Window<'_>,
    max_rows: usize,
) -> Result<Vec<u16>> {
    let prefix = &window.inputs[..=window.first_row];
    let mut logits = None;
    for chunk in prefix.chunks(max_rows) {
        if chunk.as_ptr_range().end == prefix.as_ptr_range().end {
            logits = stream.forward(chunk, session, true)?.logits;
        } else {
            stream.prefill(chunk, session)?;
        }
    }
    logits.context("stream prefill returned no logits")
}

/// Hash one row's little-endian BF16 logits, then append its host-oracle record.
pub(super) fn push(
    records: &mut Vec<Record>,
    logits: &[u16],
    target: u32,
    logit_hash: Option<&mut Sha256>,
) -> Result<()> {
    if let Some(hash) = logit_hash {
        let mut bytes = [0_u8; 8192];
        for chunk in logits.chunks(bytes.len() / 2) {
            for (word, value) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                word.copy_from_slice(&value.to_le_bytes());
            }
            hash.update(&bytes[..chunk.len() * 2]);
        }
    }
    records.push(record(logits, target)?);
    Ok(())
}

fn record(logits: &[u16], target: u32) -> Result<Record> {
    let score = reference::score_row(logits, target).map_err(anyhow::Error::msg)?;
    ensure!(score.top_ids.len() == TOP_K, "vocabulary below top-k");
    let mut top_ids = [0_u32; TOP_K];
    let mut top_logprobs = [0_f32; TOP_K];
    for (slot, (&id, &logprob)) in score.top_ids.iter().zip(&score.top_logprobs).enumerate() {
        top_ids[slot] = id;
        top_logprobs[slot] = narrow(logprob);
    }
    Ok(Record {
        target,
        target_logprob: narrow(score.target_logprob),
        logsumexp: narrow(score.logsumexp),
        top_ids,
        top_logprobs,
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "records store FP32 by format; round-to-nearest narrowing is intended"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_logit_hash_preserves_all_little_endian_bytes_across_tail() {
        let logits = (0..8193)
            .map(|i| if i % 2 == 0 { 0x3f80_u16 } else { 0x8000_u16 })
            .collect::<Vec<_>>();
        let mut expected = Sha256::new();
        for value in &logits {
            expected.update(value.to_le_bytes());
        }
        let mut actual = Sha256::new();
        let mut records = Vec::new();
        push(&mut records, &logits, 0, Some(&mut actual)).unwrap();
        assert_eq!(actual.finalize(), expected.finalize());
        assert_eq!(records.len(), 1);
    }
}
