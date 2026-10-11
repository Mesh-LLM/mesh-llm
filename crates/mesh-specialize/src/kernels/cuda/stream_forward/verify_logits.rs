//! Opt-in per-row full logits for verify forwards (teacher-forced verify scoring).
//!
//! `head.values` holds one row of vocabulary logits, which the verify head
//! overwrites row by row. With `enable_verify_logits`, a `Head::EveryRowLogits`
//! forward runs the same per-row decode head as `Head::EveryRow` and, after each
//! row's head, enqueues a stream-ordered device copy of `head.values` into row
//! `r` of an owned `[VERIFY_ROWS, vocabulary]` BF16 buffer. No kernel changes;
//! the selection records are still written. These forwards are always eager
//! (never captured or replayed) and never write the verify export. Default
//! verify and speculation forwards neither allocate the buffer nor copy.

use super::{
    Head, StreamForward, layers, ops::Enqueue, program::VERIFY_ROWS, verify::MIN_VERIFY_ROWS,
};
use crate::kernels::{
    cuda::{driver::Buffer, resident_model::Session},
    kv_dtype::KvDtype,
};
use anyhow::{Context as _, Result, ensure};

impl StreamForward<'_, '_, '_> {
    /// Allocate the per-row verify logits buffer. Idempotent.
    pub(in super::super) fn enable_verify_logits(&mut self) -> Result<()> {
        if self.verify_logits.is_none() {
            let bytes = VERIFY_ROWS
                .checked_mul(self.shapes.vocabulary)
                .and_then(|values| values.checked_mul(2))
                .context("verify logits extent overflows usize")?;
            self.verify_logits = Some(Buffer::new(self.context, bytes)?);
        }
        Ok(())
    }

    /// Forward `tokens` (`2..=5` rows) as a verify forward, commit every row, and
    /// return each row's full BF16 logits in row order.
    pub(in super::super) fn forward_verify_logits(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<Vec<Vec<u16>>> {
        ensure!(
            (MIN_VERIFY_ROWS..=VERIFY_ROWS).contains(&tokens.len()),
            "verify forward rows must be in {MIN_VERIFY_ROWS}..={VERIFY_ROWS}"
        );
        ensure!(
            self.kv_dtype == KvDtype::Bf16 || self.kv_direct.is_some(),
            "verify forward requires BF16 KV storage or the direct FP8 KV path (found {} with {}=off or a non-split attention profile)",
            self.kv_dtype.name(),
            crate::kernels::kv_dtype::DIRECT_ENV
        );
        ensure!(
            self.verify_logits.is_some(),
            "verify logits require enable_verify_logits"
        );
        let rows = tokens.len();
        let (logits, _past) = self.execute(tokens, session, Head::EveryRowLogits, |forward| {
            forward.download_verify_logits(rows)
        })?;
        Ok(logits)
    }

    /// `layers::head_rows` with a copy of each row's logits after its head.
    pub(super) fn enqueue_head_logits(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        rows: usize,
    ) -> Result<()> {
        let buffer = self
            .verify_logits
            .as_ref()
            .context("verify logits buffer is not allocated")?;
        ensure!(
            (1..=VERIFY_ROWS).contains(&rows),
            "verify head rows must be in 1..={VERIFY_ROWS}"
        );
        let row_bytes = self.shapes.vocabulary * 2;
        if e.kernels.head_batched() {
            layers::head_rows(e, &self.bound, &self.slots, &self.shapes, rows)?;
            // `head.values` holds one vocabulary row per verify row under the
            // batched schedule; the owned buffer holds VERIFY_ROWS rows.
            return e.copy(buffer.pointer(), self.slots.head.values, rows * row_bytes);
        }
        for row in 0..rows {
            layers::head_row(e, &self.bound, &self.slots, &self.shapes, [row, row])?;
            let destination = buffer
                .pointer()
                .checked_add(u64::try_from(row * row_bytes)?)
                .context("verify logits address overflow")?;
            // The owned buffer holds VERIFY_ROWS rows and is disjoint from the arena
            // slot `head.values` (one vocabulary row); both outlive the stream
            // synchronize that ends this eager forward.
            e.copy(destination, self.slots.head.values, row_bytes)?;
        }
        Ok(())
    }

    fn download_verify_logits(&self, rows: usize) -> Result<Vec<Vec<u16>>> {
        let buffer = self
            .verify_logits
            .as_ref()
            .context("verify logits buffer is not allocated")?;
        let row_bytes = self.shapes.vocabulary * 2;
        let mut raw = vec![0_u8; rows * row_bytes];
        buffer.download_at(0, &mut raw)?;
        Ok(raw
            .chunks_exact(row_bytes)
            .map(|row| {
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|word| u16::from_le_bytes(*word))
                    .collect()
            })
            .collect())
    }
}
