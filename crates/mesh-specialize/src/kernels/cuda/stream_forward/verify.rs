//! Multi-row speculative verification on the eager stream path.
//!
//! A verify forward runs the ordinary multi-row body over `[pending, d1..dk]`,
//! then the decode head once per row, so row `r`'s selection is the target's
//! greedy token after consuming rows `0..=r`. It commits all rows; rejection is
//! the caller's job (restore GDN state, rewind the cursor, replay the accepted
//! prefix). The decode graph is never used: it is captured for one row only.

use super::{
    Head, StreamForward, gdn_record::Recorded, parse_selection,
    program::{SELECTION_BYTES, VERIFY_ROWS},
};
use crate::kernels::{
    cuda::{driver::Buffer, resident_model::Session},
    kv_dtype::KvDtype,
};
use anyhow::{Context as _, Result, ensure};

/// Smallest verify forward: the pending token plus one proposal.
pub(super) const MIN_VERIFY_ROWS: usize = 2;

/// Per-row target selections of one committed verify forward.
pub(super) struct VerifyOutput {
    pub(super) tokens: Vec<u32>,
    pub(super) past: usize,
}

impl<'ctx> StreamForward<'_, '_, 'ctx> {
    /// Forward `tokens` (`2..=5` rows) and select a token after every row.
    pub(super) fn forward_verify(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<VerifyOutput> {
        ensure!(
            (MIN_VERIFY_ROWS..=VERIFY_ROWS).contains(&tokens.len()),
            "verify forward rows must be in {MIN_VERIFY_ROWS}..={VERIFY_ROWS}"
        );
        ensure!(
            self.kv_dtype == KvDtype::Bf16,
            "verify forward requires BF16 KV storage (found {})",
            self.kv_dtype.name()
        );
        let rows = tokens.len();
        let (tokens, past) = self.execute(tokens, session, Head::EveryRow, |forward| {
            forward.read_selections(rows)
        })?;
        Ok(VerifyOutput { tokens, past })
    }

    /// `forward_verify` that also records the per-row GDN data `fold_gdn` needs.
    /// Default verify arithmetic is unchanged: recording only adds side copies and
    /// one record launch on scratch state per GDN layer.
    pub(super) fn forward_verify_recorded(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<VerifyOutput> {
        ensure!(
            self.record.is_some(),
            "recorded verify requires enable_gdn_record"
        );
        let base_past = session.cursor.past();
        let state = session.state.extent().0;
        self.recorded.set(None);
        self.recording.set(true);
        let output = self.forward_verify(tokens, session);
        self.recording.set(false);
        let output = output?;
        self.recorded.set(Some(Recorded {
            rows: tokens.len(),
            base_past,
            state,
        }));
        Ok(output)
    }

    fn read_selections(&self, rows: usize) -> Result<Vec<u32>> {
        let mut bytes = vec![0_u8; rows * SELECTION_BYTES];
        self.arena
            .download_at(self.slots.result_offset, &mut bytes)?;
        bytes
            .as_chunks::<SELECTION_BYTES>()
            .0
            .iter()
            .map(|record| parse_selection(record, self.shapes.vocabulary))
            .collect()
    }

    /// Copy final-residual rows `first_row..first_row + rows` of the last
    /// completed forward (eager or graph) into a new `[rows, hidden]` BF16 buffer.
    pub(super) fn export_hidden(&self, first_row: usize, rows: usize) -> Result<Buffer<'ctx>> {
        let completed = self.completed_rows.get();
        let end = first_row
            .checked_add(rows)
            .context("hidden export row range overflows usize")?;
        ensure!(
            rows > 0 && end <= completed,
            "hidden export rows {first_row}..{end} exceed the last completed forward's {completed} rows"
        );
        let row_bytes = self.shapes.hidden * 2;
        let bytes = rows * row_bytes;
        let exported = Buffer::new(self.context, bytes)?;
        exported.copy_from_at(
            0,
            &self.arena,
            self.slots.hidden_offset + first_row * row_bytes,
            bytes,
        )?;
        // The legacy-stream copy must finish before a later forward rewrites `hidden`.
        self.context.synchronize()?;
        Ok(exported)
    }

    /// Download final-residual rows of the last completed forward straight from the arena.
    pub(super) fn read_hidden(&self, first_row: usize, rows: usize) -> Result<Vec<u8>> {
        let row_bytes = self.shapes.hidden * 2;
        ensure!(
            first_row + rows <= self.completed_rows.get(),
            "hidden readback exceeds the last completed forward"
        );
        let mut bytes = vec![0_u8; rows * row_bytes];
        self.arena
            .download_at(self.slots.hidden_offset + first_row * row_bytes, &mut bytes)?;
        Ok(bytes)
    }

    pub(super) fn hidden_width(&self) -> usize {
        self.shapes.hidden
    }
}
