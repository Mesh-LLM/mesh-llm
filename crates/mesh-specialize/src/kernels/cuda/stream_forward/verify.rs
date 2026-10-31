//! Multi-row speculative verification on the eager stream path.
//!
//! A verify forward runs the ordinary multi-row body over `[pending, d1..dk]`,
//! then the decode head once per row, so row `r`'s selection is the target's
//! greedy token after consuming rows `0..=r`. It commits all rows; rejection is
//! the caller's job (fold GDN state and rewind the cursor, or restore, rewind and
//! replay). The M=1 decode graph is never used; `verify_graph` replays verify
//! forwards per row count when admitted.
//!
//! A recorded verify forward also copies, inside the same stream submission,
//! final-residual rows `0..=r` into a persistent `[r + 1, hidden]` buffer for
//! every `r < rows`, so the speculative teacher reads the accepted prefix without
//! an allocation, a synchronous device copy or a context synchronize.

use super::{
    ActiveStream, Head, StreamForward,
    gdn_record::Recorded,
    parse_selection,
    program::{SELECTION_BYTES, VERIFY_ROWS},
};
use crate::kernels::{
    cuda::{
        driver::{Buffer, Context},
        resident_model::Session,
    },
    kv_dtype::KvDtype,
};
use anyhow::{Context as _, Result, ensure};

/// Smallest verify forward: the pending token plus one proposal.
pub(super) const MIN_VERIFY_ROWS: usize = 2;

/// Persistent per-prefix final-residual copies of the last recorded verify:
/// `prefixes[r]` is a `[r + 1, hidden]` BF16 buffer.
pub(super) struct VerifyExport<'ctx> {
    prefixes: Vec<Buffer<'ctx>>,
    row_bytes: usize,
}

impl<'ctx> VerifyExport<'ctx> {
    pub(super) fn new(context: &'ctx Context, hidden: usize) -> Result<Self> {
        let row_bytes = hidden
            .checked_mul(2)
            .context("verify export row extent overflows usize")?;
        let prefixes = (1..=VERIFY_ROWS)
            .map(|rows| Buffer::new(context, rows * row_bytes))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            prefixes,
            row_bytes,
        })
    }
}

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
            self.kv_dtype == KvDtype::Bf16 || self.kv_direct.is_some(),
            "verify forward requires BF16 KV storage or the direct FP8 KV path (found {} with {}=off or a non-split attention profile)",
            self.kv_dtype.name(),
            crate::kernels::kv_dtype::DIRECT_ENV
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

    /// Whether a forward with `head` copies the per-prefix verify export.
    pub(super) fn exports_verify(&self, head: Head) -> bool {
        head == Head::EveryRow && self.recording.get() && self.verify_export.is_some()
    }

    /// Enqueue the per-prefix export copies after the head of a recorded verify;
    /// a no-op for every other forward. Also captured into recorded verify graphs.
    pub(super) fn enqueue_verify_export(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        head: Head,
        rows: usize,
    ) -> Result<()> {
        self.enqueue_device_round(active, head, rows)?;
        let Some(export) = self
            .verify_export
            .as_ref()
            .filter(|_| self.exports_verify(head))
        else {
            return Ok(());
        };
        ensure!(
            rows <= export.prefixes.len(),
            "verify export rows exceed {VERIFY_ROWS}"
        );
        for (prefix, buffer) in export.prefixes.iter().take(rows).enumerate() {
            // SAFETY: Source is the first `prefix + 1` rows of the arena `hidden` slot,
            // planned for max_rows >= rows; the destination is an owned buffer of exactly
            // that extent. Both outlive the stream synchronize that ends the forward (and
            // every replay of a graph capturing this copy), and no other stream uses them.
            unsafe {
                active.copy_device(
                    buffer.pointer(),
                    self.slots.hidden,
                    (prefix + 1) * export.row_bytes,
                )?;
            }
        }
        Ok(())
    }

    /// Final-residual rows `0..rows` of the last recorded verify forward, copied
    /// on its stream before it completed. Any later forward invalidates them.
    pub(super) fn verify_hidden(&self, rows: usize) -> Result<&Buffer<'ctx>> {
        let exported = self.verify_exported.get();
        ensure!(
            (1..=exported).contains(&rows),
            "verify hidden rows {rows} exceed the last recorded verify's {exported} rows"
        );
        self.verify_export
            .as_ref()
            .and_then(|export| export.prefixes.get(rows - 1))
            .context("verify export buffers are not allocated")
    }

    pub(super) fn read_selections(&self, rows: usize) -> Result<Vec<u32>> {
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
    pub(in crate::kernels::cuda) fn export_hidden(
        &self,
        first_row: usize,
        rows: usize,
    ) -> Result<Buffer<'ctx>> {
        let (_, bytes) = self.hidden_export_range(first_row, rows)?;
        let exported = Buffer::new(self.context, bytes)?;
        self.export_hidden_into(first_row, rows, &exported, 0)?;
        Ok(exported)
    }

    /// `export_hidden` into `destination` at byte `destination_offset` instead of a
    /// new buffer, so a chunked prefill copies each chunk's rows once, in place.
    pub(super) fn export_hidden_into(
        &self,
        first_row: usize,
        rows: usize,
        destination: &Buffer<'_>,
        destination_offset: usize,
    ) -> Result<()> {
        let (source_offset, bytes) = self.hidden_export_range(first_row, rows)?;
        destination.copy_from_at(destination_offset, &self.arena, source_offset, bytes)?;
        // The legacy-stream copy must finish before a later forward rewrites `hidden`:
        // forwards run on a non-blocking stream that does not wait for the legacy stream.
        self.context.synchronize()
    }

    /// Arena byte offset and length of final-residual rows `first_row..first_row + rows`
    /// of the last completed forward.
    fn hidden_export_range(&self, first_row: usize, rows: usize) -> Result<(usize, usize)> {
        let completed = self.completed_rows.get();
        let end = first_row
            .checked_add(rows)
            .context("hidden export row range overflows usize")?;
        ensure!(
            rows > 0 && end <= completed,
            "hidden export rows {first_row}..{end} exceed the last completed forward's {completed} rows"
        );
        let row_bytes = self.shapes.hidden * 2;
        let source_offset = first_row
            .checked_mul(row_bytes)
            .and_then(|offset| offset.checked_add(self.slots.hidden_offset))
            .context("hidden export source offset overflows usize")?;
        let bytes = rows
            .checked_mul(row_bytes)
            .context("hidden export extent overflows usize")?;
        Ok((source_offset, bytes))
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
