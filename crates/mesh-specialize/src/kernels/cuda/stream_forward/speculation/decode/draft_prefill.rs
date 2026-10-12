//! Native MTP draft prefill in whole-forward chunks.
//!
//! `MESH_SPECIALIZE_MTP_DRAFT_PREFILL=serial` keeps the adapter route:
//! a prompt longer than the native forward limit runs one row per draft forward.
//! `batched` (default since 2026-10-12; token-identical, ~6x faster draft
//! prefill at 2K in w32) splits the prompt into consecutive chunks of up to
//! `DRAFT_FORWARD_ROWS` rows and runs each chunk as one direct native forward
//! (target-hidden norm, then the draft forward), so a P-row prompt takes
//! `ceil(P / 5)` forwards instead of P. Chunks are causal and in order, so the
//! draft K/V cursor ends at the prompt length as before. Multi-row native
//! forwards may round differently from single-row ones; the target decides every
//! emitted token, so only draft proposals (acceptance) can change.

use super::Engines;
use crate::kernels::cuda::{driver::Buffer, resident_mtp, resident_speculation};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use std::sync::OnceLock;

const ENV: &str = "MESH_SPECIALIZE_MTP_DRAFT_PREFILL";
/// Rows of one direct native draft forward (`resident_native_mtp_forward::MAX_ROWS`).
const DRAFT_FORWARD_ROWS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Serial,
    Batched,
}

fn parse(value: Option<&str>) -> Result<Mode> {
    match value {
        Some("serial") => Ok(Mode::Serial),
        None | Some("batched") => Ok(Mode::Batched),
        Some(other) => bail!("{ENV} must be serial or batched (found {other:?})"),
    }
}

/// Process-fixed draft prefill mode.
pub(super) fn mode() -> Result<Mode> {
    static VALUE: OnceLock<Result<Mode, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    });
    parsed.clone().map_err(|error| anyhow!(error))
}

/// `(first_row, rows)` of every chunk of a `rows`-row prompt.
fn chunks(rows: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows)
        .step_by(DRAFT_FORWARD_ROWS)
        .map(move |first| (first, DRAFT_FORWARD_ROWS.min(rows - first)))
}

/// The draft's first proposal and the hidden row it came from.
pub(super) struct Prefilled<'ctx> {
    pub(super) token: u32,
    pub(super) last_hidden: Buffer<'ctx>,
}

impl<'ctx> Engines<'_, '_, '_, '_, 'ctx> {
    /// Prefill `session` with `shifted` (the target prompt shifted by one token) and
    /// the target's raw final residual rows `raw`, one direct forward per chunk.
    pub(super) fn draft_prefill_batched(
        &self,
        raw: &Buffer<'_>,
        shifted: &[u32],
        session: &mut resident_mtp::Session<'ctx>,
    ) -> Result<Prefilled<'ctx>> {
        let rows = shifted.len();
        let width = self.stream.hidden_width();
        let base = session.cursor.past();
        let mut last = None;
        for (first, count) in chunks(rows) {
            let raw_rows = resident_speculation::copy_hidden_rows(
                self.context,
                raw,
                rows,
                first,
                count,
                width,
            )?;
            let normalized =
                self.draft
                    .target_hidden(self.context, self.module, &raw_rows, count)?;
            let chunk = &shifted[first..first + count];
            if first + count < rows {
                // Non-final chunks only advance the draft cache.
                let (_, past) = self.draft.forward_hidden(
                    self.context,
                    self.module,
                    chunk,
                    &normalized,
                    session,
                )?;
                ensure!(
                    Some(past) == base.checked_add(first + count),
                    "batched draft prefill cursor differs from the chunk end"
                );
                continue;
            }
            let output =
                self.draft
                    .forward(self.context, self.module, chunk, &normalized, session)?;
            ensure!(
                Some(output.past) == base.checked_add(first + count),
                "batched draft prefill cursor differs from the chunk end"
            );
            last = Some((output.token, output.hidden, count));
        }
        let (token, hidden, count) = last.context("batched draft prefill has no rows")?;
        let last_hidden = resident_speculation::copy_hidden_rows(
            self.context,
            &hidden,
            count,
            count - 1,
            1,
            width,
        )?;
        Ok(Prefilled { token, last_hidden })
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, chunks, parse};

    #[test]
    fn mode_defaults_to_batched_and_rejects_other_values() {
        assert_eq!(parse(None).unwrap(), Mode::Batched);
        assert_eq!(parse(Some("serial")).unwrap(), Mode::Serial);
        assert_eq!(parse(Some("batched")).unwrap(), Mode::Batched);
        assert!(parse(Some("on")).is_err());
    }

    #[test]
    fn chunks_cover_the_prompt_in_order_with_a_short_tail() {
        let covered: Vec<_> = chunks(12).collect();
        assert_eq!(covered, [(0, 5), (5, 5), (10, 2)]);
        assert_eq!(chunks(5).collect::<Vec<_>>(), [(0, 5)]);
        assert_eq!(chunks(512).count(), 103);
    }
}
