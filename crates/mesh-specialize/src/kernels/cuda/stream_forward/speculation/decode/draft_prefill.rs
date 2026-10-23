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
//!
//! `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=<n>` (`6..=2048`, default 2048; `5` keeps
//! the 5-row behavior above) runs all but the last 1..=5 prompt rows as hidden-only
//! wide forwards of up to `n` rows (NInfer prompt attention, Q8 projections in 5-row
//! windows); the last 1..=5 rows keep the existing final-chunk path.
//! `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV` (default `on`, see `kv`) runs those wide
//! chunks KV-only, leaving the same draft cache rows; `off` keeps the hidden-only forward.
//! `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8` (default `off`, see `wide_q8`) runs the
//! FC and K/V projections of those KV-only chunks as wide Q8 GEMMs over the chunk.

mod kv;
mod wide_q8;

use super::{ChainCompletion, DraftCache, Engines, drain_chain_context};
use crate::kernels::cuda::{driver::Buffer, resident_mtp, resident_speculation};
use crate::kernels::mtp_q8_prefill_schedule::Choices;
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

const WIDE_ENV: &str = "MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS";
/// Smallest wide chunk (a narrower one would not beat the 5-row path).
const WIDE_MIN_ROWS: usize = DRAFT_FORWARD_ROWS + 1;
/// `resident_native_mtp_forward::MAX_WIDE_ROWS`, also the session row limit.
const WIDE_MAX_ROWS: usize = 2_048;

/// `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS=<n>`: rows per hidden-only draft forward
/// (`6..=2048`, default 2048) for the non-final part of a batched draft prefill.
/// `5` keeps 5-row chunks.
fn parse_wide(value: Option<&str>) -> Result<Option<usize>> {
    let Some(text) = value else {
        return Ok(Some(WIDE_MAX_ROWS));
    };
    match text.parse::<usize>() {
        Ok(DRAFT_FORWARD_ROWS) => Ok(None),
        Ok(rows) if (WIDE_MIN_ROWS..=WIDE_MAX_ROWS).contains(&rows) => Ok(Some(rows)),
        _ => bail!(
            "{WIDE_ENV} must be an integer in {WIDE_MIN_ROWS}..={WIDE_MAX_ROWS} or 5 (found {text:?})"
        ),
    }
}

/// Process-fixed wide draft prefill chunk size.
fn wide_rows() -> Result<Option<usize>> {
    static VALUE: OnceLock<Result<Option<usize>, String>> = OnceLock::new();
    let parsed = VALUE.get_or_init(|| match std::env::var(WIDE_ENV) {
        Ok(value) => parse_wide(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse_wide(None).map_err(|e| e.to_string()),
        Err(error) => Err(error.to_string()),
    });
    parsed.clone().map_err(|error| anyhow!(error))
}

/// Fused mode preserves the existing KV-only window path, including its partitions.
pub(super) fn fused_width() -> Result<usize> {
    ensure!(
        mode()? == Mode::Batched,
        "fused draft prefill requires batched draft prefill"
    );
    ensure!(
        kv::enabled()?,
        "fused draft prefill requires KV-only draft prefill"
    );
    ensure!(
        wide_q8::schedule()? == Choices::WINDOW,
        "fused draft prefill requires window Q8 FC and K/V (wide Q8 must be off)"
    );
    wide_rows()?.context("fused draft prefill requires MTP_DRAFT_PREFILL_ROWS=6..=2048")
}

/// Rows before the 1..=5-row tail that keeps the existing final-chunk path.
fn wide_head(rows: usize) -> usize {
    rows - ((rows - 1) % DRAFT_FORWARD_ROWS + 1)
}

/// `(first_row, rows)` of every wide chunk of the first `head` rows.
fn wide_chunks(head: usize, width: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..head)
        .step_by(width)
        .map(move |first| (first, width.min(head - first)))
}

/// `(first_row, rows)` of every chunk of a `rows`-row prompt.
fn chunks(rows: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows)
        .step_by(DRAFT_FORWARD_ROWS)
        .map(move |first| (first, DRAFT_FORWARD_ROWS.min(rows - first)))
}

impl<'ctx> Engines<'_, '_, '_, '_, 'ctx> {
    /// Prefill `session` with `shifted` (the target prompt shifted by one token) and
    /// the target's raw final residual rows `raw`, one direct forward per chunk.
    pub(super) fn draft_prefill_batched(
        &self,
        raw: &Buffer<'_>,
        shifted: &[u32],
        session: &mut resident_mtp::Session<'ctx>,
        cache: &mut DraftCache<'ctx>,
    ) -> Result<()> {
        let rows = shifted.len();
        ensure!(rows > 0, "batched draft prefill has no rows");
        let width = self.stream.hidden_width();
        let base = session.cursor.past();
        let wide = wide_rows()?;
        let kv_only = kv::enabled()?;
        let q8 = wide_q8::schedule()?;
        let head = wide.map_or(0, |_| wide_head(rows));
        if let Some(chunk_rows) = wide {
            for (first, count) in wide_chunks(head, chunk_rows) {
                let raw_rows = resident_speculation::copy_hidden_rows(
                    self.context,
                    raw,
                    rows,
                    first,
                    count,
                    width,
                )?;
                let tokens = &shifted[first..first + count];
                // The hidden of these rows is discarded; only the cache advances.
                let past = if kv_only {
                    self.draft_kv_wide(tokens, &raw_rows, session, q8)?
                } else {
                    self.draft
                        .forward_hidden_wide(self.context, self.module, tokens, &raw_rows, session)?
                        .1
                };
                ensure!(
                    Some(past) == base.checked_add(first + count),
                    "wide draft prefill cursor differs from the chunk end"
                );
            }
        }
        for (first, count) in chunks(rows - head).map(|(first, count)| (first + head, count)) {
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
            let completion = ChainCompletion::new(|| drain_chain_context(self.context));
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
                completion.complete();
                continue;
            }
            let past = base
                .checked_add(first + count)
                .context("draft prefill cursor overflows")?;
            self.write_cache(
                chunk,
                &normalized,
                session,
                cache,
                (
                    past,
                    "batched draft prefill cursor differs from the chunk end",
                ),
            )?;
            completion.complete();
        }
        Ok(())
    }

    /// KV-only `Draft::forward_hidden_wide`: the same wide target norm, then
    /// `forward_kv_wide`, which leaves the same cache rows and returns the new `past`.
    /// `q8` selects the FC and K/V entries (`wide_q8`).
    fn draft_kv_wide(
        &self,
        tokens: &[u32],
        raw: &Buffer<'_>,
        session: &mut resident_mtp::Session<'ctx>,
        q8: Choices,
    ) -> Result<usize> {
        let resident_speculation::Draft::Native(model) = &self.draft else {
            bail!("KV-only draft prefill requires the native MTP draft");
        };
        let normalized = model.target_hidden_wide(self.context, self.module, raw, tokens.len())?;
        model.forward_kv_wide(self.context, self.module, tokens, &normalized, session, q8)
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, chunks, parse, parse_wide, wide_chunks, wide_head};

    #[test]
    fn wide_rows_default_2048_and_reject_junk() {
        assert_eq!(parse_wide(None).unwrap(), Some(2048));
        assert_eq!(parse_wide(Some("5")).unwrap(), None);
        assert_eq!(parse_wide(Some("64")).unwrap(), Some(64));
        assert_eq!(parse_wide(Some("6")).unwrap(), Some(6));
        assert_eq!(parse_wide(Some("2048")).unwrap(), Some(2048));
        for junk in ["", "0", "4", "2049", "-1", "64rows", "on", "1e3"] {
            assert!(parse_wide(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn wide_head_leaves_a_one_to_five_row_tail() {
        let tails: Vec<_> = [1, 5, 6, 10, 11, 512, 513]
            .into_iter()
            .map(|rows| rows - wide_head(rows))
            .collect();
        assert_eq!(tails, [1, 5, 1, 5, 1, 2, 3]);
        assert_eq!(wide_head(5), 0);
    }

    #[test]
    fn wide_chunks_and_tail_cover_the_prompt_in_order() {
        let rows = 1_000;
        let head = wide_head(rows);
        let mut covered: Vec<_> = wide_chunks(head, 64).collect();
        covered.extend(chunks(rows - head).map(|(first, count)| (first + head, count)));
        let mut next = 0;
        for (first, count) in covered {
            assert_eq!(first, next);
            next += count;
        }
        assert_eq!(next, rows);
    }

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
