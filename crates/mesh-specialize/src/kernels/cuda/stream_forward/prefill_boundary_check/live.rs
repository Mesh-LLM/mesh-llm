//! Shared-loop hooks, with all borrowed owners inspected before release.
use super::{CheckContext, Event, FailureEvidence};
use crate::kernels::{
    cuda::{
        driver::{Buffer, boundary_trace},
        resident_model::Session,
        resident_mtp,
        stream_forward::{Head, StreamForward, StreamOutput},
    },
    prefill_boundary_check::{Dispatch, Phase},
};
use anyhow::{Context as _, Result, ensure};

/// Two largest finite BF16 logits, retaining the actual token and logit bits.
pub(in crate::kernels::cuda::stream_forward) fn top_two(logits: &[u16]) -> Result<[[u32; 2]; 2]> {
    ensure!(logits.len() >= 2, "diagnostic logits too short");
    let mut best = [(u32::MAX, f32::NEG_INFINITY, 0_u16); 2];
    for (id, &bits) in logits.iter().enumerate() {
        let value = f32::from_bits(u32::from(bits) << 16);
        ensure!(value.is_finite(), "nonfinite diagnostic logit");
        let entry = (u32::try_from(id)?, value, bits);
        if value > best[0].1 {
            best[1] = best[0];
            best[0] = entry;
        } else if value > best[1].1 {
            best[1] = entry;
        }
    }
    Ok(best.map(|(id, _, bits)| [id, u32::from(bits)]))
}

impl StreamForward<'_, '_, '_> {
    pub(in crate::kernels::cuda::stream_forward) fn completed_verify_top_two(
        &self,
        rows: usize,
    ) -> Result<Vec<[[u32; 2]; 2]>> {
        ensure!(
            self.kernels.head_batched(),
            "diagnostic requires retained batched head logits"
        );
        let count = rows * self.shapes.vocabulary;
        let offset = usize::try_from(
            self.slots
                .head
                .values
                .checked_sub(self.arena.pointer())
                .context("head before arena")?,
        )?;
        let mut bytes = vec![0; count * 2];
        self.arena.download_at(offset, &mut bytes)?;
        bytes
            .chunks_exact(self.shapes.vocabulary * 2)
            .map(|row| {
                let logits: Vec<_> = row
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect();
                top_two(&logits)
            })
            .collect()
    }

    /// Completion and executable retirement are separate observations.
    pub(in crate::kernels::cuda) fn retire_boundary_readers(&self) -> Result<usize> {
        self.drain()?;
        self.context.synchronize()?;
        if let Some(graph) = &self.decode_graph {
            graph.borrow_mut().invalidate();
        }
        if let Some(graph) = &self.verify_graph {
            graph.borrow_mut().invalidate();
        }
        Ok(self
            .decode_graph
            .as_ref()
            .map_or(0, |g| g.borrow().reader_count())
            + self
                .verify_graph
                .as_ref()
                .map_or(0, |g| g.borrow().reader_count()))
    }

    pub(in crate::kernels::cuda) fn completed_prefill_logits(&self) -> Result<Vec<u16>> {
        ensure!(
            self.completed_rows.get() != 0,
            "no completed prefill logits"
        );
        self.download_logits()
    }

    pub(in crate::kernels::cuda) fn invalidate_boundary(&self) {
        self.completed_rows.set(0);
        self.verify_exported.set(0);
        self.recorded.set(None);
    }

    pub(in crate::kernels::cuda) fn boundary_forward(
        &self,
        tokens: &[u32],
        target: &mut Session<'_>,
        index: usize,
        terminal: bool,
        check: &mut CheckContext<'_>,
    ) -> Result<Option<StreamOutput>> {
        // No replay can masquerade as an empty eager trace. The selected path's
        // fallback remains production arithmetic; unsupported graph fallback fails.
        let k = &self.kernels;
        ensure!(
            k.small.is_some() || k.attn_prep.is_some() || k.prefill_norm.is_some(),
            "boundary qualification requires an explicit prefill body profile"
        );
        let trace = boundary_trace::Capture::begin()?;
        BODY_END.with(|end| end.set(None));
        let selected = check.policy.selects(terminal);
        let head = if selected {
            Head::Prefill
        } else {
            Head::Discarded
        };
        let (token, past) = self.execute_checked(
            tokens,
            target,
            head,
            Some((check, index)),
            None,
            |forward| selected.then(|| forward.read_selection()).transpose(),
        )?;
        let entries = trace.take();
        let dispatch = dispatch(entries)?;
        check.last_dispatch = Some(dispatch);
        Ok(token.map(|token| StreamOutput {
            token,
            past,
            logits: None,
        }))
    }
}

fn dispatch(entries: Vec<String>) -> Result<Dispatch> {
    let first = entries
        .iter()
        .position(|entry| entry == "greedy_bf16_tiles");
    let selection_launches = entries
        .iter()
        .filter(|entry| entry.as_str() == "greedy_bf16_finish")
        .count();
    // Head begins at its final residual norm, before the FP8 projection. The
    // body/head split is recorded at enqueue boundaries, not guessed by names.
    let body_end = BODY_END
        .with(|end| end.take())
        .context("missing body launch boundary")?;
    ensure!(body_end <= entries.len(), "invalid body launch boundary");
    let head_launches = entries.len() - body_end - first.map_or(0, |at| entries.len() - at);
    Ok(Dispatch {
        body_entries: entries[..body_end].to_vec(),
        head_launches,
        selection_launches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_top_two_preserves_lower_id_ties_and_actual_bf16_bits() {
        assert_eq!(
            top_two(&[0xbf80, 0x4000, 0x4000, 0x3f80]).unwrap(),
            [[1, 0x4000], [2, 0x4000]]
        );
        assert!(top_two(&[0]).is_err());
        assert!(top_two(&[0, 0x7fc0]).is_err());
    }

    #[test]
    fn boundary_dispatch_counts_only_observed_launches() {
        let trace = boundary_trace::Capture::begin().unwrap();
        boundary_trace::launched("embedding");
        boundary_trace::launched("body");
        body_completed();
        boundary_trace::launched("head_norm");
        boundary_trace::launched("head_projection");
        boundary_trace::launched("greedy_bf16_tiles");
        boundary_trace::launched("greedy_bf16_finish");
        let actual = dispatch(trace.take()).unwrap();
        assert_eq!(actual.body_entries, ["embedding", "body"]);
        assert_eq!(actual.head_launches, 2);
        assert_eq!(actual.selection_launches, 1);
    }

    #[test]
    fn discarded_head_has_no_observed_selection() {
        let trace = boundary_trace::Capture::begin().unwrap();
        boundary_trace::launched("body");
        body_completed();
        let actual = dispatch(trace.take()).unwrap();
        assert_eq!(actual.body_entries, ["body"]);
        assert_eq!(actual.head_launches, 0);
        assert_eq!(actual.selection_launches, 0);
    }
}

thread_local! { static BODY_END: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) }; }

pub(in crate::kernels::cuda::stream_forward) fn body_completed() {
    if let Some(count) = boundary_trace::count() {
        BODY_END.with(|end| end.set(Some(count)));
    }
}

impl CheckContext<'_> {
    pub(in crate::kernels::cuda) fn diagnoses_round(&self, round: usize) -> bool {
        self.verify_diagnostic
            && (self.diagnostic_from_round..=self.diagnostic_through_round).contains(&round)
    }

    pub(in crate::kernels::cuda) fn compare_targets(
        &self,
        serial: &Session<'_>,
        target: &Session<'_>,
    ) -> Result<Option<String>> {
        ensure!(
            serial.cursor.past() == target.cursor.past(),
            "diagnostic cursor mismatch"
        );
        ensure!(
            serial.state.layout() == target.state.layout(),
            "diagnostic layout mismatch"
        );
        let ranges = crate::kernels::prefill_boundary_check::compare::defined_ranges(
            serial.state.layout(),
            serial.cursor.past(),
            serial.cursor.capacity(),
            self.request.kv,
        )?;
        let mut left = vec![0; 1024 * 1024];
        let mut right = vec![0; left.len()];
        for range in ranges {
            for offset in (0..range.bytes).step_by(left.len()) {
                let length = (range.bytes - offset).min(left.len());
                serial
                    .state
                    .read_region_at(&range.name, offset, &mut left[..length])?;
                target
                    .state
                    .read_region_at(&range.name, offset, &mut right[..length])?;
                if let Some(at) = left[..length]
                    .iter()
                    .zip(&right[..length])
                    .position(|(a, b)| a != b)
                {
                    return Ok(Some(format!(
                        "{}/byte {}: {} != {}",
                        range.name,
                        offset + at,
                        left[at],
                        right[at]
                    )));
                }
            }
        }
        Ok(None)
    }

    pub(in crate::kernels::cuda) fn initialized(
        &mut self,
        stream: &StreamForward<'_, '_, '_>,
        target: &Session<'_>,
        draft: &resident_mtp::Session<'_>,
        hidden: &Buffer<'_>,
    ) -> Result<()> {
        let last = self
            .boundaries
            .last()
            .context("missing terminal boundary")?;
        let (index, first, rows, dispatch) =
            (last.index, last.first, last.rows, last.dispatch.clone());
        let logits = self.terminal_logits.clone();
        self.observe(
            stream,
            Event {
                index,
                first,
                rows,
                phase: Phase::DraftInitialized,
                target,
                draft: Some(draft),
                hidden,
                terminal_logits: logits.as_deref(),
                terminal_token: self.terminal_token,
                dispatch,
            },
        )
    }
    pub(in crate::kernels::cuda) fn exported(
        &mut self,
        stream: &StreamForward<'_, '_, '_>,
        target: &mut Session<'_>,
        index: usize,
    ) -> Result<()> {
        if let Err(error) = self.before_export(index) {
            target.cursor.mark_poisoned();
            stream.invalidate_boundary();
            return Err(error);
        }
        Ok(())
    }

    pub(in crate::kernels::cuda) fn chunk(
        &mut self,
        stream: &StreamForward<'_, '_, '_>,
        target: &Session<'_>,
        draft: Option<&resident_mtp::Session<'_>>,
        hidden: &Buffer<'_>,
        first: usize,
        rows: usize,
    ) -> Result<()> {
        let index = first / stream.max_rows();
        self.observe(
            stream,
            Event {
                index,
                first,
                rows,
                phase: if self.request.path.fused() {
                    Phase::DraftAppended
                } else {
                    Phase::TargetExported
                },
                target,
                draft,
                hidden,
                terminal_logits: self.terminal_logits.clone().as_deref(),
                terminal_token: self.terminal_token,
                dispatch: self
                    .last_dispatch
                    .clone()
                    .context("missing actual launch dispatch")?,
            },
        )
    }

    pub(in crate::kernels::cuda) fn failed(
        &mut self,
        stream: &StreamForward<'_, '_, '_>,
        target: &mut Session<'_>,
        mut draft: Option<&mut resident_mtp::Session<'_>>,
    ) -> Result<()> {
        target.cursor.mark_poisoned();
        if let Some(draft) = draft.as_deref_mut() {
            draft.cursor.mark_poisoned();
        }
        stream.invalidate_boundary();
        let drained = stream.drain().and(stream.context.synchronize());
        self.failure_evidence = Some(FailureEvidence {
            target_poisoned: target.cursor.is_poisoned(),
            draft_poisoned: draft.as_ref().map(|owner| owner.cursor.is_poisoned()),
            live_readers: stream.retire_boundary_readers()? + self.draft_reader_owners,
            streams_drained: drained.is_ok(),
            stale_hidden_readable: stream.export_hidden(0, 1).is_ok()
                || stream.verify_hidden(1).is_ok(),
            rejected_before_mutation: false,
        });
        drained
    }
}
