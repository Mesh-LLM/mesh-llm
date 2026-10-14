//! Bounded resident scorer calls over a completed window's hidden rows.
use super::{Buffer, Runner, ScoreMode, Sha256, Window, json, teacher_scoring};
use crate::engine::teacher_scoring::score_batches;
use anyhow::Result;

impl Runner<'_, '_, '_, '_> {
    pub(super) fn score_hidden(
        &mut self,
        hidden_rows: (&Buffer<'_>, usize),
        targets: &[u32],
        window: &Window,
        mut logit_hash: Option<&mut Sha256>,
    ) -> Result<Vec<teacher_scoring::Record>> {
        let (hidden, first_row) = hidden_rows;
        let row_bytes = self.config.hidden * 2;
        let rows = hidden.len() / row_bytes;
        let batches = score_batches::plan(
            rows,
            first_row..first_row + targets.len(),
            self.forward_rows,
        );
        let mut records = Vec::with_capacity(targets.len());
        for batch in batches {
            let copy;
            let batch_hidden = if batch.hidden == (0..rows) {
                hidden
            } else {
                copy = Buffer::new(self.context, batch.hidden.len() * row_bytes)?;
                copy.copy_from_at(
                    0,
                    hidden,
                    batch.hidden.start * row_bytes,
                    batch.hidden.len() * row_bytes,
                )?;
                &copy
            };
            let batch_targets = &targets[batch.targets.clone()];
            if self.check.is_none() {
                self.check = Some(self.scorer.check(
                    self.context,
                    self.module,
                    batch_hidden,
                    batch.hidden.len(),
                    batch.first_row,
                    batch_targets,
                )?);
            }
            let decode_first = usize::from(batch.targets.start == 0);
            if self.score_mode != ScoreMode::Prefill
                && batch_targets.len() > decode_first
                && self.decode_check.is_none()
            {
                let mut check = self.scorer.check(
                    self.context,
                    self.module,
                    batch_hidden,
                    batch.hidden.len(),
                    batch.first_row + decode_first,
                    &batch_targets[decode_first..],
                )?;
                check["first_hidden_row"] =
                    json!(batch.hidden.start + batch.first_row + decode_first);
                check["target_begin"] =
                    json!(window.target_begin + batch.targets.start + decode_first);
                check["input_begin"] = json!(window.input_begin);
                check["input_end"] = json!(window.input_end);
                self.decode_check = Some(check);
            }
            records.extend(self.scorer.score(
                self.context,
                self.module,
                batch_hidden,
                batch.first_row,
                batch_targets,
                logit_hash.as_deref_mut(),
            )?);
        }
        Ok(records)
    }
}
