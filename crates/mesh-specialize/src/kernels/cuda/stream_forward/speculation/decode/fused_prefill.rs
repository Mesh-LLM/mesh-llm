//! Fused mode owns the draft before target prefill; OFF retains the original path.
use super::{
    ChainCompletion, Draft, Engines, Prefilled, State, draft_prefill, drain_chain_context,
    prefill_chunks,
};
use crate::kernels::cuda::stream_forward::prefill_boundary_check::CheckContext;
use crate::kernels::{
    cuda::{
        driver::Buffer,
        mtp_draft_prefill_fused::{self, Input},
        resident_model::Session,
        resident_mtp,
        resident_speculation::{copy_hidden_rows, shifted_prompt},
    },
    mtp_draft_prefill_fused::head,
};
use anyhow::{Context as _, Result, ensure};
use std::time::Instant;

impl<'ctx> Engines<'_, '_, '_, '_, 'ctx> {
    pub(super) fn prefill_fused(
        &self,
        prompt: &[u32],
        mut check: Option<&mut CheckContext<'_>>,
    ) -> Result<Prefilled<'ctx>> {
        let (chunk_rows, schedule) = draft_prefill::fused_plan()?;
        if let Some(check) = check.as_deref_mut() {
            check.draft_chunk_rows = chunk_rows;
        }
        let Draft::Native(model) = &self.draft else {
            anyhow::bail!("fused draft prefill requires native MTP");
        };
        ensure!(!prompt.is_empty(), "fused prefill requires a prompt");
        let storage = if self.reuse_enabled {
            self.take_reused(prompt)?
        } else {
            None
        };
        let (mut target, mut draft, hidden, cache) = match storage {
            Some(storage) => (
                storage.target,
                storage.draft,
                storage.hidden,
                Some(storage.cache),
            ),
            None => (
                Session::new(self.context, self.config)?,
                resident_mtp::Session::new(self.context, self.config)?,
                Buffer::new(self.context, prompt.len() * self.stream.hidden_width() * 2)?,
                None,
            ),
        };
        if self.boundary_path.is_some() && cache.is_none() {
            let mode = crate::kernels::session_zero::from_env()?;
            target.state.poison_and_initialize(0xa5, mode)?;
            draft.state.poison_and_initialize(0xa5, mode)?;
        }
        self.context.synchronize()?;
        let start = Instant::now();
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        let mut output = None;
        let operation = (|| -> Result<()> {
            for (first, rows) in prefill_chunks(prompt.len(), self.stream.max_rows()) {
                output = if let Some(check) = check.as_deref_mut() {
                    self.stream.boundary_forward(
                        &prompt[first..first + rows],
                        &mut target,
                        first / self.stream.max_rows(),
                        first + rows == prompt.len(),
                        check,
                    )?
                } else {
                    self.stream.forward_mtp_prompt_chunk(
                        &prompt[first..first + rows],
                        &mut target,
                        first + rows == prompt.len(),
                    )?
                };
                if let Some(check) = check.as_deref_mut() {
                    if first + rows == prompt.len() {
                        check.terminal_logits = Some(self.stream.completed_prefill_logits()?);
                        check.terminal_token = output.as_ref().map(|output| output.token);
                    }
                    check.exported(self.stream, &mut target, first / self.stream.max_rows())?;
                }
                self.stream.export_hidden_into(
                    0,
                    rows,
                    &hidden,
                    first * self.stream.hidden_width() * 2,
                )?;
                mtp_draft_prefill_fused::append_ready(
                    self.context,
                    self.module,
                    model,
                    &mut draft,
                    Input {
                        prompt,
                        raw: &hidden,
                        available: first + rows,
                        chunk_rows,
                        schedule,
                    },
                )?;
                if let Some(check) = check.as_deref_mut() {
                    check.chunk(self.stream, &target, Some(&draft), &hidden, first, rows)?;
                }
            }
            Ok(())
        })();
        if let Err(error) = operation {
            if let Some(check) = check {
                check.failed(self.stream, &mut target, Some(&mut draft))?;
            }
            return Err(error);
        }
        // Account for all interleaved legacy-stream work in prefill, not tail time.
        self.context.synchronize()?;
        completion.complete();
        let seconds = start.elapsed().as_secs_f64();
        let output = output.context("fused prefill requires a prompt")?;
        ensure!(
            output.past == prompt.len() && draft.cursor.past() == head(prompt.len()),
            "fused prefill cursor mismatch"
        );
        let (reused, fused_draft) = match cache {
            Some(cache) => (Some((draft, cache)), None),
            None => (None, Some(draft)),
        };
        Ok(Prefilled {
            target,
            pending: output.token,
            hidden,
            seconds,
            reused,
            fused_draft,
        })
    }

    pub(super) fn initialize_fused_tail(
        &self,
        state: &mut State<'ctx>,
        hidden: &Buffer<'ctx>,
        prompt: &[u32],
    ) -> Result<()> {
        let first = head(prompt.len());
        ensure!(
            state.draft.cursor.past() == first,
            "fused draft tail cursor mismatch"
        );
        let shifted = shifted_prompt(prompt, state.pending);
        let raw = copy_hidden_rows(
            self.context,
            hidden,
            prompt.len(),
            first,
            prompt.len() - first,
            self.stream.hidden_width(),
        )?;
        self.draft_prefill_batched(&raw, &shifted[first..], &mut state.draft, &mut state.cache)?;
        ensure!(
            state.draft.cursor.past() == prompt.len(),
            "fused draft prefill cursor mismatch"
        );
        state.cache.last_hidden()?;
        Ok(())
    }
}
