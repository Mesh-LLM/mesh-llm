//! Target prefill entry and whole-prompt export ownership.
use super::*;
use crate::kernels::{cuda::stream_forward::head_schedule, prefill_boundary_check::ChunkHead};

impl<'a, 'm, 'ctx> Engines<'a, 'm, '_, '_, 'ctx> {
    pub(in crate::kernels::cuda::stream_forward::speculation) fn prefill(
        &self,
        prompt: &[u32],
        check: Option<&mut CheckContext<'_>>,
    ) -> Result<Prefilled<'ctx>> {
        self.prefill_with(prompt, None, check)
    }

    /// Check-only entry: both policies can run in one process without reading
    /// or mutating the process-fixed selector.
    pub(in crate::kernels::cuda) fn prefill_explicit(
        &self,
        prompt: &[u32],
        policy: ChunkHead,
    ) -> Result<Prefilled<'ctx>> {
        self.prefill_with(prompt, Some(policy), None)
    }

    fn prefill_with(
        &self,
        prompt: &[u32],
        explicit: Option<ChunkHead>,
        mut check: Option<&mut CheckContext<'_>>,
    ) -> Result<Prefilled<'ctx>> {
        if explicit.is_some() {
            // Fused and retained routes own their own chunk loops and read the
            // process selector; an explicit proof must use independent fresh owners.
            ensure!(
                !self.fused_prefill_enabled()?,
                "explicit chunk-head policy requires a non-fused prefill"
            );
            ensure!(
                !self.reuse_enabled,
                "explicit chunk-head policy requires a fresh owner"
            );
        }
        if let Some(check) = check.as_deref_mut() {
            self.boundary_admission(check)?;
        }
        if mtp_draft_graph::current()? == DraftGraphMode::On {
            let Draft::Native(model) = &self.draft else {
                anyhow::bail!("MESH_SPECIALIZE_MTP_DRAFT_GRAPH=on requires native MTP");
            };
            model.graph_bindings(self.context)?;
            mtp_draft_graph::prerequisites(
                true,
                true,
                crate::kernels::attention_profile::current()?
                    == crate::kernels::attention_profile::Profile::SplitDecode,
            )?;
        }
        if self.fused_prefill_enabled()? {
            return self.prefill_fused(prompt, check);
        }
        if self.reuse_enabled
            && let Some(storage) = self.take_reused(prompt)?
        {
            return self.prefill_reused(prompt, storage, check);
        }
        // Resolve after the fused/reused branches so production keeps the
        // original selector timing; an explicit check policy bypasses it.
        let policy = resolve_policy(explicit, check.as_deref())?;
        let mut target = Session::new(self.context, self.config)?;
        if self.boundary_path.is_some() {
            target
                .state
                .poison_and_initialize(0xa5, crate::kernels::session_zero::from_env()?)?;
        }
        self.context.synchronize()?;
        let start = Instant::now();
        let operation = (|| {
            let (output, hidden) = if prompt.len() <= self.stream.max_rows() {
                let output = if let Some(check) = check.as_deref_mut() {
                    self.stream
                        .boundary_forward(prompt, &mut target, 0, true, check)?
                } else {
                    self.stream.forward_mtp_prompt_chunk_with_head(
                        prompt,
                        &mut target,
                        true,
                        policy,
                    )?
                }
                .context("final MTP prefill chunk did not select a token")?;
                if let Some(check) = check.as_deref_mut() {
                    check.terminal_logits = Some(self.stream.completed_prefill_logits()?);
                    check.terminal_token = Some(output.token);
                    check.exported(self.stream, &mut target, 0)?;
                }
                let hidden = self.stream.export_hidden(0, prompt.len())?;
                if let Some(check) = check.as_deref_mut() {
                    check.chunk(self.stream, &target, None, &hidden, 0, prompt.len())?;
                }
                (output, hidden)
            } else {
                self.chunked_prefill(prompt, &mut target, policy, check.as_deref_mut())?
            };
            Ok((output, hidden))
        })();
        let (output, hidden) = match operation {
            Ok(value) => value,
            Err(error) => {
                if let Some(check) = check {
                    check.failed(self.stream, &mut target, None)?;
                }
                return Err(error);
            }
        };
        let seconds = seconds_since(start);
        ensure!(
            output.past == prompt.len(),
            "target prefill cursor differs from the prompt"
        );
        Ok(Prefilled {
            target,
            pending: output.token,
            hidden,
            seconds,
            reused: None,
            fused_draft: None,
        })
    }

    /// Prefill a prompt longer than one forward, keeping every row's hidden
    /// state for the draft. Each chunk runs its body, then its hidden rows
    /// are copied once from the arena straight into the whole-prompt buffer at the
    /// chunk's rows (no per-chunk buffer) before the next chunk overwrites the arena.
    fn chunked_prefill(
        &self,
        prompt: &[u32],
        target: &mut Session<'_>,
        policy: ChunkHead,
        mut check: Option<&mut CheckContext<'_>>,
    ) -> Result<(
        crate::kernels::cuda::stream_forward::StreamOutput,
        Buffer<'ctx>,
    )> {
        let row_bytes = self.stream.hidden_width() * 2;
        let hidden = Buffer::new(self.context, prompt.len() * row_bytes)?;
        let mut output = None;
        for (first, rows) in prefill_chunks(prompt.len(), self.stream.max_rows()) {
            let step = if let Some(check) = check.as_deref_mut() {
                self.stream.boundary_forward(
                    &prompt[first..first + rows],
                    target,
                    first / self.stream.max_rows(),
                    first + rows == prompt.len(),
                    check,
                )?
            } else {
                self.stream.forward_mtp_prompt_chunk_with_head(
                    &prompt[first..first + rows],
                    target,
                    first + rows == prompt.len(),
                    policy,
                )?
            };
            if let Some(check) = check.as_deref_mut() {
                if let Some(output) = &step
                    && first + rows == prompt.len()
                {
                    check.terminal_logits = Some(self.stream.completed_prefill_logits()?);
                    check.terminal_token = Some(output.token);
                }
                check.exported(self.stream, target, first / self.stream.max_rows())?;
            }
            let offset = export_offset(first, row_bytes)?;
            self.stream.export_hidden_into(0, rows, &hidden, offset)?;
            if let Some(check) = check.as_deref_mut() {
                check.chunk(self.stream, target, None, &hidden, first, rows)?;
            }
            output = step;
        }
        let output = output.context("chunked prefill requires a prompt")?;
        Ok((output, hidden))
    }
}

/// Resolves the chunk-head policy once per fresh prefill. `Some` is an explicit
/// check-only policy and never consults the process selector; `None` keeps the
/// production source: the active check's policy or the process-fixed selector.
fn resolve_policy(
    explicit: Option<ChunkHead>,
    check: Option<&CheckContext<'_>>,
) -> Result<ChunkHead> {
    match explicit {
        Some(policy) => {
            if let Some(check) = check {
                ensure!(
                    check.policy == policy,
                    "explicit chunk-head policy differs from check policy"
                );
            }
            Ok(policy)
        }
        None => match check {
            Some(check) => Ok(check.policy),
            None => Ok(head_schedule::mtp_chunk_head()?.into()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{ChunkHead, resolve_policy};

    #[test]
    fn explicit_chunk_head_policy_bypasses_the_process_selector() {
        // Given no process selector access, when both explicit policies resolve,
        // then each is returned unchanged for the same prompt caller.
        assert_eq!(
            resolve_policy(Some(ChunkHead::Run), None).unwrap(),
            ChunkHead::Run
        );
        assert_eq!(
            resolve_policy(Some(ChunkHead::Skip), None).unwrap(),
            ChunkHead::Skip
        );
    }
}
