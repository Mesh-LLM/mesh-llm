//! Request owners retained only after successful completion of both CUDA streams.
use super::super::prefill_boundary_check::CheckContext;
use super::decode::{DraftCache, Engines, State};
use crate::kernels::cuda::{driver::Buffer, resident_model::Session, resident_mtp};
use anyhow::{Result, ensure};

pub(super) struct Storage<'ctx> {
    pub(super) target: Session<'ctx>,
    pub(super) draft: resident_mtp::Session<'ctx>,
    pub(super) hidden: Buffer<'ctx>,
    pub(super) cache: DraftCache<'ctx>,
}

impl<'ctx> Engines<'_, '_, '_, '_, 'ctx> {
    pub(super) fn prefill_reused(
        &self,
        prompt: &[u32],
        storage: Storage<'ctx>,
        mut check: Option<&mut CheckContext<'_>>,
    ) -> Result<super::decode::Prefilled<'ctx>> {
        let Storage {
            mut target,
            mut draft,
            hidden,
            cache,
        } = storage;
        self.context.synchronize()?;
        let start = std::time::Instant::now();
        let mut output = None;
        let operation = (|| -> Result<()> {
            for first in (0..prompt.len()).step_by(self.stream.max_rows()) {
                let rows = self.stream.max_rows().min(prompt.len() - first);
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
        let output = output.ok_or_else(|| anyhow::anyhow!("MTP prefill requires a prompt"))?;
        ensure!(
            output.past == prompt.len(),
            "target prefill cursor differs from the prompt"
        );
        Ok(super::decode::Prefilled {
            target,
            pending: output.token,
            hidden,
            seconds: start.elapsed().as_secs_f64(),
            reused: Some((draft, cache)),
            fused_draft: None,
        })
    }
    pub(super) fn take_reused(&self, prompt: &[u32]) -> Result<Option<Storage<'ctx>>> {
        let Some(mut storage) = self.reuse.borrow_mut().take() else {
            return Ok(None);
        };
        ensure!(
            storage.hidden.len() == prompt.len() * self.stream.hidden_width() * 2,
            "MTP session reuse requires the warmup prompt extent"
        );
        ensure!(
            !storage.target.cursor.is_poisoned() && !storage.draft.cursor.is_poisoned(),
            "cannot reuse a poisoned MTP request"
        );
        // The previous request completed both streams before publishing storage.
        storage.target.state.reset_mtp_request()?;
        crate::kernels::mtp_session_reuse::reset_cursor(&mut storage.target.cursor)?;
        crate::kernels::mtp_session_reuse::reset_cursor(&mut storage.draft.cursor)?;
        // Draft state is KV-only. A zero cursor hides every old row. The chain's
        // produced prefix was consumed, including any unused device seed, before
        // publication. All used device slots are written by the new proposal head.
        match &mut storage.cache {
            DraftCache::Host { ready } | DraftCache::HostSeedDeviceSuffix { ready, .. } => {
                *ready = None
            }
            DraftCache::DeviceSeed { last_hidden, .. } => *last_hidden = None,
        }
        match &storage.cache {
            DraftCache::Host { .. } => {}
            DraftCache::HostSeedDeviceSuffix { chain, .. }
            | DraftCache::DeviceSeed { chain, .. } => {
                chain.validate_suffix_round(1)?;
                ensure!(
                    !chain.has_unread_seed(),
                    "MTP request retained an unread seed"
                );
            }
        }
        self.reused_requests.set(self.reused_requests.get() + 1);
        Ok(Some(storage))
    }

    pub(super) fn retain_request(&self, state: State<'ctx>, hidden: Buffer<'ctx>) {
        *self.reuse.borrow_mut() = Some(Storage {
            target: state.target,
            draft: state.draft,
            cache: state.cache,
            hidden,
        });
    }
}
