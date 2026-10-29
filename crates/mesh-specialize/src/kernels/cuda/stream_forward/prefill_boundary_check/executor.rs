//! Real submitted target work, publication cancellation, and owner retirement.
use super::super::{
    StreamForward,
    executor::{Backend, Work},
};
use crate::{
    engine::executor::{Event, SerialExecutor},
    kernels::{DecoderConfig, cuda::resident_model::Session},
};
use anyhow::{Result, ensure};
use std::task::Poll;

pub(super) fn run(
    stream: &StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
) -> Result<serde_json::Value> {
    let execute = |cancel| -> Result<(Vec<u32>, Vec<u16>)> {
        let mut executor = SerialExecutor::new(Backend {
            stream,
            context: stream.context,
        });
        let mut session = Session::new(stream.context, config)?;
        let mut ids = Vec::new();
        for (index, &token) in tokens.iter().take(3).enumerate() {
            let ticket = executor
                .reserve()
                .map_err(|e| anyhow::anyhow!("reserve: {e:?}"))?;
            executor
                .submit(
                    &ticket,
                    Work {
                        tokens: vec![token],
                        session,
                    },
                )
                .map_err(|(e, _)| anyhow::anyhow!("submit: {e:?}"))?;
            if cancel && index == 2 {
                executor
                    .cancel(&ticket)
                    .map_err(|e| anyhow::anyhow!("cancel: {e:?}"))?;
                ensure!(
                    matches!(executor.poll(&ticket), Ok(Poll::Ready(Event::Discarded(_)))),
                    "cancelled actual work not discarded"
                );
                ensure!(
                    executor.commit(&ticket).is_err(),
                    "cancelled output published"
                );
                executor
                    .drain()
                    .map_err(|e| anyhow::anyhow!("drain: {e:?}"))?;
                return Ok((ids, Vec::new()));
            }
            ensure!(
                matches!(executor.poll(&ticket), Ok(Poll::Ready(Event::Ready(_)))),
                "completed actual stream result not ready"
            );
            let committed = executor
                .commit(&ticket)
                .map_err(|e| anyhow::anyhow!("commit: {e:?}"))?;
            ids.push(committed.output.token);
            session = committed.work.session;
        }
        let logits = stream.completed_prefill_logits()?;
        executor
            .drain()
            .map_err(|e| anyhow::anyhow!("drain: {e:?}"))?;
        Ok((ids, logits))
    };
    let first = execute(false)?;
    let cancelled = execute(true)?;
    let replay = execute(false)?;
    ensure!(
        first == replay,
        "executor owner reuse changed actual logits/IDs"
    );
    ensure!(
        cancelled.0 == first.0[..2],
        "cancel published an unexpected prefix"
    );
    Ok(
        serde_json::json!({"all_passed":true,"committed_ids":first.0,"cancelled_prefix":cancelled.0,
        "replay_logits_exact":true,"actual_forward_calls":9,"scope":"real serial submit/poll/publication/retirement; not scheduler fairness or rollback"}),
    )
}
