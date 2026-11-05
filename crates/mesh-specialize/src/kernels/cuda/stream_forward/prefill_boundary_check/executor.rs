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

pub(super) fn selected(
    stream: &mut StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
) -> Result<serde_json::Value> {
    match std::env::var("MESH_SPECIALIZE_BOUNDARY_EXECUTOR").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("off") => Ok(serde_json::Value::Null),
        Ok("on") => run(stream, config, tokens),
        Ok("eager-pending") => run_eager(stream, config, tokens, false),
        Ok("eager-pending-gated") => run_eager(stream, config, tokens, true),
        _ => anyhow::bail!(
            "MESH_SPECIALIZE_BOUNDARY_EXECUTOR must be off, on, eager-pending or eager-pending-gated"
        ),
    }
}

struct EagerRun {
    ids: Vec<u32>,
    logits: Vec<u16>,
    pending: usize,
    cancelled_pending: bool,
    watchdogs: Vec<crate::kernels::cuda::driver::host_gate::WatchdogReport>,
}

fn eager_sequence(
    stream: &mut StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
    cancel: bool,
    gated: bool,
) -> Result<EagerRun> {
    use crate::engine::executor::Error;
    let mut session = Session::new(stream.context, config)?;
    let (backend, wait) = super::super::executor::EagerBackend::new(stream, gated)?;
    let mut executor = SerialExecutor::new(backend);
    let mut result = EagerRun {
        ids: Vec::new(),
        logits: Vec::new(),
        pending: 0,
        cancelled_pending: false,
        watchdogs: Vec::new(),
    };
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
        ensure!(
            matches!(executor.reserve(), Err(Error::Busy)),
            "eager lease reused before retirement"
        );
        if gated {
            wait.entered()?;
        }
        let first = executor
            .poll(&ticket)
            .map_err(|e| anyhow::anyhow!("poll: {e:?}"))?;
        let pending = first.is_pending();
        result.pending += usize::from(pending);
        ensure!(
            !gated || pending,
            "closed native gate did not leave target event Pending"
        );
        if cancel && index == 2 {
            result.cancelled_pending = pending;
            executor
                .cancel(&ticket)
                .map_err(|e| anyhow::anyhow!("cancel: {e:?}"))?;
            if pending {
                ensure!(
                    matches!(executor.reserve(), Err(Error::Busy)),
                    "cancel freed live eager owners"
                );
                wait.release();
                wait.complete()?;
                ensure!(
                    matches!(executor.poll(&ticket), Ok(Poll::Ready(Event::Discarded(_)))),
                    "cancelled eager result was not discarded after retirement"
                );
            }
            result.watchdogs = wait.watchdog_reports()?;
            ensure!(
                executor.commit(&ticket).is_err(),
                "cancelled eager output published"
            );
            executor
                .drain()
                .map_err(|e| anyhow::anyhow!("drain: {e:?}"))?;
            return Ok(result);
        }
        if pending {
            wait.release();
            wait.complete()?;
            ensure!(
                matches!(executor.poll(&ticket), Ok(Poll::Ready(Event::Ready(_)))),
                "event-synchronized eager result not ready"
            );
        } else {
            ensure!(
                matches!(first, Poll::Ready(Event::Ready(_))),
                "unexpected eager completion"
            );
        }
        let committed = executor
            .commit(&ticket)
            .map_err(|e| anyhow::anyhow!("commit: {e:?}"))?;
        result.watchdogs = wait.watchdog_reports()?;
        result.ids.push(committed.output.token);
        session = committed.work.session;
        ensure!(
            matches!(executor.poll(&ticket), Err(Error::StaleTicket)),
            "stale eager ticket accepted"
        );
    }
    executor
        .drain()
        .map_err(|e| anyhow::anyhow!("drain: {e:?}"))?;
    drop(executor);
    result.logits = stream.completed_prefill_logits()?;
    Ok(result)
}

pub(super) fn run_eager(
    stream: &mut StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
    gated: bool,
) -> Result<serde_json::Value> {
    ensure!(tokens.len() >= 3, "eager executor proof needs three tokens");
    super::super::pending_forward::ensure_eager(stream)?;
    let mut control_session = Session::new(stream.context, config)?;
    let mut control_ids = Vec::new();
    for &token in tokens.iter().take(3) {
        control_ids.push(stream.forward(&[token], &mut control_session, false)?.token);
    }
    let control_logits = stream.completed_prefill_logits()?;
    let first = eager_sequence(stream, config, tokens, false, gated)?;
    let cancelled = eager_sequence(stream, config, tokens, true, gated)?;
    let replay = eager_sequence(stream, config, tokens, false, gated)?;
    ensure!(
        first.ids == replay.ids && first.logits == replay.logits,
        "eager executor replay changed actual logits/IDs"
    );
    ensure!(
        cancelled.ids == first.ids[..2],
        "eager cancellation published unexpected prefix"
    );
    ensure!(
        first.ids == control_ids && first.logits == control_logits,
        "eager executor differs from ordinary synchronous control"
    );
    let pending = first.pending + cancelled.pending + replay.pending;
    let watchdogs: Vec<_> = first
        .watchdogs
        .iter()
        .chain(&cancelled.watchdogs)
        .chain(&replay.watchdogs)
        .collect();
    let watchdogs_clean = watchdogs.len() == 9
        && watchdogs
            .iter()
            .all(|r| r.armed && r.retired && r.joined && r.failure.is_none());
    ensure!(
        !gated || watchdogs_clean,
        "native pending proof lacks clean watchdog joins"
    );
    Ok(
        serde_json::json!({"all_passed":true,"committed_ids":first.ids,
        "cancelled_prefix":cancelled.ids,"replay_logits_exact":true,"ordinary_control_exact":true,"actual_forward_calls":12,
        "eager_forward_calls":9,"ordinary_control_forward_calls":3,
        "pending_queries":pending,"pending_observed":pending>0,"pending_native_proven":gated && pending==9 && cancelled.cancelled_pending && watchdogs_clean,
        "watchdogs":watchdogs,"watchdogs_clean":watchdogs_clean,
        "host_gate_requested":gated,
        "cancelled_pending_observed":cancelled.cancelled_pending,
        "scope":"exclusive eager event query/explicit wait/publication/retirement; optional ordered host gate; graph, rollback, full C3 and safety qualification excluded"}),
    )
}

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
