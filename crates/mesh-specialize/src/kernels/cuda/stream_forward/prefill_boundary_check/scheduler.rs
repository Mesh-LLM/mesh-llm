//! Real independent CUDA owners rotated through the bounded request policy.
use super::super::{
    StreamForward,
    executor::{Backend, Work},
};
use crate::{
    engine::{
        executor::{Event, SerialExecutor},
        scheduler::{RequestId, RequestSpec, Scheduler},
    },
    kernels::{DecoderConfig, cuda::resident_model::Session},
};
use anyhow::{Result, anyhow, ensure};
use std::{collections::BTreeMap, num::NonZeroUsize, task::Poll};

fn nz(value: usize) -> Result<NonZeroUsize> {
    NonZeroUsize::new(value).ok_or_else(|| anyhow!("zero scheduling bound"))
}

fn step<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    session: Session<'ctx>,
    token: u32,
) -> Result<(Session<'ctx>, u32)> {
    let mut executor = SerialExecutor::new(Backend {
        stream,
        context: stream.context,
    });
    let ticket = executor.reserve().map_err(|e| anyhow!("reserve: {e:?}"))?;
    executor
        .submit(
            &ticket,
            Work {
                tokens: vec![token],
                session,
            },
        )
        .map_err(|(e, _)| anyhow!("submit: {e:?}"))?;
    ensure!(
        matches!(executor.poll(&ticket), Ok(Poll::Ready(Event::Ready(_)))),
        "actual scheduler work not ready"
    );
    let committed = executor
        .commit(&ticket)
        .map_err(|e| anyhow!("commit: {e:?}"))?;
    executor.drain().map_err(|e| anyhow!("drain: {e:?}"))?;
    Ok((committed.work.session, committed.output.token))
}

pub(in crate::kernels::cuda::stream_forward) fn run(
    stream: &StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
) -> Result<serde_json::Value> {
    ensure!(
        tokens.len() >= 3,
        "scheduler proof requires three prompt tokens"
    );
    let mut scheduler = Scheduler::new(nz(2)?, nz(3)?, nz(2)?);
    let spec = RequestSpec {
        prompt_tokens: 3,
        output_budget: 3,
        reservation_cost: 1,
    };
    let a = scheduler
        .enqueue(spec)
        .map_err(|e| anyhow!("enqueue: {e:?}"))?;
    let b = scheduler
        .enqueue(spec)
        .map_err(|e| anyhow!("enqueue: {e:?}"))?;
    let cancelled = scheduler
        .enqueue(spec)
        .map_err(|e| anyhow!("enqueue: {e:?}"))?;
    scheduler
        .cancel(cancelled)
        .map_err(|e| anyhow!("cancel: {e:?}"))?;
    // One reservation unit is one independently allocated, complete target owner.
    let mut waiting = BTreeMap::from([
        (a, Session::new(stream.context, config)?),
        (b, Session::new(stream.context, config)?),
    ]);
    let mut owners = BTreeMap::new();
    let admitted = scheduler.admit(|id, _| match waiting.remove(&id) {
        Some(session) => {
            owners.insert(id, session);
            true
        }
        None => false,
    });
    ensure!(admitted == [a, b], "actual scheduler admission mismatch");
    let mut requests = BTreeMap::from([(a, tokens[..3].to_vec()), (b, tokens[..3].to_vec())]);
    requests
        .get_mut(&b)
        .ok_or_else(|| anyhow!("missing second request"))?[2] = if tokens[2] == 0 { 1 } else { 0 };
    let mut outputs: BTreeMap<RequestId, Vec<u32>> =
        BTreeMap::from([(a, Vec::new()), (b, Vec::new())]);
    let mut order = Vec::new();
    while let Some(chunk) = scheduler.next_prefill(nz(1)?) {
        let session = owners
            .remove(&chunk.id)
            .ok_or_else(|| anyhow!("missing target owner"))?;
        let (session, selected) = step(stream, session, requests[&chunk.id][chunk.start])?;
        owners.insert(chunk.id, session);
        scheduler
            .prefill_committed(chunk)
            .map_err(|e| anyhow!("prefill commit: {e:?}"))?;
        order.push(chunk.id);
        if chunk.start + chunk.rows == 3 {
            outputs
                .get_mut(&chunk.id)
                .ok_or_else(|| anyhow!("missing output"))?
                .push(selected);
            scheduler
                .output_committed(chunk.id, &[selected], false)
                .map_err(|e| anyhow!("first output: {e:?}"))?;
        }
    }
    ensure!(
        order == [a, b, a, b, a, b],
        "actual prompt owners did not rotate"
    );
    for _ in 0..2 {
        let members = scheduler.decode_membership();
        ensure!(members.len() == 2, "actual decode member missing");
        for member in members {
            let ids = outputs
                .get_mut(&member.id)
                .ok_or_else(|| anyhow!("missing output"))?;
            let token = *ids
                .last()
                .ok_or_else(|| anyhow!("missing first selection"))?;
            let session = owners
                .remove(&member.id)
                .ok_or_else(|| anyhow!("missing owner"))?;
            let (session, selected) = step(stream, session, token)?;
            owners.insert(member.id, session);
            ids.push(selected);
            scheduler
                .output_committed(member.id, &[selected], false)
                .map_err(|e| anyhow!("decode budget: {e:?}"))?;
        }
    }
    ensure!(
        scheduler.decode_membership().is_empty(),
        "exhausted output budget joined decode"
    );
    for id in [a, b] {
        drop(
            owners
                .remove(&id)
                .ok_or_else(|| anyhow!("missing retired owner"))?,
        );
        scheduler.retire(id).map_err(|e| anyhow!("retire: {e:?}"))?;
    }
    ensure!(
        scheduler.charged_capacity() == 0,
        "physical retirement was not refunded"
    );
    let mut cold = Vec::new();
    for id in [a, b] {
        let mut session = Session::new(stream.context, config)?;
        let mut selected = 0;
        for &token in &requests[&id] {
            (session, selected) = step(stream, session, token)?;
        }
        let mut ids = vec![selected];
        for _ in 0..2 {
            (session, selected) = step(stream, session, selected)?;
            ids.push(selected);
        }
        ensure!(
            ids == outputs[&id],
            "scheduled IDs differ from independent cold owner"
        );
        cold.push(ids);
    }
    Ok(
        serde_json::json!({"all_passed":true,"actual_forward_calls":20,"independent_requests":2,
        "queued_cancellation":true,"prefill_rotation":[0,1,0,1,0,1],"generated_ids":cold,
        "retired_reservation_units":2,"scope":"actual serial CUDA request scheduling; not concurrent GPU batching or speculative scheduling"}),
    )
}
