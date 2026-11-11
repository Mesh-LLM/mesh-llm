use super::*;
use crate::engine::{
    executor::{Error as ExecutorError, Event, SerialBackend, Ticket},
    scheduler::{Error as SchedulerError, Prefill},
};
use std::task::Poll;

#[cfg(test)]
mod tests;

pub(super) fn request(
    scheduler: &mut Scheduler,
    executor: &mut SerialExecutor<Backend<'_, '_, '_, '_>>,
    work: Work,
    origin: Instant,
) -> Result<Value> {
    let submit = origin.elapsed().as_secs_f64();
    let request_spec = spec(work.tokens.len(), work.outputs);
    let id = scheduler
        .enqueue(request_spec)
        .map_err(|e| anyhow!("enqueue: {e:?}"))?;
    let ticket = executor.reserve().map_err(|e| anyhow!("reserve: {e:?}"))?;
    ensure!(
        scheduler.admit(|candidate, _| candidate == id) == [id],
        "sequence admission failed"
    );
    let admitted = origin.elapsed().as_secs_f64();
    let retiring = work.retire_while_pending;
    executor
        .submit(&ticket, work)
        .map_err(|(e, _)| anyhow!("submit: {e:?}"))?;
    let pending_polls = poll_ready(executor, &ticket)?;
    ensure!(
        pending_polls == usize::from(retiring),
        "sequence pending polls {pending_polls} for retiring={retiring}"
    );
    let mut completed = executor
        .commit(&ticket)
        .map_err(|e| anyhow!("commit: {e:?}"))?;
    scheduler
        .prefill_committed(Prefill {
            id,
            start: 0,
            rows: request_spec.prompt_tokens,
        })
        .map_err(|e| anyhow!("prefill commit: {e:?}"))?;
    let generated = completed.output["generated_token_ids"]
        .as_array()
        .ok_or_else(|| anyhow!("missing generated IDs"))?;
    scheduler
        .output_committed(id, generated, true)
        .map_err(|e| anyhow!("output commit: {e:?}"))?;
    scheduler.retire(id).map_err(|e| anyhow!("retire: {e:?}"))?;
    let retire = origin.elapsed().as_secs_f64();
    completed.output["scheduler"] = json!({"submit_seconds":submit,"admitted_seconds":admitted,
        "retire_seconds":retire,"queue_wait_seconds":admitted-submit,"wall_seconds":retire-submit,
        "charged_after_retire":scheduler.charged_capacity()});
    if retiring {
        completed.output["scheduler"]["pending_polls_before_ready"] = json!(pending_polls);
    }
    Ok(completed.output)
}

/// Poll until Ready; a split backend reports at most one Pending before Ready.
pub(super) fn poll_ready<B: SerialBackend>(
    executor: &mut SerialExecutor<B>,
    ticket: &Ticket,
) -> Result<usize>
where
    B::Error: std::fmt::Debug,
{
    for pending in 0..2 {
        match executor.poll(ticket) {
            Ok(Poll::Ready(Event::Ready(_))) => return Ok(pending),
            Ok(Poll::Pending) => {}
            other => anyhow::bail!("sequence not ready: {other:?}"),
        }
    }
    anyhow::bail!("sequence still pending after one retirement poll")
}

fn generated(row: &Value) -> Result<&Vec<Value>> {
    row["generated_token_ids"]
        .as_array()
        .ok_or_else(|| anyhow!("missing generated IDs"))
}

/// Retire the cache entry a request restored from while that request is Pending,
/// and compare its IDs with a control that restored from the same entry untouched.
pub(super) fn in_flight_retirement(
    scheduler: &mut Scheduler,
    executor: &mut SerialExecutor<Backend<'_, '_, '_, '_>>,
    tokens: &[u32],
    outputs: usize,
    origin: Instant,
) -> Result<Value> {
    let mut control = request(scheduler, executor, Work::new(tokens, outputs), origin)?;
    let warmed = control["reused_prompt_tokens"] == 0;
    if warmed {
        control = request(scheduler, executor, Work::new(tokens, outputs), origin)?;
    }
    let retired = request(scheduler, executor, Work::retiring(tokens, outputs), origin)?;
    let mismatches = generated(&control)?
        .iter()
        .zip(generated(&retired)?)
        .filter(|(a, b)| a != b)
        .count();
    ensure!(
        generated(&control)?.len() == generated(&retired)?.len(),
        "retirement output length differs from control"
    );
    let restored = control["reused_prompt_tokens"] != 0 && retired["reused_prompt_tokens"] != 0;
    let entry_retired = retired["retirement"]["retired_prefix_tokens"].is_u64();
    Ok(
        json!({"control":control,"retired":retired,"control_warmup_request":warmed,
        "both_restored":restored,"entry_retired_while_pending":entry_retired,
        "retirement_mismatches":mismatches,
        "scope":"serial executor; entry retired between submit (restore+prefill) and decode while the executor reports Pending"}),
    )
}

pub(super) fn controls<B: SerialBackend<Work = Work>>(
    scheduler: &mut Scheduler,
    executor: &mut SerialExecutor<B>,
    tokens: &[u32],
    origin: Instant,
) -> Result<Value>
where
    B::Error: std::fmt::Debug,
{
    let start = Instant::now();
    let id = scheduler
        .enqueue(spec(tokens.len(), 2))
        .map_err(|e| anyhow!("control enqueue: {e:?}"))?;
    let ticket = executor
        .reserve()
        .map_err(|e| anyhow!("control reserve: {e:?}"))?;
    ensure!(
        scheduler.admit(|candidate, _| candidate == id) == [id],
        "control admission failed"
    );
    let waiting = scheduler
        .enqueue(spec(tokens.len(), 2))
        .map_err(|e| anyhow!("waiting enqueue: {e:?}"))?;
    let full = scheduler.enqueue(spec(tokens.len(), 2)) == Err(SchedulerError::QueueFull);
    let busy = matches!(executor.reserve(), Err(ExecutorError::Busy));
    let admission_blocked = scheduler.admit(|_, _| true).is_empty();
    executor
        .submit(&ticket, Work::new(tokens, 2))
        .map_err(|(e, _)| anyhow!("control submit: {e:?}"))?;
    scheduler
        .cancel(id)
        .map_err(|e| anyhow!("control cancel: {e:?}"))?;
    executor
        .cancel(&ticket)
        .map_err(|e| anyhow!("executor cancel: {e:?}"))?;
    let charged_before_retire = scheduler.charged_capacity();
    let discarded = matches!(executor.poll(&ticket), Ok(Poll::Ready(Event::Discarded(_))));
    ensure!(discarded, "cancelled output was not discarded");
    scheduler
        .retire(id)
        .map_err(|e| anyhow!("cancel retire: {e:?}"))?;
    let waiter_admitted = scheduler.admit(|candidate, _| candidate == waiting) == [waiting];
    scheduler
        .cancel(waiting)
        .map_err(|e| anyhow!("waiter cancel: {e:?}"))?;
    executor.drain().map_err(|e| anyhow!("drain: {e:?}"))?;
    scheduler
        .retire(waiting)
        .map_err(|e| anyhow!("drain retire: {e:?}"))?;
    let closed = matches!(executor.reserve(), Err(ExecutorError::Closed));
    Ok(
        json!({"queue_full_rejected":full,"executor_busy_rejected":busy,
        "admission_blocked_at_capacity":admission_blocked,"cancel_discarded":discarded,
        "cancelled_requests":usize::from(discarded),"wall_seconds":start.elapsed().as_secs_f64(),
        "charged_before_retire":charged_before_retire,"waiter_admitted_after_retire":waiter_admitted,
        "drain_closed":closed,"charged_after_drain":scheduler.charged_capacity(),
        "retire_seconds":origin.elapsed().as_secs_f64(),
        "cancellation_scope":"after synchronous backend completion, before executor publication"}),
    )
}
