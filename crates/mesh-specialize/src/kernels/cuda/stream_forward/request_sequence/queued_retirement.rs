//! Admission-time fallback after cache retirement, without a retained-source lease.
use super::*;
use crate::engine::{
    executor::{Error as ExecutorError, SerialBackend},
    scheduler::{Error as SchedulerError, Prefill, RequestId},
};
use std::task::Poll;

#[cfg(test)]
mod tests;

pub(super) fn run(
    stream: &StreamForward<'_, '_, '_>,
    config: &crate::kernels::DecoderConfig,
    request: &RequestSequence,
    identity: PrefixIdentity,
) -> Result<Value> {
    let prefix = &request.prompts[0];
    ensure!(
        prefix.len().is_multiple_of(stream.max_rows()),
        "queued retirement prefix must align with the effective prefill chunk"
    );
    let mut arms = Vec::new();
    for retire in [false, true] {
        let cache = CachedPrefill::new(
            identity.clone(),
            Limits {
                max_entries: request.cache_entries,
                max_bytes: request.cache_bytes,
            },
        )?;
        let mut executor = SerialExecutor::new(Backend {
            stream,
            config,
            cache,
        });
        let mut scheduler = Scheduler::new(nz(1)?, nz(1)?, nz(1)?);
        let warm = lifecycle::request(
            &mut scheduler,
            &mut executor,
            Work::new(prefix, 2),
            Instant::now(),
        )?;
        let arm = queued(&mut scheduler, &mut executor, request, retire)?;
        ensure!(
            scheduler.charged_capacity() == 0,
            "queued scenario retained capacity"
        );
        ensure!(
            !executor.has_pending_work(),
            "queued scenario retained work"
        );
        executor
            .drain()
            .map_err(|e| anyhow!("queued drain: {e:?}"))?;
        ensure!(executor.is_closed(), "queued executor did not close");
        drop(executor); // Each arm owns an isolated cache; all entries die here.
        arms.push(json!({"warm":warm,"witness":arm,"charged_after_drain":0,
            "executor_closed":true,"cache_owner_dropped":true}));
    }
    let control = &arms[0]["witness"]["waiter"];
    let retired = &arms[1]["witness"]["waiter"];
    let mismatches = compare(control, retired, request)?;
    Ok(
        json!({"control":arms[0],"retired":arms[1],"retirement_mismatches":mismatches,
        "scope":"B has no retained source or executor submission while queued; retire P before admission, then cold-compute the same B; K holds logical capacity, not an asynchronous GPU gate"}),
    )
}

fn blocked<B: SerialBackend>(
    scheduler: &mut Scheduler,
    executor: &mut SerialExecutor<B>,
    waiter: RequestId,
) -> Result<()>
where
    B::Error: std::fmt::Debug,
{
    ensure!(
        scheduler.charged_capacity() == 1,
        "K lost its capacity charge"
    );
    ensure!(
        scheduler.admit(|_, _| true).is_empty(),
        "B admitted before K retired"
    );
    ensure!(
        matches!(executor.reserve(), Err(ExecutorError::Busy)),
        "B could reserve the executor"
    );
    ensure!(
        scheduler.set_capture_pending(waiter, false) == Err(SchedulerError::UnknownRequest),
        "B became active while queued"
    );
    Ok(())
}

fn complete(scheduler: &mut Scheduler, id: RequestId, row: &Value) -> Result<()> {
    let prompt = row["prompt_token_ids"]
        .as_array()
        .ok_or_else(|| anyhow!("missing prompt IDs"))?;
    let generated = row["generated_token_ids"]
        .as_array()
        .ok_or_else(|| anyhow!("missing generated IDs"))?;
    scheduler
        .prefill_committed(Prefill {
            id,
            start: 0,
            rows: prompt.len(),
        })
        .map_err(|e| anyhow!("queued prefill commit: {e:?}"))?;
    scheduler
        .output_committed(id, generated, true)
        .map_err(|e| anyhow!("queued output commit: {e:?}"))?;
    ensure!(
        scheduler
            .retire(id)
            .map_err(|e| anyhow!("queued retire: {e:?}"))?
            == 1,
        "queued capacity refund differs"
    );
    ensure!(
        row["readers_after_retire"] == 0,
        "queued scenario retained readers"
    );
    Ok(())
}

fn queued<B: SerialBackend<Work = Work, Output = Value>>(
    scheduler: &mut Scheduler,
    executor: &mut SerialExecutor<B>,
    request: &RequestSequence,
    retire: bool,
) -> Result<Value>
where
    B::Error: std::fmt::Debug,
{
    let prefix = &request.prompts[0];
    let keeper = scheduler
        .enqueue(spec(prefix.len(), 2))
        .map_err(|e| anyhow!("K enqueue: {e:?}"))?;
    let ticket = executor
        .reserve()
        .map_err(|e| anyhow!("K reserve: {e:?}"))?;
    ensure!(
        scheduler.admit(|id, _| id == keeper) == [keeper],
        "K admission failed"
    );
    let work = if retire {
        Work::retiring(prefix, 2)
    } else {
        Work::new(prefix, 2)
    };
    executor
        .submit(&ticket, work)
        .map_err(|(e, _)| anyhow!("K submit: {e:?}"))?;
    let waiter_work = Work::new(&request.prompts[1], request.output_tokens);
    let waiter = scheduler
        .enqueue(spec(waiter_work.tokens.len(), waiter_work.outputs))
        .map_err(|e| anyhow!("B enqueue: {e:?}"))?;
    blocked(scheduler, executor, waiter)?;
    if retire {
        ensure!(
            matches!(executor.poll(&ticket), Ok(Poll::Pending)),
            "K retirement poll was not Pending"
        );
        blocked(scheduler, executor, waiter)?;
    }
    lifecycle::poll_ready(executor, &ticket)?;
    let keeper_row = executor
        .commit(&ticket)
        .map_err(|e| anyhow!("K commit: {e:?}"))?
        .output;
    ensure!(
        keeper_row["reused_prompt_tokens"] == prefix.len(),
        "K did not restore intended P"
    );
    if retire {
        ensure!(
            keeper_row["retirement"]["retired_prefix_tokens"] == prefix.len(),
            "retirement missed intended P"
        );
        ensure!(
            keeper_row["retirement"]["payload_bytes_after"] == 0,
            "isolated P was not fully retired"
        );
    }
    complete(scheduler, keeper, &keeper_row)?;
    let ticket = executor
        .reserve()
        .map_err(|e| anyhow!("B reserve: {e:?}"))?;
    ensure!(
        scheduler.admit(|id, _| id == waiter) == [waiter],
        "same queued B did not admit"
    );
    executor
        .submit(&ticket, waiter_work)
        .map_err(|(e, _)| anyhow!("B submit: {e:?}"))?;
    lifecycle::poll_ready(executor, &ticket)?;
    let waiter_row = executor
        .commit(&ticket)
        .map_err(|e| anyhow!("B commit: {e:?}"))?
        .output;
    complete(scheduler, waiter, &waiter_row)?;
    Ok(
        json!({"keeper_id":format!("{keeper:?}"),"queued_waiter_id":format!("{waiter:?}"),
        "admitted_waiter_id":format!("{waiter:?}"),"blocked_before_retirement":true,
        "blocked_after_retirement":retire,"waiter_submitted_after_keeper_retire":true,
        "keeper":keeper_row,"waiter":waiter_row}),
    )
}

fn compare(control: &Value, retired: &Value, request: &RequestSequence) -> Result<usize> {
    let prefix = request.prompts[0].len();
    let prompt = request.prompts[1].len();
    ensure!(
        control["reused_prompt_tokens"] == prefix
            && control["computed_prefill_tokens"] == prompt - prefix,
        "control did not actually reuse P"
    );
    ensure!(
        retired["reused_prompt_tokens"] == 0 && retired["computed_prefill_tokens"] == prompt,
        "retired B did not fall back to cold computation"
    );
    let ids = |row: &Value| -> Result<Vec<u32>> {
        serde_json::from_value(row["generated_token_ids"].clone()).map_err(Into::into)
    };
    let control = ids(control)?;
    let retired = ids(retired)?;
    ensure!(
        control.len() == request.output_tokens && retired.len() == request.output_tokens,
        "queued retirement output lengths differ from budget"
    );
    let mismatches = control.iter().zip(&retired).filter(|(a, b)| a != b).count();
    ensure!(
        mismatches == 0,
        "queued retirement generated ID mismatches: {mismatches}"
    );
    Ok(mismatches)
}
