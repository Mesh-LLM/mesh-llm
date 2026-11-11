//! Raw-ID call-return measurement without per-step memory queries or JSON assembly.
use super::{Context, DecoderConfig, ModelBenchRequest, Module, Runner};
use crate::kernels::cuda::resident_native_mtp_forward::{ChainCompletion, drain_chain_context};
use crate::kernels::driver_lifecycle::receipt;
use crate::kernels::request_timing::{
    BenchmarkTiming, CompletedGroup, CompletionPolicy, RequestTiming, RequestTimingReport,
    TimingContract, monotonic_now_ns,
};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::{
    sync::OnceLock,
    time::{Duration, Instant},
};

pub(super) const ENV: &str = "MESH_SPECIALIZE_BENCH_TIMING";

pub(super) fn current() -> Result<BenchmarkTiming> {
    static MODE: OnceLock<Result<BenchmarkTiming, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        let value = match std::env::var(ENV) {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error.to_string()),
        };
        BenchmarkTiming::parse(value.as_deref()).map_err(|error| error.to_string())
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

struct Completed {
    ids: Vec<u32>,
    past: usize,
    prefill_seconds: f64,
    decode_seconds: f64,
    state_storage: Value,
    successful_graph_replays: Option<usize>,
}

fn execute<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    model: &mut Runner<'_, '_, '_, 'ctx>,
    config: &DecoderConfig,
    request: &ModelBenchRequest<'_>,
    timing: &mut RequestTiming,
) -> Result<Completed> {
    receipt::record(|c| c.before_request_live = Some(context.observed_live()));
    let (mut session, first, prefill_seconds) =
        model.prefill_request(context, module, config, request.tokens)?;
    let owner = session.state.lifetime_token();
    let storage = session.state.storage_report();
    receipt::record(|c| {
        c.prefill_state_owner = owner.strong_count() > 0;
        c.prefill_storage_bytes = storage["logical_bytes"].as_u64().unwrap_or(0);
    });
    let completion = ChainCompletion::new(|| drain_chain_context(context));
    let generated = (|| -> Result<Completed> {
        let mut ids = Vec::with_capacity(request.output_tokens);
        ids.push(first);
        timing.record_ready_group(group(0, 1, request.output_tokens == 1), monotonic_now_ns())?;
        let decode_start = Instant::now();
        let mut decoder = model.prepare_decode(&mut session)?;
        for index in 1..request.output_tokens {
            let output = decoder.forward(context, module, ids[index - 1])?;
            ids.push(output.token);
            timing.record_ready_group(
                group(index, ids.len(), ids.len() == request.output_tokens),
                monotonic_now_ns(),
            )?;
        }
        let successful_graph_replays = decoder.successful_graph_replays();
        drop(decoder);
        context.synchronize()?;
        timing.record_readers_complete(monotonic_now_ns())?;
        let result = Completed {
            ids,
            past: session.cursor.past(),
            prefill_seconds,
            decode_seconds: decode_start.elapsed().as_secs_f64(),
            state_storage: session.state.storage_report(),
            successful_graph_replays,
        };
        ensure!(
            result.past == request.tokens.len() + request.output_tokens - 1,
            "raw request cursor mismatch"
        );
        Ok(result)
    })();
    let retired = model.retire_request_readers();
    receipt::record(|c| c.readers_retired = retired.is_ok());
    retired?;
    let result = generated?;
    receipt::record(|c| {
        c.output_tokens = result.ids.len();
        c.expected_output_tokens = request.output_tokens;
        c.cursor_ok = result.past == request.tokens.len() + request.output_tokens - 1;
    });
    completion.complete();
    drop(session);
    context.synchronize()?;
    receipt::record(|c| c.state_owner_expired = owner.strong_count() == 0);
    timing.record_owners_released(monotonic_now_ns())?;
    Ok(result)
}

fn group(ordinal: usize, count: usize, terminal: bool) -> CompletedGroup {
    CompletedGroup {
        ordinal,
        cumulative_retained_outputs: count,
        terminal,
        completion_policy: CompletionPolicy::HostObserved,
    }
}

pub(super) fn run<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    model: &mut Runner<'_, '_, '_, 'ctx>,
    config: &DecoderConfig,
    request: &ModelBenchRequest<'_>,
    repetition: usize,
) -> Result<Value> {
    let clock_lead_us = super::clock_lead::measured(repetition)?;
    if let Some(duration_us) = clock_lead_us {
        model.bench_clock_lead(context, module, duration_us)?;
    }
    let mut timing = RequestTiming::new(TimingContract::RawIdsCallReturnV2, monotonic_now_ns());
    let result = execute(context, module, model, config, request, &mut timing)?;
    timing.record_result_return(monotonic_now_ns())?;
    let timing = timing.finish()?;
    let mut report = serialize(result, timing, request, repetition)?;
    if let Some(duration_us) = clock_lead_us {
        report["clock_lead_us"] = json!(duration_us);
    }
    Ok(report)
}

fn serialize(
    result: Completed,
    timing: RequestTimingReport,
    request: &ModelBenchRequest<'_>,
    repetition: usize,
) -> Result<Value> {
    ensure!(
        result.ids.len() == timing.retained_outputs,
        "raw timing output mismatch"
    );
    Ok(json!({
        "repetition": repetition,
        "request_timing": timing,
        "timing_scope": "raw-ids-call-return-v2; memory/JSON reporting after typed result return",
        "input_token_ids": request.tokens,
        "generated_token_ids": result.ids,
        "final_cursor_past": result.past,
        "prefill_seconds": result.prefill_seconds,
        "decode_total_seconds": result.decode_seconds,
        "decode_interval_count": request.output_tokens - 1,
        "state_storage":result.state_storage,
        "successful_graph_replays":result.successful_graph_replays,
        "native_request_wall_seconds": Duration::from_nanos(timing.request_wall_ns).as_secs_f64(),
        "memory_measurement": "separate pass required; no per-step checkpoint in primary operation",
    }))
}
