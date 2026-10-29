//! Correctness-first sampled native MTP requests. No greedy throughput claim.
use super::{Bench, MemoryTracker};
use crate::kernels::{
    cuda::{
        resident_native_mtp_forward::Model,
        stream_forward::{
            speculation::{load_native, recorded_stream},
            stochastic,
        },
    },
    request_timing::monotonic_now_ns,
    sampling_request,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) fn run(
    bench: Bench<'_, '_>,
    memory: &mut MemoryTracker,
    sampling: sampling_request::Request,
) -> Result<(Value, Value, Vec<Value>)> {
    ensure!(
        crate::kernels::stream_verify_check::speculation::stop::current()?
            .tokens()
            .is_empty(),
        "sampled MTP currently requires fixed-output stopping"
    );
    ensure!(
        super::super::raw_request::current()?
            == crate::kernels::request_timing::BenchmarkTiming::Legacy,
        "sampled MTP diagnostic cannot claim raw-v2 greedy benchmark timing"
    );
    let native = load_native(bench.context, bench.artifact)?;
    let draft = Model::new(bench.weights, &native, bench.config)?.with_host_selection();
    let stream = recorded_stream(
        bench.weights,
        bench.module,
        bench.config,
        bench.request.tokens.len(),
    )?;
    memory.record(bench.context, "after_sampled_native_mtp_loaded", None, None)?;
    let execute = |outputs| -> Result<Value> {
        let entered = monotonic_now_ns();
        let generated = stochastic::run(
            &stream,
            &draft,
            &stochastic::Request {
                config: bench.config,
                prompt: bench.request.tokens,
                outputs,
                depth: bench.depth.get(),
                sampling: &sampling,
            },
        )?;
        let returned = monotonic_now_ns();
        Ok(
            json!({"generated_token_ids":generated["tokens"],"final_cursor_past":generated["target_past"],
            "request_enter_ns":entered,"result_return_ns":returned,"request_wall_ns":returned-entered,
            "native_request_wall_seconds":(returned-entered) as f64/1e9,"stochastic":generated,
            "scope":"sampled serial native MTP correctness diagnostic; not matched greedy throughput"}),
        )
    };
    let warm = execute((bench.depth.get() + 2).min(bench.request.output_tokens))?;
    let mut repetitions = Vec::with_capacity(bench.request.repetitions);
    for index in 0..bench.request.repetitions {
        let mut result = execute(bench.request.output_tokens)?;
        result["repetition"] = json!(index + 1);
        repetitions.push(result);
    }
    let execution = json!({"execution":"stream","stream_forward":stream.report(),"sampling":sampling,
        "stochastic_native_mtp":true,"method":"serial ordinary M1 target; real mapped draft q; fresh shifted teacher rebuild"});
    Ok((execution, warm, repetitions))
}
