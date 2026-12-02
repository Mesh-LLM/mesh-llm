//! `MESH_SPECIALIZE_SPECULATION=mtp1|mtp4` decode for the model benchmark.
//!
//! Loads the native MTP draft from the same artifact on the bench context and
//! module, builds one recorded target stream, warms once, then per repetition
//! prefills a fresh session and decodes exactly `output_tokens` with the stream
//! speculative loop shared with `qwen-native-mtp-stream-spec` (no reference decode).
//! `MESH_SPECIALIZE_SPECULATION_STOP=eos` opts the timed repetitions into the
//! same EOS stop; the warmup always runs without a stop.

use super::{MemoryTracker, rate};
use crate::{
    artifact::model_source::ModelArtifact,
    kernels::{
        DecoderConfig, ModelBenchRequest,
        cuda::{
            driver::{Context, Module},
            resident_native_mtp_forward::Model as NativeModel,
            resident_weights::ResidentWeights,
            stream_forward::{
                bench::Execution,
                speculation::{SpeculativeDecode, Speculator, load_native, recorded_stream},
            },
        },
        stream_verify_check::{
            VerifyDepth,
            speculation::{
                OutputTokens,
                mode::{ENV, Mode},
                required_capacity,
                stop::{self, Stop},
            },
        },
    },
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::time::Instant;
mod sampling;

const TIMING_SCOPE: &str = "prefill_seconds: target stream prefill plus the final-residual export the draft reads. draft_prefill_seconds: native MTP prefill over the shifted prompt, excluded from decode. decode_total_seconds: host Instant from the first speculative round to the final stream drain, covering every draft, verify, fold and teacher step plus first-use decode/verify graph capture or rebind for this fresh session. decode_tokens_per_second = (generated tokens - 1) / decode_total_seconds, the plain path's token count when no stop fires. No per-token intervals exist: a round emits 1..=depth+1 tokens.";

/// Speculation runs only on the eager stream target; reject before any GPU work.
pub(super) fn admit(mode: Mode, execution: Execution) -> Result<()> {
    match mode {
        Mode::Off => Ok(()),
        Mode::Mtp(_) => {
            ensure!(
                execution == Execution::Stream,
                "{ENV}={} requires MESH_SPECIALIZE_EXECUTION=stream (found {})",
                mode.name(),
                execution.name()
            );
            Ok(())
        }
    }
}

pub(super) struct Bench<'a, 'ctx> {
    pub(super) context: &'ctx Context,
    pub(super) module: &'a Module<'ctx>,
    pub(super) weights: &'a ResidentWeights<'ctx>,
    pub(super) artifact: &'a mut ModelArtifact,
    pub(super) config: &'a DecoderConfig,
    pub(super) request: &'a ModelBenchRequest<'a>,
    pub(super) depth: VerifyDepth,
}

/// Execution report, warmup and per-repetition reports, as the plain path returns.
pub(super) fn run(
    bench: Bench<'_, '_>,
    memory: &mut MemoryTracker,
) -> Result<(Value, Value, Vec<Value>)> {
    if let Some(request) = crate::kernels::sampling_request::current()? {
        return sampling::run(bench, memory, request);
    }
    let Bench {
        context,
        module,
        weights,
        artifact,
        config,
        request,
        depth,
    } = bench;
    let output_tokens = OutputTokens::try_from(request.output_tokens)?;
    let stop = stop::current()?;
    let capacity = required_capacity(request.tokens.len(), output_tokens)?;
    ensure!(
        config.capacity >= capacity,
        "{ENV}={} needs capacity {capacity} (found {})",
        Mode::Mtp(depth).name(),
        config.capacity
    );
    let timing_mode = super::raw_request::current()?;
    let digest_gdn_state = timing_mode == crate::kernels::request_timing::BenchmarkTiming::RawIdsV2
        && crate::kernels::bench_gdn_state_digest::enabled()?;
    let native = load_native(context, artifact)?;
    memory.record(context, "after_native_mtp_loaded", None, None)?;
    memory.reset_peak(context, "after_native_mtp_loaded");
    let draft = NativeModel::new(weights, &native, config)?;
    let stream = recorded_stream(weights, module, config, request.tokens.len())?;
    let speculator = Speculator::new(&stream, &draft, config, digest_gdn_state)?;

    let warmup_tokens = OutputTokens::try_from(request.output_tokens.min(depth.get() + 2))?;
    let (warm, warm_timing) = match timing_mode {
        crate::kernels::request_timing::BenchmarkTiming::Legacy => (
            speculator.decode(request.tokens, depth, warmup_tokens, Stop::None)?,
            None,
        ),
        crate::kernels::request_timing::BenchmarkTiming::RawIdsV2 => {
            let (warm, timing) =
                speculator.decode_timed(request.tokens, depth, warmup_tokens, Stop::None)?;
            (warm, Some(timing))
        }
    };
    if timing_mode == crate::kernels::request_timing::BenchmarkTiming::Legacy {
        speculator.warm_reuse_graphs(request.tokens, depth)?;
    }
    let warmup = json!({
        "protocol": "full-requested-prompt-plus-one-short-speculative-decode-v1",
        "input_token_ids": request.tokens,
        "output_tokens": warmup_tokens.get(),
        "generated_token_ids": warm.tokens,
        "final_cursor_past": warm.final_cursor_past,
        "speculation": warm.speculation,
        "request_timing": warm_timing,
        "reuse_graph_warmups": if timing_mode == crate::kernels::request_timing::BenchmarkTiming::Legacy {
            "existing reuse-enabled tail warmups may execute outputs 2 through depth+1"
        } else { "omitted by raw-ids-v2 one-explicit-warmup policy" },
    });
    memory.record(context, "warmup_forward_completed", None, None)?;

    let mut repetitions = Vec::with_capacity(request.repetitions);
    for index in 0..request.repetitions {
        let repetition = index + 1;
        let clock_lead_us = super::clock_lead::measured(repetition)?;
        if let Some(duration_us) = clock_lead_us {
            speculator.bench_clock_lead(duration_us)?;
        }
        let sequence_start = Instant::now();
        let (decoded, raw_timing) = match timing_mode {
            crate::kernels::request_timing::BenchmarkTiming::Legacy => (
                speculator.decode(request.tokens, depth, output_tokens, stop)?,
                None,
            ),
            crate::kernels::request_timing::BenchmarkTiming::RawIdsV2 => {
                let (decoded, timing) =
                    speculator.decode_timed(request.tokens, depth, output_tokens, stop)?;
                (decoded, Some(timing))
            }
        };
        let sequence_wall_seconds = sequence_start.elapsed().as_secs_f64();
        memory.record(
            context,
            "speculative_decode_completed",
            Some(repetition),
            None,
        )?;
        let mut report = repetition_report(repetition, request, &decoded, sequence_wall_seconds);
        if let Some(duration_us) = clock_lead_us {
            report["clock_lead_us"] = json!(duration_us);
        }
        if let Some(timing) = raw_timing {
            report["native_request_wall_seconds"] =
                json!(std::time::Duration::from_nanos(timing.request_wall_ns).as_secs_f64());
            report["request_timing"] = serde_json::to_value(timing)?;
            report["timing_scope"] =
                json!("raw-ids-call-return-v2; typed result before JSON/memory reporting");
        }
        repetitions.push(report);
    }
    let execution = json!({
        "execution": Execution::Stream.name(),
        "speculation_mode": Mode::Mtp(depth).name(),
        "speculation_stop": stop.name(),
        "stream_forward": speculator.report(),
    });
    Ok((execution, warmup, repetitions))
}

fn repetition_report(
    repetition: usize,
    request: &ModelBenchRequest<'_>,
    decoded: &SpeculativeDecode,
    sequence_wall_seconds: f64,
) -> Value {
    let generated = decoded.tokens.len();
    let decoded_tokens = generated.saturating_sub(1);
    let with_draft_prefill = decoded.decode_seconds + decoded.draft_prefill_seconds;
    json!({
        "repetition": repetition,
        "committed_output_timing": decoded.committed_output_timing,
        "prefill_input_tokens": request.tokens.len(),
        "prefill_seconds": decoded.prefill_seconds,
        "prefill_input_tokens_per_second": rate(request.tokens.len(), decoded.prefill_seconds),
        "prefill_cursor_past": request.tokens.len(),
        "draft_prefill_seconds": decoded.draft_prefill_seconds,
        "decode_interval_count": decoded_tokens,
        "decode_total_seconds": decoded.decode_seconds,
        "decode_tokens_per_second": rate(decoded_tokens, decoded.decode_seconds),
        "decode_including_draft_prefill_seconds": with_draft_prefill,
        "decode_including_draft_prefill_tokens_per_second": rate(decoded_tokens, with_draft_prefill),
        "sequence_wall_seconds": sequence_wall_seconds,
        "native_request_wall_seconds": sequence_wall_seconds,
        "sequence_output_tokens_per_second": rate(generated, sequence_wall_seconds),
        "timing_scope": TIMING_SCOPE,
        "wall_scope": "Sequence starts before target session allocation and prefill and ends after the speculative drain and context synchronize; excludes memory sampling.",
        "generated_token_ids": decoded.tokens,
        "final_cursor_past": decoded.final_cursor_past,
        "speculation": decoded.speculation,
    })
}

#[cfg(test)]
mod tests {
    use super::admit;
    use crate::kernels::{
        cuda::stream_forward::bench::Execution,
        stream_verify_check::{VerifyDepth, speculation::mode::Mode},
    };

    #[test]
    fn speculation_requires_stream_execution() {
        let mtp = Mode::Mtp(VerifyDepth::One);
        assert!(admit(mtp, Execution::Stream).is_ok());
        assert!(admit(mtp, Execution::Legacy).is_err());
        assert!(admit(mtp, Execution::Graph).is_err());
        for execution in [Execution::Legacy, Execution::Stream, Execution::Graph] {
            assert!(admit(Mode::Off, execution).is_ok());
        }
    }

    #[test]
    fn repetition_report_preserves_commit_interval_independently_of_legacy_phases() {
        use super::{SpeculativeDecode, repetition_report};
        use crate::kernels::{ModelBenchRequest, committed_output_timing::CommittedOutputTiming};
        use serde_json::json;
        use std::time::{Duration, Instant};
        let request = ModelBenchRequest {
            tokens: &[10, 11],
            output_tokens: 5,
            repetitions: 1,
            capacity: None,
        };
        let mut timing = CommittedOutputTiming::default();
        let at = Instant::now();
        timing.record_commit(1, at);
        timing.record_commit(3, at + Duration::from_millis(10));
        timing.record_commit(1, at + Duration::from_millis(30));
        let decoded = SpeculativeDecode {
            committed_output_timing: timing.report(),
            tokens: vec![1, 2, 3, 4, 5],
            prefill_seconds: 2.0,
            draft_prefill_seconds: 3.0,
            decode_seconds: 4.0,
            final_cursor_past: 6,
            speculation: crate::kernels::cuda::stream_forward::speculation::bench_summary::SpeculationSummary {
                rounds: 2,
                ..Default::default()
            },
        };

        let report = repetition_report(1, &request, &decoded, 11.0);

        assert_eq!(
            report["committed_output_timing"],
            json!({
                "contract": "accepted-output-commit-wall-v1",
                "wall_seconds": 0.030,
                "output_tokens": 5,
                "commit_groups": 3,
                "tokens_per_second": 4.0 / 0.030,
            })
        );
        assert_eq!(report["decode_tokens_per_second"], 1.0);
        assert_eq!(report["prefill_seconds"], 2.0);
        assert_eq!(report["draft_prefill_seconds"], 3.0);
        assert_eq!(report["decode_total_seconds"], 4.0);
        assert_eq!(report["decode_including_draft_prefill_seconds"], 7.0);
        assert_eq!(report["sequence_wall_seconds"], 11.0);
        assert_eq!(report["native_request_wall_seconds"], 11.0);
        assert_eq!(report["sequence_output_tokens_per_second"], 5.0 / 11.0);
    }
}
