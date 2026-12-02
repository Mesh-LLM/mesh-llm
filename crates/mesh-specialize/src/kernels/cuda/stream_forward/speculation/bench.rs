//! Speculative-only decode for `qwen-model-bench`: prefill, then the same
//! `Engines::speculate` loop the check runs, without the reference fork.

use super::{bench_summary::SpeculationSummary, decode::Engines};
use crate::kernels::{
    DecoderConfig,
    committed_output_timing::CommittedOutputTimingReport,
    cuda::{
        resident_native_mtp_forward::Model as NativeModel, resident_speculation::Draft,
        stream_forward::StreamForward,
    },
    stream_verify_check::{
        VerifyDepth,
        speculation::{OutputTokens, stop::Stop},
    },
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

/// Target stream (recorded) plus native draft, reused across repetitions.
pub(in crate::kernels::cuda) struct Speculator<'a, 'm, 'w, 'dw, 'ctx> {
    engines: Engines<'a, 'm, 'w, 'dw, 'ctx>,
}

/// One prefill plus speculative decode from fresh target and draft sessions.
pub(in crate::kernels::cuda) struct SpeculativeDecode {
    pub(in crate::kernels::cuda) committed_output_timing: CommittedOutputTimingReport,
    /// `output_tokens` IDs, fewer only when the stop set ended the decode; the
    /// first is the prefill selection.
    pub(in crate::kernels::cuda) tokens: Vec<u32>,
    /// Target prefill forward plus the hidden export the draft prefill reads.
    pub(in crate::kernels::cuda) prefill_seconds: f64,
    pub(in crate::kernels::cuda) draft_prefill_seconds: f64,
    /// Speculative loop from its first round to the final stream drain.
    pub(in crate::kernels::cuda) decode_seconds: f64,
    pub(in crate::kernels::cuda) final_cursor_past: usize,
    pub(in crate::kernels::cuda) speculation: SpeculationSummary,
}

impl<'a, 'm, 'w, 'dw, 'ctx> Speculator<'a, 'm, 'w, 'dw, 'ctx> {
    pub(in crate::kernels::cuda) fn decode_timed(
        &self,
        prompt: &[u32],
        depth: VerifyDepth,
        output_tokens: OutputTokens,
        stop: Stop,
    ) -> Result<(
        SpeculativeDecode,
        crate::kernels::request_timing::RequestTimingReport,
    )> {
        ensure!(
            self.engines.request_clock.borrow().is_none(),
            "request clock already active"
        );
        *self.engines.request_clock.borrow_mut() = Some(super::request_clock::RequestClock::new());
        let result = self.decode(prompt, depth, output_tokens, stop);
        let clock = self
            .engines
            .request_clock
            .borrow_mut()
            .take()
            .ok_or_else(|| anyhow::anyhow!("request clock missing"))?;
        let decoded = result?;
        let timing = clock.returned()?;
        ensure!(
            decoded.tokens.len() == timing.retained_outputs,
            "MTP timing output mismatch"
        );
        Ok((decoded, timing))
    }

    /// Benchmark-only clock lead on the target prefill stream, outside every timer.
    pub(in crate::kernels::cuda) fn bench_clock_lead(&self, duration_us: u64) -> Result<()> {
        crate::kernels::cuda::resident_model_bench::clock_lead::launch(
            self.engines.context,
            self.engines.module,
            Some(&self.engines.stream.stream),
            duration_us,
        )
    }

    /// `stream` must come from `recorded_stream`.
    pub(in crate::kernels::cuda) fn new(
        stream: &'a StreamForward<'m, 'w, 'ctx>,
        draft: &'a NativeModel<'dw, 'ctx>,
        config: &'a DecoderConfig,
        digest_gdn_state: bool,
    ) -> Result<Self> {
        let mut engines = Engines::for_stream(stream, Draft::Native(draft), config);
        engines.reuse_enabled = crate::kernels::mtp_session_reuse::current()?
            == crate::kernels::mtp_session_reuse::Mode::On;
        engines.digest_gdn_state = digest_gdn_state;
        Ok(Self { engines })
    }

    pub(in crate::kernels::cuda) fn decode(
        &self,
        prompt: &[u32],
        depth: VerifyDepth,
        output_tokens: OutputTokens,
        stop: Stop,
    ) -> Result<SpeculativeDecode> {
        let output_tokens = output_tokens.get();
        let base = self.engines.prefill(prompt, None)?;
        let prefill_seconds = base.seconds;
        let speculated = self.engines.speculate(
            base,
            prompt,
            depth.get(),
            output_tokens,
            stop.tokens(),
            None,
        )?;
        self.engines.context.synchronize()?;
        let expected_past =
            prompt.len() + speculated.tokens.len() - 1 + speculated.discarded_after_stop;
        ensure!(
            speculated.target_past == expected_past,
            "speculative decode cursor ended at {}, expected {expected_past}",
            speculated.target_past
        );
        let mut speculation = SpeculationSummary::from_run(&speculated, depth.get(), stop.name());
        speculation.gdn_state_digest = speculated.gdn_state_digest;
        Ok(SpeculativeDecode {
            committed_output_timing: speculated.committed_output_timing,
            tokens: speculated.tokens,
            prefill_seconds,
            draft_prefill_seconds: speculated.draft_prefill_seconds,
            decode_seconds: speculated.seconds,
            final_cursor_past: speculated.target_past,
            speculation,
        })
    }

    pub(in crate::kernels::cuda) fn report(&self) -> Value {
        let mut report = self.engines.stream.report();
        report["mtp_ops"] = json!({
            "env": crate::kernels::mtp_ops::NORMS_ENV,
            "selected": crate::kernels::mtp_ops::norms().map_or("invalid", |v| if v { "on" } else { "off" }),
            "arithmetic": "EXACT", "scope": "native MTP width-5120 norms, rows 1..=5; eager and graph",
        });
        let (applied, existing) = crate::kernels::mtp_ops::attention_counts();
        report["mtp_attention"] = json!({
            "env": crate::kernels::mtp_ops::ATTENTION_ENV,
            "selected": crate::kernels::mtp_ops::attention().map_or("invalid", |m| m.name()),
            "applied": applied, "existing": existing,
            "counts_are": "process BF16 draft attention preparations (eager per call, graph per build) that took the candidate / the existing path",
            "arithmetic": "CHANGED", "scope": "native MTP BF16 grouped MMA and natural merge; eager and graph",
            "fp8": "existing path; spilling candidate withdrawn",
        });
        report["mtp_fp8_warp_query"] = json!({
            "env": crate::kernels::kv_dtype::grouped_warp::ENV,
            "selected": crate::kernels::kv_dtype::grouped_warp::selected()
                .map_or("invalid", |v| if v { "on" } else { "off" }),
            "kernels": crate::kernels::kv_dtype::grouped_warp::KERNELS,
            "arithmetic": "EXACT", "scope": "native MTP FP8 draft single-row partial; eager and graph",
        });
        report["mtp_q8_prefill_schedule"] = match crate::kernels::mtp_q8_prefill_schedule::current()
        {
            Ok(choices) => json!({
                "fc": format!("{:?}", choices.fc),
                "kv": format!("{:?}", choices.kv),
                "vector_fc_enqueues": match &self.engines.draft {
                    Draft::Native(model) => model.vector_fc_enqueues(),
                    Draft::Legacy(_) => 0,
                },
                "mma_fc_enqueues": match &self.engines.draft {
                    Draft::Native(model) => model.mma_fc_enqueues(),
                    Draft::Legacy(_) => 0,
                },
                "counts_are": "successful native wide FC host enqueues; includes warmup, excludes graph replays",
                "scope": "process selectors; explicit legacy paired-wide mode overrides both",
            }),
            Err(error) => json!({"error":error.to_string()}),
        };
        report["mtp_prefill_chunk_head"] = match super::super::head_schedule::mtp_chunk_head() {
            Ok(mode) => json!({
                "env": super::super::head_schedule::MTP_CHUNK_HEAD_ENV,
                "selected": mode.name(),
                "default": "skip",
                "nonfinal_head": mode.mtp_selects_head(false),
                "final_head": mode.mtp_selects_head(true),
                "hidden_export": "every chunk",
                "scope": "target MTP prefill; fresh, reused, and fused placement",
            }),
            Err(error) => json!({
                "env": super::super::head_schedule::MTP_CHUNK_HEAD_ENV,
                "selected": "invalid",
                "error": error.to_string(),
            }),
        };
        report["device_proposal"] = json!({
            "env": crate::kernels::device_proposal::ENV,
            "selected": crate::kernels::device_proposal::current().map_or("invalid", |m| m.name()),
            "rounds": self.engines.device_proposal_rounds.get(),
            "scope": "host-seed-device-suffix rounds with 2..=4 proposals; eager and graph verify",
        });
        report["mtp_session_reuse"] = json!({
            "env": crate::kernels::mtp_session_reuse::ENV,
            "selected": if self.engines.reuse_enabled {
                crate::kernels::mtp_session_reuse::Mode::On.name()
            } else {
                crate::kernels::mtp_session_reuse::Mode::Off.name()
            },
            "reused_requests": self.engines.reused_requests.get(),
        });
        report
    }

    /// Warm every possible tail row count and the M=1 final step outside the
    /// repetition timer. The ordinary warmup covers the full verify window.
    pub(in crate::kernels::cuda) fn warm_reuse_graphs(
        &self,
        prompt: &[u32],
        depth: VerifyDepth,
    ) -> Result<()> {
        if self.engines.reuse_enabled {
            for outputs in 2..=depth.get() + 1 {
                self.decode(prompt, depth, OutputTokens::try_from(outputs)?, Stop::None)?;
            }
        }
        Ok(())
    }
}
