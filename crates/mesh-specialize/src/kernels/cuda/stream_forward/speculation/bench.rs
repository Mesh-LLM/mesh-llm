//! Speculative-only decode for `qwen-model-bench`: prefill, then the same
//! `Engines::speculate` loop the check runs, without the reference fork.

use super::{accounting::Totals, decode::Engines};
use crate::kernels::{
    DecoderConfig,
    committed_output_timing::CommittedOutputTimingReport,
    cuda::{
        resident_native_mtp_forward::Model as NativeModel, resident_speculation::Draft,
        stream_forward::StreamForward,
    },
    stream_verify_check::{
        VerifyDepth,
        speculation::{OutputTokens, mode::Mode, stop::Stop},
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
    pub(in crate::kernels::cuda) speculation: Value,
}

impl<'a, 'm, 'w, 'dw, 'ctx> Speculator<'a, 'm, 'w, 'dw, 'ctx> {
    /// `stream` must come from `recorded_stream`.
    pub(in crate::kernels::cuda) fn new(
        stream: &'a StreamForward<'m, 'w, 'ctx>,
        draft: &'a NativeModel<'dw, 'ctx>,
        config: &'a DecoderConfig,
    ) -> Result<Self> {
        let mut engines = Engines::for_stream(stream, Draft::Native(draft), config);
        engines.reuse_enabled = crate::kernels::mtp_session_reuse::current()?
            == crate::kernels::mtp_session_reuse::Mode::On;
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
        let base = self.engines.prefill(prompt)?;
        let prefill_seconds = base.seconds;
        let speculated =
            self.engines
                .speculate(base, prompt, depth.get(), output_tokens, stop.tokens())?;
        self.engines.context.synchronize()?;
        let expected_past =
            prompt.len() + speculated.tokens.len() - 1 + speculated.discarded_after_stop;
        ensure!(
            speculated.target_past == expected_past,
            "speculative decode cursor ended at {}, expected {expected_past}",
            speculated.target_past
        );
        let totals: &Totals = &speculated.totals;
        let speculation = json!({
            "mode": Mode::Mtp(depth).name(),
            "draft_token_mode": speculated.token_mode.name(),
            "depth": depth.get(),
            "rounds": totals.rounds,
            "drafted": totals.drafted,
            "accepted": totals.accepted,
            "acceptance_rate": totals.acceptance_rate(),
            "verify_argmax_chain_equal": totals.chain_mismatched_rounds == 0,
            "verify_chain_mismatched_rounds": totals.chain_mismatched_rounds,
            "all_accepted_rounds": totals.all_accepted_rounds,
            "accepted_per_round": Totals::accepted_counts(&speculated.rounds),
            "verify_rows": totals.verify_rows,
            "fold_rows": totals.fold_rows,
            "phase_seconds": totals.phase_seconds,
            "draft_past": speculated.draft_past,
            "stop": stop.name(),
            "stopped": speculated.stopped,
            "discarded_after_stop": speculated.discarded_after_stop,
        });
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
