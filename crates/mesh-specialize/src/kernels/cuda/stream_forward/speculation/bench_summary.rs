use super::accounting::{PhaseSeconds, Totals};
use crate::kernels::bench_gdn_state_digest::StateDigest;
use serde::Serialize;

#[derive(Debug, Default, Serialize)]
pub(in crate::kernels::cuda) struct SpeculationSummary {
    pub(in crate::kernels::cuda) mode: String,
    pub(in crate::kernels::cuda) draft_token_mode: String,
    pub(in crate::kernels::cuda) depth: usize,
    pub(in crate::kernels::cuda) rounds: usize,
    pub(in crate::kernels::cuda) drafted: usize,
    pub(in crate::kernels::cuda) accepted: usize,
    pub(in crate::kernels::cuda) acceptance_rate: Option<f64>,
    pub(in crate::kernels::cuda) verify_argmax_chain_equal: bool,
    pub(in crate::kernels::cuda) verify_chain_mismatched_rounds: usize,
    pub(in crate::kernels::cuda) all_accepted_rounds: usize,
    pub(in crate::kernels::cuda) accepted_per_round: Vec<usize>,
    pub(in crate::kernels::cuda) verify_rows: usize,
    pub(in crate::kernels::cuda) fold_rows: usize,
    pub(in crate::kernels::cuda) phase_seconds: PhaseSeconds,
    pub(in crate::kernels::cuda) draft_past: usize,
    pub(in crate::kernels::cuda) stop: String,
    pub(in crate::kernels::cuda) stopped: bool,
    pub(in crate::kernels::cuda) discarded_after_stop: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::kernels::cuda) gdn_state_digest: Option<StateDigest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::kernels::cuda) gdn_alternate_bank_bytes: Option<usize>,
}

impl SpeculationSummary {
    pub(super) fn from_run(run: &super::decode::Speculated, depth: usize, stop: &str) -> Self {
        let totals: &Totals = &run.totals;
        Self {
            mode: format!("mtp{depth}"),
            draft_token_mode: run.token_mode.name().into(),
            depth,
            rounds: totals.rounds,
            drafted: totals.drafted,
            accepted: totals.accepted,
            acceptance_rate: totals.acceptance_rate(),
            verify_argmax_chain_equal: totals.chain_mismatched_rounds == 0,
            verify_chain_mismatched_rounds: totals.chain_mismatched_rounds,
            all_accepted_rounds: totals.all_accepted_rounds,
            accepted_per_round: Totals::accepted_counts(&run.rounds),
            verify_rows: totals.verify_rows,
            fold_rows: totals.fold_rows,
            phase_seconds: totals.phase_seconds,
            draft_past: run.draft_past,
            stop: stop.into(),
            stopped: run.stopped,
            discarded_after_stop: run.discarded_after_stop,
            gdn_state_digest: None,
            gdn_alternate_bank_bytes: run.gdn_alternate_bank_bytes,
        }
    }
}
