//! What an audit tells a plugin besides its status: why a turn was not
//! audited, and what this node did to the peer on a failure.
//!
//! Each reason is a row of the "No audit" table in `docs/RECEIPTS.md`. The
//! codes are this node's own words, so no peer text reaches a plugin.

/// Why a turn got no audit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoAuditReason {
    PeerAdvertisesNoReceipts,
    ModelNameNotAuditable,
    ReceiptNamesAnotherModel,
    ReceiptModelNotHuggingFace,
    ReceiptModelNotCommit,
    ReceiptVersion,
    BackendOrWeightsUnsupported,
    CommitBudgetSpent,
    WorkersBusy,
    WorkersOff,
    ShuttingDown,
    ChallengeWindowPassed,
    TurnNoLongerHeld,
    AttentionRowsNotChecked,
    ClaimedModelNotOpened,
    ChecksCouldNotRun,
    ResponseNotWhole,
}

impl NoAuditReason {
    /// The code plugins read. It is public once released.
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::PeerAdvertisesNoReceipts => "peer_advertises_no_receipts",
            Self::ModelNameNotAuditable => "model_name_not_auditable",
            Self::ReceiptNamesAnotherModel => "receipt_names_another_model",
            Self::ReceiptModelNotHuggingFace => "receipt_model_not_hugging_face",
            Self::ReceiptModelNotCommit => "receipt_model_not_commit",
            Self::ReceiptVersion => "receipt_version",
            Self::BackendOrWeightsUnsupported => "backend_or_weights_unsupported",
            Self::CommitBudgetSpent => "commit_budget_spent",
            Self::WorkersBusy => "workers_busy",
            Self::WorkersOff => "workers_off",
            Self::ShuttingDown => "shutting_down",
            Self::ChallengeWindowPassed => "challenge_window_passed",
            Self::TurnNoLongerHeld => "turn_no_longer_held",
            Self::AttentionRowsNotChecked => "attention_rows_not_checked",
            Self::ClaimedModelNotOpened => "claimed_model_not_opened",
            Self::ChecksCouldNotRun => "checks_could_not_run",
            Self::ResponseNotWhole => "response_not_whole",
        }
    }
}

/// What this node did to the peer on a failed audit. It is this node's own
/// local action, not a judgement of the peer that travels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PeerAction {
    /// A strike was counted and no block was due.
    Strike,
    /// This audit blocked the peer, until `until_ms` when the block is timed.
    Blocked { until_ms: Option<u64> },
    /// A block was due and this audit applied none: it was refused, or not
    /// saved. The peer can still be blocked by an earlier block.
    NotBlocked,
}

impl PeerAction {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::Strike => "strike",
            Self::Blocked { .. } => "blocked",
            Self::NotBlocked => "not_blocked",
        }
    }

    pub(crate) fn blocked_until_ms(self) -> Option<u64> {
        match self {
            Self::Blocked { until_ms } => until_ms,
            Self::Strike | Self::NotBlocked => None,
        }
    }
}
