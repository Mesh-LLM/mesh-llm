//! Explicit, request-local head qualification. Never changes process selectors.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[path = "cuda/stream_forward/prefill_boundary_check/compare.rs"]
pub mod compare;
pub mod host_timing;
pub mod prefix_replay;
pub mod quota_replay;
pub mod replay;
#[path = "cuda/stream_forward/prefill_boundary_check/scenarios.rs"]
pub mod scenarios;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ChunkHead {
    Run,
    Skip,
}

impl ChunkHead {
    pub const fn selects(self, terminal: bool) -> bool {
        match self {
            Self::Run => true,
            Self::Skip => terminal,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Path {
    Fresh,
    Retained,
    Fused,
    RetainedFused,
}

impl Path {
    pub const fn retained(self) -> bool {
        matches!(self, Self::Retained | Self::RetainedFused)
    }
    pub const fn fused(self) -> bool {
        matches!(self, Self::Fused | Self::RetainedFused)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Graph {
    Off,
    Auto,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kv {
    Bf16,
    Fp8,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Failure {
    #[default]
    None,
    ForwardAt(usize),
    ExportAt(usize),
    FinalDrain,
    WrongExtentReuse,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryCheckRequest {
    pub tokens: Vec<u32>,
    pub chunk_rows: usize,
    pub capacity: usize,
    pub output_tokens: usize,
    pub path: Path,
    pub depth: usize,
    pub graph: Graph,
    pub kv: Kv,
    #[serde(default)]
    pub stop_tokens: Vec<u32>,
    #[serde(default)]
    pub failure: Failure,
}

impl BoundaryCheckRequest {
    /// Structural admission only. Capacity rejection is exercised by the real loop.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.tokens.is_empty(),
            "boundary check requires prompt tokens"
        );
        ensure!(
            matches!(self.chunk_rows, 512 | 2048),
            "chunk rows must be 512 or 2048"
        );
        ensure!(
            (1..=262_144).contains(&self.capacity),
            "capacity outside model range"
        );
        ensure!(matches!(self.depth, 1 | 4), "depth must be 1 or 4");
        ensure!(
            (2..=256).contains(&self.output_tokens),
            "output tokens must be 2..=256"
        );
        match self.failure {
            Failure::ForwardAt(index) | Failure::ExportAt(index) => {
                ensure!(
                    index < self.chunks().len(),
                    "fault chunk index is out of range"
                );
            }
            Failure::WrongExtentReuse => {
                ensure!(self.path.retained(), "wrong extent requires retained path")
            }
            Failure::None | Failure::FinalDrain => {}
        }
        self.required_capacity()?;
        Ok(())
    }

    pub fn required_capacity(&self) -> Result<usize> {
        self.tokens
            .len()
            .checked_add(
                self.output_tokens
                    .checked_sub(1)
                    .context("zero output budget")?,
            )
            .and_then(|rows| {
                self.depth
                    .checked_add(1)
                    .and_then(|reserve| rows.checked_add(reserve))
            })
            .context("boundary check required extent overflows usize")
    }

    pub fn chunks(&self) -> Vec<(usize, usize)> {
        (0..self.tokens.len())
            .step_by(self.chunk_rows)
            .map(|first| (first, self.chunk_rows.min(self.tokens.len() - first)))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    TargetExported,
    DraftAppended,
    DraftInitialized,
}

/// Actual body launches, in order, excluding vocabulary head and selection.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Dispatch {
    pub body_entries: Vec<String>,
    pub head_launches: usize,
    pub selection_launches: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Boundary {
    pub index: usize,
    pub first: usize,
    pub rows: usize,
    pub phase: Phase,
    pub target: compare::State,
    pub draft: Option<compare::State>,
    pub hidden: compare::Blob,
    pub terminal_logits: Option<compare::Blob>,
    pub terminal_token: Option<u32>,
    pub dispatch: Dispatch,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FailureSite {
    Forward(usize),
    Export(usize),
    FinalDrain,
    WrongExtentReuse,
    Capacity,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FailureReceipt {
    pub site: FailureSite,
    pub error: String,
    pub target_poisoned: bool,
    pub draft_poisoned: Option<bool>,
    pub retained_owner: bool,
    pub live_readers: usize,
    pub streams_drained: bool,
    pub stale_hidden_readable: bool,
    pub next_request_succeeded: bool,
    pub rejected_before_mutation: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Continuation {
    pub ordinary_ids: Vec<u32>,
    pub speculative_ids: Vec<u32>,
    pub accepted: Vec<usize>,
    pub rounds: Vec<RoundEvidence>,
    pub verify_comparisons: Vec<VerifyComparison>,
    pub stopped: bool,
    pub discarded_after_stop: usize,
    pub target: compare::State,
    pub draft: compare::State,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VerifyComparison {
    pub round: usize,
    pub inputs: Vec<u32>,
    pub serial_ids: Vec<u32>,
    pub serial_top_two: Vec<[[u32; 2]; 2]>,
    pub batched_top_two: Vec<[[u32; 2]; 2]>,
    pub batched_ids: Vec<u32>,
    pub full_state_mismatch: Option<String>,
    pub accepted_state_mismatch: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub enum CursorPhase {
    Verify,
    Fold,
    Teacher,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct CursorObservation {
    pub round: usize,
    pub phase: CursorPhase,
    pub target: usize,
    pub draft: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct RoundEvidence {
    pub base: usize,
    pub proposals: usize,
    pub accepted: usize,
    pub observed: Vec<CursorObservation>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Trial {
    pub boundaries: Vec<Boundary>,
    pub continuation: Option<Continuation>,
    pub failure: Option<FailureReceipt>,
    /// True only after a complete, different same-extent request in this engine.
    pub retained_primed: bool,
    /// Resolved actual draft bulk width, needed to prove fused append frontier.
    pub draft_chunk_rows: usize,
}

/// The closure must execute the shared production loops, not an alternate prefill.
pub fn qualify(
    request: &BoundaryCheckRequest,
    mut real_loop: impl FnMut(ChunkHead) -> Result<Trial>,
) -> Result<serde_json::Value> {
    request.validate()?;
    let run = real_loop(ChunkHead::Run)?;
    let skip = real_loop(ChunkHead::Skip)?;
    let verdict = host_timing::span("compare", || compare::trials(request, &run, &skip));
    Ok(serde_json::json!({
        "schema": "prefill-boundary-v2", "all_passed": verdict.is_ok(),
        "error": verdict.err().map(|error| format!("{error:#}")),
        "request": request, "run": run, "skip": skip,
        "claim": "phase-b-evidence-only",
    }))
}

pub struct LoadRequest<'a> {
    pub sidecars: &'a std::path::Path,
    pub artifact: &'a mut crate::artifact::model_source::ModelArtifact,
    pub objects: &'a [crate::artifact::schema::Object],
    pub config: &'a super::DecoderConfig,
    pub ptx: &'a str,
    pub device: i32,
    pub case: &'a BoundaryCheckRequest,
}

pub fn run(request: LoadRequest<'_>) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    {
        super::cuda::stream_forward::prefill_boundary_check::run(request)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = request;
        anyhow::bail!("prefill boundary qualification requires Linux CUDA")
    }
}

#[cfg(test)]
#[path = "cuda/stream_forward/prefill_boundary_check/tests.rs"]
mod tests;
