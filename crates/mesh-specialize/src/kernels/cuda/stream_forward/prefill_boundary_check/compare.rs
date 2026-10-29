//! Defined-state read plan and byte comparator; unused capacity is never read.
use super::{Boundary, BoundaryCheckRequest, ChunkHead, Failure, FailureSite, Kv, Phase, Trial};
use crate::engine::layout::Layout;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

#[path = "snapshot.rs"]
mod snapshot;
pub use snapshot::{Blob, SNAPSHOT_CHUNK_BYTES};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Range {
    pub name: String,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Region {
    pub range: Range,
    pub data: Blob,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct State {
    pub past: usize,
    pub capacity: usize,
    pub poisoned: bool,
    pub regions: Vec<Region>,
}

/// One target prefill chunk: its first prompt row and row count.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PlannedChunk {
    pub first: usize,
    pub rows: usize,
}

/// Pure chunk partition and per-chunk head decision for one policy.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ChunkPlan {
    pub chunk_count: usize,
    pub chunks: Vec<PlannedChunk>,
    pub head_selection: Vec<bool>,
}

pub const fn policy_name(policy: ChunkHead) -> &'static str {
    match policy {
        ChunkHead::Run => "run",
        ChunkHead::Skip => "skip",
    }
}

/// Plans every chunk and proves the policy's head selection. Under `run` every
/// chunk selects; under `skip` only the final chunk selects.
pub fn chunk_plan(rows: usize, chunk_rows: usize, policy: ChunkHead) -> Result<ChunkPlan> {
    ensure!(
        rows > 0 && chunk_rows > 0,
        "chunk plan requires nonempty extents"
    );
    let mut chunks = Vec::with_capacity(rows.div_ceil(chunk_rows));
    for first in (0..rows).step_by(chunk_rows) {
        chunks.push(PlannedChunk {
            first,
            rows: chunk_rows.min(rows - first),
        });
    }
    let head_selection = chunks
        .iter()
        .map(|chunk| policy.selects(chunk.first + chunk.rows == rows))
        .collect::<Vec<_>>();
    ensure!(
        chunks.len() == rows.div_ceil(chunk_rows),
        "chunk plan lost or duplicated a chunk"
    );
    ensure!(
        head_selection.last() == Some(&true),
        "final chunk must select a head under every policy"
    );
    match policy {
        ChunkHead::Run => ensure!(
            head_selection.iter().all(|&selected| selected),
            "run policy must select every chunk head"
        ),
        ChunkHead::Skip => ensure!(
            head_selection[..chunks.len() - 1]
                .iter()
                .all(|&selected| !selected),
            "skip policy must select only the final chunk head"
        ),
    }
    Ok(ChunkPlan {
        chunk_count: chunks.len(),
        chunks,
        head_selection,
    })
}

/// Compares the two policies' partitions and their expected head selections.
pub fn chunk_head_plans(run: &ChunkPlan, skip: &ChunkPlan) -> Result<()> {
    ensure!(
        run.chunk_count > 0
            && run.head_selection.len() == run.chunk_count
            && skip.chunk_count > 0
            && skip.head_selection.len() == skip.chunk_count,
        "chunk-head plan is missing chunks or selections"
    );
    ensure!(
        run.chunk_count == skip.chunk_count,
        "chunk-head policies produced different chunk counts"
    );
    ensure!(
        run.chunks == skip.chunks,
        "chunk-head policies produced different chunk partitions"
    );
    ensure!(
        run.head_selection.iter().all(|&selected| selected),
        "run policy did not select every chunk head"
    );
    ensure!(
        skip.head_selection.last() == Some(&true)
            && skip.head_selection[..skip.chunk_count - 1]
                .iter()
                .all(|&selected| !selected),
        "skip policy did not select only the final chunk head"
    );
    Ok(())
}

pub fn defined_ranges(layout: &Layout, past: usize, capacity: usize, kv: Kv) -> Result<Vec<Range>> {
    ensure!(capacity > 0 && past <= capacity, "invalid state frontier");
    layout
        .regions
        .iter()
        .map(|region| {
            let length = usize::try_from(region.length)?;
            let row_bytes =
                if region.name.ends_with(".attention.k") || region.name.ends_with(".attention.v") {
                    Some(match kv {
                        Kv::Bf16 => 2048,
                        Kv::Fp8 => 1024,
                    })
                } else if region.name.ends_with(".attention.k_scale")
                    || region.name.ends_with(".attention.v_scale")
                {
                    ensure!(kv == Kv::Fp8, "scale in BF16 layout");
                    Some(8)
                } else if region.name.ends_with(".attention.k_status")
                    || region.name.ends_with(".attention.v_status")
                {
                    ensure!(kv == Kv::Fp8, "status in BF16 layout");
                    Some(16)
                } else {
                    ensure!(
                        region.name.ends_with(".gdn.history")
                            || region.name.ends_with(".gdn.recurrent"),
                        "unclassified state region {}",
                        region.name
                    );
                    None
                };
            let bytes = match row_bytes {
                Some(stride) => {
                    ensure!(
                        capacity.checked_mul(stride) == Some(length),
                        "KV plane extent mismatch: {}",
                        region.name
                    );
                    past.checked_mul(stride)
                        .context("valid KV extent overflow")?
                }
                None => length,
            };
            Ok(Range {
                name: region.name.clone(),
                offset: 0,
                bytes,
            })
        })
        .collect()
}

pub fn read_defined(
    sidecars: &std::path::Path,
    layout: &Layout,
    past: usize,
    capacity: usize,
    poisoned: bool,
    kv: Kv,
    mut read: impl FnMut(&str, usize, &mut [u8]) -> Result<()>,
) -> Result<State> {
    ensure!(!poisoned, "cannot snapshot incomplete/poisoned state");
    let mut regions = Vec::new();
    for range in defined_ranges(layout, past, capacity, kv)? {
        let data = Blob::capture(sidecars, range.bytes, |offset, bytes| {
            read(&range.name, range.offset + offset, bytes)
        })?;
        regions.push(Region { range, data });
    }
    Ok(State {
        past,
        capacity,
        poisoned,
        regions,
    })
}

pub fn bytes(label: &str, left: &[u8], right: &[u8]) -> Result<()> {
    ensure!(
        left.len() == right.len(),
        "{label}: extent {} != {}",
        left.len(),
        right.len()
    );
    if let Some(index) = left.iter().zip(right).position(|(a, b)| a != b) {
        bail!(
            "{label}: first mismatch byte {index}: {} != {}",
            left[index],
            right[index]
        );
    }
    Ok(())
}

pub fn states(label: &str, left: &State, right: &State) -> Result<()> {
    ensure!(
        (left.past, left.capacity, left.poisoned) == (right.past, right.capacity, right.poisoned)
            && !left.poisoned,
        "{label}: cursor/capacity/poison mismatch"
    );
    ensure!(
        left.regions.len() == right.regions.len(),
        "{label}: region count mismatch"
    );
    for (a, b) in left.regions.iter().zip(&right.regions) {
        ensure!(
            a.range == b.range && a.data.len() == a.range.bytes && b.data.len() == b.range.bytes,
            "{label}: defined region extent mismatch"
        );
        a.data
            .compare(&format!("{label}/{}", a.range.name), &b.data)?;
    }
    Ok(())
}

fn complete_state(state: &State, target: bool, request: &BoundaryCheckRequest) -> Result<()> {
    ensure!(
        state.capacity == request.capacity && !state.poisoned,
        "invalid completed state owner"
    );
    let kv = if target {
        request.kv
    } else if state
        .regions
        .iter()
        .any(|r| r.range.name.ends_with("_scale"))
    {
        Kv::Fp8
    } else {
        Kv::Bf16
    };
    let layout = if target {
        crate::packages::qwen3_8_27b::schedule::Schedule::with_kv_dtype(
            state.capacity,
            match kv {
                Kv::Bf16 => crate::kernels::kv_dtype::KvDtype::Bf16,
                Kv::Fp8 => crate::kernels::kv_dtype::KvDtype::Fp8,
            },
        )?
        .states
    } else {
        let rows = u64::try_from(state.capacity)?;
        let bytes = |stride| {
            rows.checked_mul(stride)
                .context("draft layout extent overflow")
        };
        let mut regions = vec![
            (
                "mtp.attention.k".into(),
                bytes(if kv == Kv::Fp8 { 1024 } else { 2048 })?,
            ),
            (
                "mtp.attention.v".into(),
                bytes(if kv == Kv::Fp8 { 1024 } else { 2048 })?,
            ),
        ];
        if kv == Kv::Fp8 {
            for (name, stride) in [
                ("k_scale", 8),
                ("v_scale", 8),
                ("k_status", 16),
                ("v_status", 16),
            ] {
                regions.push((format!("mtp.attention.{name}"), bytes(stride)?));
            }
        }
        Layout::new(regions)?
    };
    let expected = defined_ranges(&layout, state.past, state.capacity, kv)?;
    ensure!(
        state.regions.len() == expected.len(),
        "missing/extra persistent state regions"
    );
    for (actual, expected) in state.regions.iter().zip(expected) {
        ensure!(
            actual.range == expected && actual.data.len() == expected.bytes,
            "noncanonical defined state range"
        );
        if actual.range.name.ends_with("_status") {
            ensure!(
                actual.data.all_zero()?,
                "FP8 encode failure in defined state"
            );
        }
    }
    Ok(())
}

fn boundary_equal(left: &Boundary, right: &Boundary) -> Result<()> {
    ensure!(
        (left.index, left.first, left.rows, left.phase)
            == (right.index, right.first, right.rows, right.phase),
        "boundary identity/phase mismatch"
    );
    states("target", &left.target, &right.target)?;
    match (&left.draft, &right.draft) {
        (Some(a), Some(b)) => states("draft", a, b)?,
        (None, None) => {}
        (Some(_), None) | (None, Some(_)) => bail!("draft presence mismatch"),
    }
    left.hidden.compare("exported hidden", &right.hidden)?;
    optional_blob(
        "terminal logits",
        &left.terminal_logits,
        &right.terminal_logits,
    )?;
    ensure!(
        left.terminal_token == right.terminal_token,
        "terminal selection mismatch"
    );
    ensure!(
        !left.dispatch.body_entries.is_empty()
            && left.dispatch.body_entries == right.dispatch.body_entries,
        "actual body entry sequence differs or is missing"
    );
    Ok(())
}

fn validate_boundaries(
    request: &BoundaryCheckRequest,
    trial: &Trial,
    policy: ChunkHead,
) -> Result<()> {
    ensure!(
        !request.path.retained() || trial.retained_primed,
        "retained path was not primed"
    );
    let chunks = request.chunks();
    ensure!(
        trial.boundaries.len() == chunks.len() + 1,
        "missing/extra boundary receipts"
    );
    for (index, &(first, rows)) in chunks.iter().enumerate() {
        let boundary = &trial.boundaries[index];
        let end = first + rows;
        let terminal = end == request.tokens.len();
        complete_state(&boundary.target, true, request)?;
        ensure!(
            (boundary.index, boundary.first, boundary.rows) == (index, first, rows),
            "chunk identity mismatch"
        );
        ensure!(
            boundary.target.past == end && boundary.target.capacity == request.capacity,
            "target frontier mismatch"
        );
        ensure!(
            boundary.hidden.len() == end.checked_mul(10240).context("hidden extent overflow")?,
            "hidden active extent mismatch"
        );
        ensure!(
            boundary.phase
                == if request.path.fused() {
                    Phase::DraftAppended
                } else {
                    Phase::TargetExported
                },
            "wrong chunk phase"
        );
        match &boundary.draft {
            None => ensure!(
                !request.path.fused() && !request.path.retained(),
                "missing actual draft"
            ),
            Some(draft) => {
                complete_state(draft, false, request)?;
                ensure!(
                    request.path.fused() || request.path.retained(),
                    "artificial fresh draft"
                );
                ensure!(
                    draft.capacity == request.capacity,
                    "draft capacity mismatch"
                );
                if !request.path.fused() {
                    ensure!(
                        draft.past == 0,
                        "retained draft advanced before initialization"
                    );
                } else {
                    ensure!(
                        (6..=2048).contains(&trial.draft_chunk_rows),
                        "invalid resolved draft bulk width"
                    );
                    let expected =
                        fused_frontier(request.tokens.len(), end, trial.draft_chunk_rows);
                    ensure!(draft.past == expected, "invalid fused draft frontier");
                }
            }
        }
        let selected = policy.selects(terminal);
        ensure!(
            (boundary.dispatch.head_launches > 0) == selected
                && boundary.dispatch.selection_launches == usize::from(selected),
            "actual head/selection dispatch mismatch"
        );
        ensure!(
            boundary.terminal_token.is_some() == terminal
                && boundary.terminal_logits.is_some() == terminal,
            "terminal result missing or nonterminal result published"
        );
        if let Some(logits) = &boundary.terminal_logits {
            ensure!(
                logits.len() == 248320 * 2,
                "terminal vocabulary extent mismatch"
            );
        }
    }
    let initialized = &trial.boundaries[chunks.len()];
    complete_state(&initialized.target, true, request)?;
    complete_state(
        initialized
            .draft
            .as_ref()
            .context("initialized draft missing")?,
        false,
        request,
    )?;
    let terminal = &trial.boundaries[chunks.len() - 1];
    states(
        "target unchanged during draft initialization",
        &terminal.target,
        &initialized.target,
    )?;
    ensure!(
        initialized.terminal_token == terminal.terminal_token,
        "initialization lost terminal result or hidden rows"
    );
    initialized
        .hidden
        .compare("initialization hidden", &terminal.hidden)?;
    optional_blob(
        "initialization logits",
        &initialized.terminal_logits,
        &terminal.terminal_logits,
    )?;
    ensure!(
        initialized.phase == Phase::DraftInitialized
            && initialized.target.past == request.tokens.len()
            && initialized
                .draft
                .as_ref()
                .is_some_and(|d| d.past == request.tokens.len()),
        "missing initialized draft frontier"
    );
    Ok(())
}

fn optional_blob(label: &str, left: &Option<Blob>, right: &Option<Blob>) -> Result<()> {
    match (left, right) {
        (Some(a), Some(b)) => a.compare(label, b),
        (None, None) => Ok(()),
        _ => bail!("{label}: presence mismatch"),
    }
}

pub(super) fn fused_frontier(prompt: usize, available: usize, width: usize) -> usize {
    let head = prompt - ((prompt - 1) % 5 + 1);
    if available >= head {
        head
    } else {
        available / width * width
    }
}

pub fn expected_failure(request: &BoundaryCheckRequest) -> Result<Option<FailureSite>> {
    // Capacity admission precedes injection. An out-of-capacity case cannot claim a fault hit.
    if request.required_capacity()? > request.capacity {
        return Ok(Some(FailureSite::Capacity));
    }
    Ok(match request.failure {
        Failure::None => None,
        Failure::ForwardAt(i) => Some(FailureSite::Forward(i)),
        Failure::ExportAt(i) => Some(FailureSite::Export(i)),
        Failure::FinalDrain => Some(FailureSite::FinalDrain),
        Failure::WrongExtentReuse => Some(FailureSite::WrongExtentReuse),
    })
}

fn failed_trial(request: &BoundaryCheckRequest, trial: &Trial, site: &FailureSite) -> Result<()> {
    let receipt = trial
        .failure
        .as_ref()
        .context("expected error did not occur")?;
    ensure!(
        &receipt.site == site && !receipt.error.is_empty(),
        "wrong error site or swallowed error"
    );
    ensure!(
        trial.continuation.is_none(),
        "failed trial published continuation"
    );
    ensure!(
        !receipt.retained_owner
            && receipt.live_readers == 0
            && receipt.streams_drained
            && !receipt.stale_hidden_readable
            && receipt.next_request_succeeded,
        "failed request cleanup/recovery mismatch"
    );
    match site {
        FailureSite::Capacity | FailureSite::WrongExtentReuse => {
            ensure!(receipt.rejected_before_mutation, "admission mutated state")
        }
        FailureSite::Forward(_) | FailureSite::Export(_) | FailureSite::FinalDrain => {
            ensure!(
                receipt.target_poisoned,
                "failed target owner was not poisoned"
            );
            let draft_exists = matches!(site, FailureSite::FinalDrain)
                || request.path.fused()
                || request.path.retained();
            ensure!(
                receipt.draft_poisoned == if draft_exists { Some(true) } else { None },
                "failure draft presence/poison mismatch"
            );
        }
    }
    Ok(())
}

pub fn trials(request: &BoundaryCheckRequest, run: &Trial, skip: &Trial) -> Result<()> {
    if let Some(site) = expected_failure(request)? {
        failed_trial(request, run, &site)?;
        return failed_trial(request, skip, &site);
    }
    ensure!(
        run.failure.is_none() && skip.failure.is_none(),
        "unexpected real-loop error"
    );
    validate_boundaries(request, run, ChunkHead::Run)?;
    validate_boundaries(request, skip, ChunkHead::Skip)?;
    for (a, b) in run.boundaries.iter().zip(&skip.boundaries) {
        boundary_equal(a, b)?;
    }
    let a = run
        .continuation
        .as_ref()
        .context("run continuation missing")?;
    let b = skip
        .continuation
        .as_ref()
        .context("skip continuation missing")?;
    complete_state(&a.target, true, request)?;
    complete_state(&b.target, true, request)?;
    complete_state(&a.draft, false, request)?;
    complete_state(&b.draft, false, request)?;
    ensure!(
        !a.speculative_ids.is_empty(),
        "continuation produced no output"
    );
    let final_past = request.tokens.len() + a.speculative_ids.len() - 1 + a.discarded_after_stop;
    ensure!(
        a.target.past == final_past && b.target.past == final_past,
        "continuation target frontier mismatch"
    );
    ensure!(
        !a.ordinary_ids.is_empty()
            && a.ordinary_ids.len() <= request.output_tokens
            && a.ordinary_ids == a.speculative_ids
            && a.speculative_ids == b.speculative_ids
            && b.ordinary_ids == b.speculative_ids,
        "ordinary/speculative continuation mismatch"
    );
    ensure!(
        a.stopped == b.stopped
            && a.discarded_after_stop == b.discarded_after_stop
            && a.accepted == b.accepted
            && a.accepted.iter().all(|&n| n <= request.depth)
            && a.rounds == b.rounds,
        "acceptance/cursor trace mismatch"
    );
    validate_rounds(request, a)?;
    validate_rounds(request, b)?;
    states("final target", &a.target, &b.target)?;
    states("final draft", &a.draft, &b.draft)
}

pub(super) fn validate_rounds(
    request: &BoundaryCheckRequest,
    continuation: &super::Continuation,
) -> Result<()> {
    use super::{CursorObservation, CursorPhase};
    ensure!(
        continuation.rounds.len() == continuation.accepted.len(),
        "round count mismatch"
    );
    let mut base = request.tokens.len();
    let mut remaining = request.output_tokens - 1;
    let mut draft_end = base;
    for (index, round) in continuation.rounds.iter().enumerate() {
        ensure!(remaining > 0, "extra round");
        let proposals = request.depth.min(remaining - 1);
        ensure!(
            round.base == base
                && round.proposals == proposals
                && round.accepted == continuation.accepted[index]
                && round.accepted <= proposals,
            "round identity/acceptance mismatch"
        );
        let kept = round.accepted + 1;
        let end = base.checked_add(kept).context("round cursor overflow")?;
        // Expected arithmetic is separate from supplied observations.
        let mut expected = vec![CursorObservation {
            round: index,
            phase: CursorPhase::Verify,
            target: base + proposals + 1,
            draft: base,
        }];
        if proposals > 0 {
            expected.push(CursorObservation {
                round: index,
                phase: CursorPhase::Fold,
                target: end,
                draft: base,
            });
            expected.push(CursorObservation {
                round: index,
                phase: CursorPhase::Teacher,
                target: end,
                draft: end,
            });
            draft_end = end;
        }
        ensure!(
            round.observed == expected,
            "round {index}: observed cursor phase/count/order/value mismatch; expected {expected:?}, observed {:?}",
            round.observed
        );
        remaining -= kept;
        base = end;
    }
    ensure!(
        (remaining == 0 || continuation.stopped)
            && continuation.target.past == base
            && continuation.draft.past == draft_end,
        "round coverage/final cursor mismatch"
    );
    let stop_at = continuation
        .speculative_ids
        .iter()
        .position(|id| request.stop_tokens.contains(id));
    ensure!(
        continuation.stopped == stop_at.is_some(),
        "stop result lacks actual stop token"
    );
    ensure!(
        stop_at.is_none_or(|at| at + 1 == continuation.speculative_ids.len()),
        "output continued after stop token"
    );
    ensure!(
        continuation.stopped || continuation.speculative_ids.len() == request.output_tokens,
        "short output without stop"
    );
    ensure!(
        request.output_tokens - remaining
            == continuation.speculative_ids.len() + continuation.discarded_after_stop,
        "stop retained/discarded count mismatch"
    );
    Ok(())
}
