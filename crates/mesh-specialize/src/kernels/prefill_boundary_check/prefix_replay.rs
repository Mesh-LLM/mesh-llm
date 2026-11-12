//! Offline prefix sidecar comparison and receipt consistency, not native re-execution.
use super::{BoundaryCheckRequest, Graph, Kv, compare, replay};
use crate::{kernels::kv_dtype::KvDtype, packages::qwen3_8_27b::schedule::Schedule};
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

type Extent = (u64, usize);
const VOCABULARY: usize = 248_320;
const HIDDEN_BYTES: usize = 3 * 5120 * 2;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prefix {
    all_passed: bool,
    mode: String,
    request_tokens: Vec<u32>,
    partition: [usize; 2],
    selected_id: u32,
    cold_control_id: u32,
    ids_exact: bool,
    logits_exact: bool,
    logits: Vec<u16>,
    cold_control_logits: Vec<u16>,
    copies: Copies,
    extents: Extents,
    observed: Observed,
    rc_before_payload_drop: usize,
    states: States,
    hidden: Hidden,
    scope: String,
    packed_owner_destroyed_after_retirement: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Copies {
    capture: Capture,
    restore: Restore,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    state_bytes: usize,
    ranges: usize,
    hidden_bytes: usize,
    status_read_bytes: usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Restore {
    state_bytes: usize,
    ranges: usize,
    hidden_bytes: usize,
    hidden_copies: usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Extents {
    packed: Extent,
    restored_state: Extent,
    restored_hidden: Extent,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct States {
    prefix_source: compare::State,
    prefix_restored: compare::State,
    cold_suffix: compare::State,
    pending_suffix: compare::State,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hidden {
    prefix_source: compare::Blob,
    retained_restored: compare::Blob,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    pending: Pending,
    retired_seconds: f64,
    watchdogs: Vec<Watchdog>,
    stale_ticket_rejected: bool,
    closed: bool,
    empty: bool,
    committed_extent: Extent,
    committed_past: usize,
    cache_counters: Counters,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pending {
    before_clear: bool,
    after_clear: bool,
    busy_before_clear: bool,
    busy_after_clear: bool,
    work_retained: bool,
    cache_miss_after_clear: bool,
    clear_started_seconds: f64,
    clear_returned_seconds: f64,
    second_query_seconds: f64,
    eviction: Eviction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Eviction {
    cache_entries_before: usize,
    cache_bytes_before: usize,
    rc_before: usize,
    cache_entries_after: usize,
    cache_bytes_after: usize,
    rc_after: usize,
    retained_packed_bytes: usize,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Counters {
    hits: u64,
    misses: u64,
    evictions: u64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Watchdog {
    armed: bool,
    retired: bool,
    joined: bool,
    release_cause: String,
    failure: serde_json::Value,
}

/// Saved-byte evidence only; reported Pending/watchdog facts are not independently executed.
#[derive(Debug, Serialize)]
pub struct Verdict {
    pub schema: &'static str,
    pub input_report_sha256: String,
    pub all_passed: bool,
    pub error: Option<String>,
    pub claim: &'static str,
    pub comparator: &'static str,
}

pub fn revalidate(input: &[u8]) -> Verdict {
    let result = validate(input);
    Verdict {
        schema: "prefill-prefix-replay-v1",
        input_report_sha256: hex::encode(Sha256::digest(input)),
        all_passed: result.is_ok(),
        error: result
            .err()
            .map(|e| format!("{e:#}").chars().take(4096).collect()),
        claim: "diagnostic-only-saved-prefix-bytes-and-receipt-consistency-not-native-retirement-proof",
        comparator: "mesh_specialize::kernels::prefill_boundary_check::prefix_replay;compare::states;compare::Blob::compare",
    }
}

fn validate(input: &[u8]) -> Result<()> {
    ensure!(
        input.len() <= replay::MAX_REPORT_BYTES,
        "prefix report exceeds replay size limit"
    );
    let baseline = replay::revalidate(input);
    ensure!(
        baseline.all_passed,
        "base replay failed: {}",
        baseline.error.unwrap_or_default()
    );
    let value: serde_json::Value = serde_json::from_slice(input)?;
    let request: BoundaryCheckRequest = serde_json::from_value(value["request"].clone())?;
    request.validate()?;
    let prefix = parse_prefix(value["prefix"].clone())?;
    validate_prefix(&request, &prefix)
}

fn object_fields(value: &serde_json::Value, fields: &[&str]) -> Result<()> {
    let object = value
        .as_object()
        .context("expected prefix evidence object")?;
    ensure!(
        object.len() == fields.len() && fields.iter().all(|field| object.contains_key(*field)),
        "missing/extra prefix sidecar fields"
    );
    Ok(())
}

fn blob_shape(value: &serde_json::Value) -> Result<()> {
    object_fields(value, &["path", "bytes", "sha256"])
}

fn parse_prefix(value: serde_json::Value) -> Result<Prefix> {
    for name in [
        "prefix_source",
        "prefix_restored",
        "cold_suffix",
        "pending_suffix",
    ] {
        let state = &value["states"][name];
        object_fields(state, &["past", "capacity", "poisoned", "regions"])?;
        for region in state["regions"]
            .as_array()
            .context("expected state regions")?
        {
            object_fields(region, &["range", "data"])?;
            object_fields(&region["range"], &["name", "offset", "bytes"])?;
            blob_shape(&region["data"])?;
        }
    }
    for name in ["prefix_source", "retained_restored"] {
        blob_shape(&value["hidden"][name])?;
    }
    Ok(serde_json::from_value(value)?)
}

fn validate_prefix(request: &BoundaryCheckRequest, prefix: &Prefix) -> Result<()> {
    ensure!(
        request.graph == Graph::Off && request.capacity >= 4 && request.tokens.len() >= 4,
        "prefix request requires eager four-token capacity"
    );
    ensure!(
        prefix.all_passed && prefix.mode == "eager-pending-eviction" && !prefix.scope.is_empty(),
        "wrong/failed prefix diagnostic"
    );
    ensure!(
        prefix.partition == [3, 1]
            && prefix.request_tokens == request.tokens[..4]
            && prefix
                .request_tokens
                .iter()
                .all(|&id| (id as usize) < VOCABULARY),
        "prefix input mismatch"
    );
    ensure!(
        (prefix.selected_id as usize) < VOCABULARY
            && prefix.selected_id == prefix.cold_control_id
            && prefix.ids_exact,
        "prefix ID mismatch"
    );
    ensure!(
        prefix.logits.len() == VOCABULARY
            && prefix.cold_control_logits.len() == VOCABULARY
            && prefix.logits == prefix.cold_control_logits
            && prefix.logits_exact,
        "prefix logits mismatch"
    );
    let layout = Schedule::with_kv_dtype(
        request.capacity,
        match request.kv {
            Kv::Bf16 => KvDtype::Bf16,
            Kv::Fp8 => KvDtype::Fp8,
        },
    )?
    .states;
    for (state, past) in [
        (&prefix.states.prefix_source, 3),
        (&prefix.states.prefix_restored, 3),
        (&prefix.states.cold_suffix, 4),
        (&prefix.states.pending_suffix, 4),
    ] {
        complete_state(request, &layout, state, past)?;
    }
    compare::states(
        "prefix source/restored",
        &prefix.states.prefix_source,
        &prefix.states.prefix_restored,
    )?;
    compare::states(
        "prefix cold/pending",
        &prefix.states.cold_suffix,
        &prefix.states.pending_suffix,
    )?;
    ensure!(
        prefix.hidden.prefix_source.len() == HIDDEN_BYTES
            && prefix.hidden.retained_restored.len() == HIDDEN_BYTES,
        "prefix hidden extent mismatch"
    );
    prefix
        .hidden
        .prefix_source
        .compare("prefix hidden", &prefix.hidden.retained_restored)?;
    validate_copies(prefix)?;
    ensure!(
        prefix.extents.restored_state.1 == usize::try_from(layout.bytes)?
            && prefix.extents.restored_hidden.1 == HIDDEN_BYTES,
        "restored allocation extent mismatch"
    );
    disjoint(prefix.extents.packed, prefix.extents.restored_state)?;
    disjoint(prefix.extents.packed, prefix.extents.restored_hidden)?;
    disjoint(
        prefix.extents.restored_state,
        prefix.extents.restored_hidden,
    )?;
    validate_observed(prefix)
}

fn complete_state(
    request: &BoundaryCheckRequest,
    layout: &crate::engine::layout::Layout,
    state: &compare::State,
    past: usize,
) -> Result<()> {
    ensure!(
        state.past == past && state.capacity == request.capacity && !state.poisoned,
        "prefix state frontier/capacity/health mismatch"
    );
    let expected = compare::defined_ranges(layout, past, request.capacity, request.kv)?;
    ensure!(
        state.regions.len() == expected.len(),
        "missing/extra prefix state regions"
    );
    for (region, range) in state.regions.iter().zip(expected) {
        ensure!(
            region.range == range && region.data.len() == range.bytes,
            "noncanonical prefix state range"
        );
        if range.name.ends_with("_status") {
            ensure!(region.data.all_zero()?, "prefix FP8 status failure");
        }
    }
    Ok(())
}

fn validate_copies(prefix: &Prefix) -> Result<()> {
    let regions = &prefix.states.prefix_source.regions;
    let bytes = regions
        .iter()
        .try_fold(0_usize, |total, r| total.checked_add(r.range.bytes))
        .context("prefix state size overflow")?;
    let status = regions
        .iter()
        .filter(|r| r.range.name.ends_with("_status"))
        .map(|r| r.range.bytes)
        .sum::<usize>();
    let capture = &prefix.copies.capture;
    let restore = &prefix.copies.restore;
    ensure!(
        capture.state_bytes == bytes
            && restore.state_bytes == bytes
            && capture.ranges == regions.len()
            && restore.ranges == regions.len()
            && capture.hidden_bytes == HIDDEN_BYTES
            && restore.hidden_bytes == HIDDEN_BYTES
            && capture.status_read_bytes == status
            && restore.hidden_copies == 1,
        "prefix copy statistics mismatch"
    );
    ensure!(
        prefix.extents.packed.1
            == bytes
                .checked_add(HIDDEN_BYTES)
                .context("packed size overflow")?,
        "prefix packed extent mismatch"
    );
    Ok(())
}

fn disjoint(a: Extent, b: Extent) -> Result<()> {
    ensure!(
        a.0 != 0 && b.0 != 0 && a.1 != 0 && b.1 != 0,
        "empty prefix extent"
    );
    let end_a =
        a.0.checked_add(u64::try_from(a.1)?)
            .context("prefix address overflow")?;
    let end_b =
        b.0.checked_add(u64::try_from(b.1)?)
            .context("prefix address overflow")?;
    ensure!(end_a <= b.0 || end_b <= a.0, "overlapping prefix intervals");
    Ok(())
}

fn validate_observed(prefix: &Prefix) -> Result<()> {
    let observed = &prefix.observed;
    let pending = &observed.pending;
    let eviction = &pending.eviction;
    ensure!(
        pending.before_clear
            && pending.after_clear
            && pending.busy_before_clear
            && pending.busy_after_clear
            && pending.work_retained
            && pending.cache_miss_after_clear,
        "failed recorded pending/clear observation"
    );
    ensure!(
        eviction.cache_entries_before == 1
            && eviction.cache_bytes_before == prefix.extents.packed.1
            && eviction.rc_before == 2
            && eviction.cache_entries_after == 0
            && eviction.cache_bytes_after == 0
            && eviction.rc_after == 1
            && eviction.retained_packed_bytes == prefix.extents.packed.1,
        "recorded eviction ownership mismatch"
    );
    ensure!(
        observed.committed_extent == prefix.extents.restored_state
            && observed.committed_past == 4
            && observed.stale_ticket_rejected
            && observed.closed
            && observed.empty
            && prefix.rc_before_payload_drop == 1
            && prefix.packed_owner_destroyed_after_retirement,
        "recorded retirement mismatch"
    );
    let times = [
        pending.clear_started_seconds,
        pending.clear_returned_seconds,
        pending.second_query_seconds,
        observed.retired_seconds,
    ];
    ensure!(
        times.iter().all(|t| t.is_finite() && *t >= 0.0) && times.windows(2).all(|t| t[0] <= t[1]),
        "recorded host timing order mismatch"
    );
    let counters = &observed.cache_counters;
    ensure!(
        counters.hits == 1 && counters.misses == 1 && counters.evictions == 0,
        "recorded cache counters mismatch"
    );
    ensure!(
        observed.watchdogs.len() == 1,
        "recorded watchdog count mismatch"
    );
    let watchdog = &observed.watchdogs[0];
    ensure!(
        watchdog.armed
            && watchdog.retired
            && watchdog.joined
            && watchdog.failure.is_null()
            && watchdog.release_cause == "controller",
        "recorded watchdog failure"
    );
    Ok(())
}

#[cfg(test)]
#[path = "prefix_replay_tests.rs"]
mod tests;
