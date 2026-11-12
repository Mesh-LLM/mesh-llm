//! Offline quota state-byte replay, not native quota or retirement re-execution.
use super::{BoundaryCheckRequest, Failure, Graph, Kv, Path, compare};
use crate::{kernels::kv_dtype::KvDtype, packages::qwen3_8_27b::schedule::Schedule};
use anyhow::{Context as _, Result, ensure};
use mesh_llm_native_runtime::model_identity::ModelIdentity;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MAX_REPORT_BYTES: usize = 16 * 1024 * 1024;
const VOCABULARY: usize = 248_320;
const MODEL: &str = "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";
const PTX: &str = "11ec23f17c0ba71b1aa34a0f3e9894d02cbddec639d29bf662f18afa5d0f0d8a";
const CALIBRATION_CLAIM: &str =
    "diagnostic-calibration-only-not-baseline-qualification-or-native-quota-denial";
const CONFIRMATION_CLAIM: &str = "diagnostic-only-frontier-quota-denial-retirement-and-progress; no baseline qualification, driver-call counter, whole-GPU capacity, fork/restore atomicity, physical reclaim measurement, performance or C3 proof";

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Binding {
    artifact_sha256: String,
    ptx_sha256: String,
    execution_sha256: String,
    case_sha256: String,
    layout_sha256: String,
    capacity: usize,
    kv: Kv,
    max_rows: usize,
    tokens: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Geometry {
    residual: usize,
    initial: usize,
    mapped: usize,
    granularity: usize,
}

impl Geometry {
    fn cap(self) -> Result<usize> {
        ensure!(
            self.initial > 0 && self.mapped > self.initial && self.granularity.is_power_of_two(),
            "invalid page growth geometry"
        );
        ensure!(
            [self.residual, self.initial, self.mapped]
                .into_iter()
                .all(|n| n.is_multiple_of(self.granularity)),
            "unaligned page geometry"
        );
        self.residual
            .checked_add(self.initial)
            .and_then(|n| n.checked_add(self.mapped))
            .context("confirmation cap overflow")
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Arm {
    id: u32,
    logits: Vec<u16>,
    state: compare::State,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BArm {
    id: u32,
    logits: Vec<u16>,
    state: compare::State,
    extent: (u64, usize),
}

// Other model-source metadata is producer attribution, not state replay evidence.
#[derive(Deserialize, Serialize)]
struct ModelSource {
    source_sha256: String,
    source_dirty: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    schema: String,
    phase: String,
    process_id: u32,
    all_passed: bool,
    binding: Binding,
    geometry: Geometry,
    observed_limit: usize,
    probe_setup_peak: usize,
    confirmation_cap: usize,
    cold: Arm,
    claim: String,
    identity: ModelIdentity,
    model_source: ModelSource,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Confirmation {
    schema: String,
    phase: String,
    process_id: u32,
    calibration_process_id: u32,
    calibration_sha256: String,
    all_passed: bool,
    binding: Binding,
    geometry: Geometry,
    cold: Arm,
    a: Arm,
    b: BArm,
    pending: serde_json::Value,
    setup_used: usize,
    after_a_drop: (usize, usize),
    after_b_growth: (usize, usize),
    final_usage: (usize, usize),
    claim: String,
    identity: ModelIdentity,
    model_source: ModelSource,
}

/// Counts only completed canonical admissions and streamed state comparisons.
#[derive(Debug, Serialize)]
pub struct Verdict {
    pub schema: &'static str,
    pub calibration_sha256: String,
    pub confirmation_sha256: String,
    pub all_passed: bool,
    pub canonical_states: usize,
    pub comparisons_count: usize,
    pub saved_bytes_only: bool,
    pub diagnostic_only: bool,
    pub qualified: bool,
    pub native_failure_repaired: bool,
    pub comparator: &'static str,
    pub error: Option<String>,
    pub error_truncated: bool,
}

fn digest(bytes: impl AsRef<[u8]>) -> String {
    hex::encode(Sha256::digest(bytes.as_ref()))
}

pub fn revalidate(calibration: &[u8], confirmation: &[u8]) -> Verdict {
    let mut verdict = Verdict {
        schema: "quota-state-replay-v1",
        calibration_sha256: digest(calibration),
        confirmation_sha256: digest(confirmation),
        all_passed: false,
        canonical_states: 0,
        comparisons_count: 0,
        saved_bytes_only: true,
        diagnostic_only: true,
        qualified: false,
        native_failure_repaired: false,
        comparator: "mesh_specialize::kernels::prefill_boundary_check::compare::states",
        error: None,
        error_truncated: false,
    };
    match validate(calibration, confirmation, &mut verdict) {
        Ok(()) => verdict.all_passed = true,
        Err(error) => {
            let detail = format!("{error:#}");
            verdict.error_truncated = detail.chars().count() > 4096;
            verdict.error = Some(detail.chars().take(4096).collect());
        }
    }
    verdict
}

fn hash_field(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn dtype(kv: Kv) -> KvDtype {
    match kv {
        Kv::Bf16 => KvDtype::Bf16,
        Kv::Fp8 => KvDtype::Fp8,
    }
}

fn validate_binding(binding: &Binding, identity: &ModelIdentity) -> Result<Schedule> {
    ensure!(
        binding.capacity == 40_960
            && binding.max_rows == 2047
            && binding.tokens.len() == 2047
            && binding.tokens.iter().all(|&id| (id as usize) < VOCABULARY)
            && binding.ptx_sha256 == PTX,
        "quota replay input dimensions or PTX differ"
    );
    ensure!(
        [
            &binding.artifact_sha256,
            &binding.execution_sha256,
            &binding.case_sha256,
            &binding.layout_sha256,
        ]
        .into_iter()
        .all(|h| hash_field(h)),
        "invalid input binding hash"
    );
    ensure!(
        identity.model_id == "qwen3.8-27b:text:ninfer-v3-control-v1"
            && identity.weights_id == format!("sha256:{MODEL}")
            && binding.artifact_sha256 == digest(serde_json::to_vec(identity)?),
        "model identity binding differs"
    );
    let schedule = Schedule::with_kv_dtype(binding.capacity, dtype(binding.kv))?;
    ensure!(
        binding.layout_sha256 == digest(serde_json::to_vec(&schedule.states)?),
        "canonical layout binding differs"
    );
    let request = BoundaryCheckRequest {
        tokens: binding.tokens.clone(),
        chunk_rows: 2048,
        capacity: binding.capacity,
        output_tokens: 16,
        path: Path::Fresh,
        depth: 4,
        graph: Graph::Off,
        kv: binding.kv,
        stop_tokens: vec![],
        failure: Failure::None,
    };
    request.validate()?;
    ensure!(
        binding.case_sha256 == digest(serde_json::to_vec(&request)?),
        "frozen quota case binding differs"
    );
    Ok(schedule)
}

fn validate_reports(
    calibration: &Calibration,
    confirmation: &Confirmation,
    calibration_bytes: &[u8],
) -> Result<Schedule> {
    ensure!(
        calibration.schema == "target-vmm-budget-probe-v1"
            && confirmation.schema == calibration.schema
            && calibration.phase == "budget-calibrate"
            && confirmation.phase == "budget"
            && calibration.claim == CALIBRATION_CLAIM
            && confirmation.claim == CONFIRMATION_CLAIM
            && calibration.all_passed
            && confirmation.all_passed,
        "wrong or failed original quota reports"
    );
    ensure!(
        calibration.process_id > 0
            && confirmation.process_id > 0
            && calibration.process_id != confirmation.process_id
            && confirmation.calibration_process_id == calibration.process_id
            && confirmation.calibration_sha256 == digest(calibration_bytes),
        "calibration process or raw-byte hash join differs"
    );
    ensure!(
        calibration.binding == confirmation.binding
            && calibration.geometry == confirmation.geometry
            && calibration.identity == confirmation.identity,
        "calibration/confirmation input identity differs"
    );
    for source in [&calibration.model_source, &confirmation.model_source] {
        ensure!(
            source.source_sha256 == MODEL && !source.source_dirty,
            "wrong or dirty model source"
        );
    }
    let cap = calibration.geometry.cap()?;
    let baseline = calibration
        .geometry
        .residual
        .checked_add(calibration.geometry.mapped)
        .context("calibration baseline overflow")?;
    ensure!(
        calibration.confirmation_cap == cap
            && calibration.probe_setup_peak >= baseline
            && calibration.probe_setup_peak <= cap
            && calibration.probe_setup_peak <= calibration.observed_limit,
        "calibration cap or setup peak differs"
    );
    validate_binding(&calibration.binding, &calibration.identity)
}

fn canonical_state(
    state: &compare::State,
    binding: &Binding,
    layout: &crate::engine::layout::Layout,
) -> Result<()> {
    ensure!(
        state.past == binding.tokens.len() && state.capacity == binding.capacity && !state.poisoned,
        "invalid saved state frontier"
    );
    let ranges = compare::defined_ranges(layout, state.past, binding.capacity, binding.kv)?;
    ensure!(
        state.regions.len() == ranges.len(),
        "missing or extra canonical state regions"
    );
    for (region, range) in state.regions.iter().zip(ranges) {
        ensure!(
            region.range == range && region.data.len() == range.bytes,
            "noncanonical saved state range"
        );
        if range.name.ends_with("_status") {
            ensure!(region.data.all_zero()?, "saved FP8 encode status failure");
        }
    }
    Ok(())
}

fn validate_logits(
    selected: u32,
    logits: &[u16],
    expected: u32,
    expected_logits: &[u16],
) -> Result<()> {
    ensure!(
        (selected as usize) < VOCABULARY
            && (expected as usize) < VOCABULARY
            && logits.len() == VOCABULARY
            && expected_logits.len() == VOCABULARY
            && selected == expected
            && logits == expected_logits,
        "selected ID or full-vocabulary logits differ"
    );
    Ok(())
}

fn validate(calibration: &[u8], confirmation: &[u8], verdict: &mut Verdict) -> Result<()> {
    ensure!(
        calibration.len() <= MAX_REPORT_BYTES && confirmation.len() <= MAX_REPORT_BYTES,
        "quota report exceeds replay size limit"
    );
    let cal: Calibration = serde_json::from_slice(calibration)?;
    let confirm: Confirmation = serde_json::from_slice(confirmation)?;
    let schedule = validate_reports(&cal, &confirm, calibration)?;
    for (selected, logits, state) in [
        (cal.cold.id, &cal.cold.logits, &cal.cold.state),
        (confirm.cold.id, &confirm.cold.logits, &confirm.cold.state),
        (confirm.a.id, &confirm.a.logits, &confirm.a.state),
        (confirm.b.id, &confirm.b.logits, &confirm.b.state),
    ] {
        validate_logits(selected, logits, cal.cold.id, &cal.cold.logits)?;
        canonical_state(state, &cal.binding, &schedule.states)?;
        verdict.canonical_states += 1;
    }
    for (label, left, right) in [
        ("calibration integrity", &cal.cold.state, &cal.cold.state),
        (
            "calibration/confirmation cold",
            &cal.cold.state,
            &confirm.cold.state,
        ),
        ("cold/A", &confirm.cold.state, &confirm.a.state),
        ("cold/B", &confirm.cold.state, &confirm.b.state),
    ] {
        compare::states(label, left, right)?;
        verdict.comparisons_count += 1;
    }
    Ok(())
}

#[cfg(test)]
#[path = "quota_replay_tests.rs"]
mod tests;
