use super::*;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::PathBuf};

struct Fixture {
    _directory: tempfile::TempDir,
    calibration: Value,
    confirmation: Value,
}

fn state(directory: &std::path::Path, schedule: &Schedule, binding: &Binding) -> compare::State {
    let mut blobs = BTreeMap::<usize, compare::Blob>::new();
    let regions = compare::defined_ranges(
        &schedule.states,
        binding.tokens.len(),
        binding.capacity,
        binding.kv,
    )
    .unwrap()
    .into_iter()
    .map(|range| {
        let data = blobs
            .entry(range.bytes)
            .or_insert_with(|| {
                compare::Blob::capture(directory, range.bytes, |_, bytes| {
                    bytes.fill(0);
                    Ok(())
                })
                .unwrap()
            })
            .clone();
        compare::Region { range, data }
    })
    .collect();
    compare::State {
        past: binding.tokens.len(),
        capacity: binding.capacity,
        poisoned: false,
        regions,
    }
}

fn fixture(kv: Kv) -> Fixture {
    let directory = tempfile::tempdir().unwrap();
    let identity = ModelIdentity {
        model_id: "qwen3.8-27b:text:ninfer-v3-control-v1".into(),
        weights_id: format!("sha256:{MODEL}"),
    };
    let tokens = vec![7; 2047];
    let schedule = Schedule::with_kv_dtype(40_960, dtype(kv)).unwrap();
    let request = BoundaryCheckRequest {
        tokens: tokens.clone(),
        chunk_rows: 2048,
        capacity: 40_960,
        output_tokens: 16,
        path: Path::Fresh,
        depth: 4,
        graph: Graph::Off,
        kv,
        stop_tokens: vec![],
        failure: Failure::None,
    };
    let binding = Binding {
        artifact_sha256: digest(serde_json::to_vec(&identity).unwrap()),
        ptx_sha256: PTX.into(),
        execution_sha256: "a".repeat(64),
        case_sha256: digest(serde_json::to_vec(&request).unwrap()),
        layout_sha256: digest(serde_json::to_vec(&schedule.states).unwrap()),
        capacity: 40_960,
        kv,
        max_rows: 2047,
        tokens,
    };
    let saved = state(directory.path(), &schedule, &binding);
    let arm = json!({
        "id":7,
        "logits":vec![0_u16; VOCABULARY],
        "state":saved,
    });
    let geometry = Geometry {
        residual: 0,
        initial: 8,
        mapped: 16,
        granularity: 8,
    };
    let calibration = json!({
        "schema":"target-vmm-budget-probe-v1",
        "phase":"budget-calibrate",
        "process_id":1,
        "all_passed":true,
        "binding":binding,
        "geometry":geometry,
        "observed_limit":64,
        "probe_setup_peak":16,
        "confirmation_cap":24,
        "cold":arm,
        "claim":CALIBRATION_CLAIM,
        "identity":identity,
        "model_source":{"source_sha256":MODEL,"source_dirty":false},
    });
    let mut b = arm.clone();
    b["extent"] = json!([4096, schedule.states.bytes]);
    let confirmation = json!({
        "schema":"target-vmm-budget-probe-v1",
        "phase":"budget",
        "process_id":2,
        "calibration_process_id":1,
        "calibration_sha256":digest(serde_json::to_vec(&calibration).unwrap()),
        "all_passed":true,
        "binding":binding,
        "geometry":geometry,
        "cold":arm,
        "a":arm,
        "b":b,
        "pending":{},
        "setup_used":16,
        "after_a_drop":[24,8],
        "after_b_growth":[24,16],
        "final_usage":[24,0],
        "claim":CONFIRMATION_CLAIM,
        "identity":identity,
        "model_source":{"source_sha256":MODEL,"source_dirty":false},
    });
    Fixture {
        _directory: directory,
        calibration,
        confirmation,
    }
}

impl Fixture {
    fn replay(&self) -> Verdict {
        revalidate(
            &serde_json::to_vec(&self.calibration).unwrap(),
            &serde_json::to_vec(&self.confirmation).unwrap(),
        )
    }

    fn rebind_calibration(&mut self) {
        self.confirmation["calibration_sha256"] =
            json!(digest(serde_json::to_vec(&self.calibration).unwrap()));
    }

    fn first_chunk(&self) -> PathBuf {
        let manifest = PathBuf::from(
            self.calibration["cold"]["state"]["regions"][0]["data"]["path"]
                .as_str()
                .unwrap(),
        );
        let chunks: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
        manifest
            .parent()
            .unwrap()
            .join(format!("{}-chunk", chunks[0]["sha256"].as_str().unwrap()))
    }
}

#[test]
fn canonical_readonly_states_replay_for_both_kv_formats() {
    for kv in [Kv::Bf16, Kv::Fp8] {
        let fixture = fixture(kv);
        let calibration = serde_json::to_vec(&fixture.calibration).unwrap();
        let confirmation = serde_json::to_vec(&fixture.confirmation).unwrap();
        let verdict = revalidate(&calibration, &confirmation);
        assert!(verdict.all_passed, "{:?}", verdict.error);
        assert_eq!(verdict.canonical_states, 4);
        assert_eq!(verdict.comparisons_count, 4);
        assert_eq!(verdict.calibration_sha256, digest(calibration));
        assert_eq!(verdict.confirmation_sha256, digest(confirmation));
        assert!(verdict.saved_bytes_only && verdict.diagnostic_only);
        assert!(!verdict.qualified && !verdict.native_failure_repaired);
    }
}

#[test]
fn equally_incomplete_states_cannot_pass_pair_equality() {
    let mut fixture = fixture(Kv::Bf16);
    fixture.calibration["cold"]["state"]["regions"] = json!([]);
    for arm in ["cold", "a", "b"] {
        fixture.confirmation[arm]["state"]["regions"] = json!([]);
    }
    fixture.rebind_calibration();
    let verdict = fixture.replay();
    assert!(!verdict.all_passed);
    assert_eq!(verdict.comparisons_count, 0);
}

#[test]
fn raw_calibration_hash_and_kv_joins_reject_changes() {
    let mut fixture = fixture(Kv::Bf16);
    fixture.confirmation["calibration_sha256"] = json!("0".repeat(64));
    assert!(!fixture.replay().all_passed);
    fixture.rebind_calibration();
    fixture.confirmation["binding"]["kv"] = json!("fp8");
    assert!(!fixture.replay().all_passed);
}

#[test]
fn original_failure_and_same_process_are_not_admitted() {
    let mut fixture = fixture(Kv::Bf16);
    fixture.confirmation["all_passed"] = json!(false);
    assert!(!fixture.replay().all_passed);
    fixture.confirmation["all_passed"] = json!(true);
    fixture.confirmation["process_id"] = json!(1);
    assert!(!fixture.replay().all_passed);
}

#[test]
fn wrong_model_and_layout_binding_are_rejected() {
    let mut fixture = fixture(Kv::Bf16);
    fixture.confirmation["model_source"]["source_sha256"] = json!("0".repeat(64));
    assert!(!fixture.replay().all_passed);
    fixture.confirmation["model_source"]["source_sha256"] = json!(MODEL);
    fixture.calibration["binding"]["layout_sha256"] = json!("0".repeat(64));
    fixture.confirmation["binding"]["layout_sha256"] = json!("0".repeat(64));
    fixture.rebind_calibration();
    assert!(!fixture.replay().all_passed);
}

#[test]
fn full_vocabulary_logits_are_checked_not_only_selected_id() {
    let mut fixture = fixture(Kv::Bf16);
    fixture.confirmation["a"]["logits"][VOCABULARY - 1] = json!(1);
    let verdict = fixture.replay();
    assert!(!verdict.all_passed);
    assert_eq!(verdict.comparisons_count, 0);
}

#[test]
fn missing_chunk_is_rejected_by_production_blob_reader() {
    let fixture = fixture(Kv::Bf16);
    fs::remove_file(fixture.first_chunk()).unwrap();
    let verdict = fixture.replay();
    assert!(!verdict.all_passed);
    assert_eq!(verdict.canonical_states, 4);
    assert_eq!(verdict.comparisons_count, 0);
}

#[test]
fn changed_readonly_chunk_is_rejected_by_its_actual_bytes() {
    let fixture = fixture(Kv::Bf16);
    let path = fixture.first_chunk();
    let mut bytes = fs::read(&path).unwrap();
    bytes[0] ^= 1;
    fs::remove_file(&path).unwrap();
    fs::write(&path, bytes).unwrap();
    let mut permissions = fs::metadata(&path).unwrap().permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&path, permissions).unwrap();
    assert!(!fixture.replay().all_passed);
}

#[test]
fn changed_state_with_valid_rehashed_blob_still_fails_cross_arm_comparison() {
    let mut fixture = fixture(Kv::Bf16);
    let bytes = fixture.confirmation["a"]["state"]["regions"][0]["range"]["bytes"]
        .as_u64()
        .unwrap() as usize;
    let changed = compare::Blob::capture(fixture._directory.path(), bytes, |_, data| {
        data.fill(1);
        Ok(())
    })
    .unwrap();
    fixture.confirmation["a"]["state"]["regions"][0]["data"] =
        serde_json::to_value(changed).unwrap();
    let verdict = fixture.replay();
    assert!(!verdict.all_passed);
    assert_eq!(verdict.canonical_states, 4);
    assert_eq!(verdict.comparisons_count, 2);
}

#[test]
fn fp8_status_planes_are_validated_before_pair_comparison() {
    let mut fixture = fixture(Kv::Fp8);
    let regions = fixture.confirmation["a"]["state"]["regions"]
        .as_array_mut()
        .unwrap();
    let region = regions
        .iter_mut()
        .find(|r| r["range"]["name"].as_str().unwrap().ends_with("_status"))
        .unwrap();
    let bytes = region["range"]["bytes"].as_u64().unwrap() as usize;
    let changed = compare::Blob::capture(fixture._directory.path(), bytes, |_, data| {
        data.fill(1);
        Ok(())
    })
    .unwrap();
    region["data"] = serde_json::to_value(changed).unwrap();
    let verdict = fixture.replay();
    assert!(!verdict.all_passed);
    assert_eq!(verdict.comparisons_count, 0);
}

#[test]
fn reports_are_bounded_and_failed_verdicts_keep_original_byte_hashes() {
    let calibration = vec![b' '; MAX_REPORT_BYTES + 1];
    let confirmation = b"{}";
    let verdict = revalidate(&calibration, confirmation);
    assert!(!verdict.all_passed);
    assert_eq!(verdict.calibration_sha256, digest(calibration));
    assert_eq!(verdict.confirmation_sha256, digest(confirmation));
    assert_eq!(verdict.canonical_states, 0);
    assert_eq!(verdict.comparisons_count, 0);
}
