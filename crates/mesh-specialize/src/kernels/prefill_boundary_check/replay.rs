//! Offline replay of persisted boundary evidence using the production comparator.

use super::{BoundaryCheckRequest, Trial, compare};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Admission limit for the JSON receipt, not the streamed snapshot sidecars.
pub const MAX_REPORT_BYTES: usize = 64 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    schema: String,
    request: BoundaryCheckRequest,
    run: Trial,
    skip: Trial,
    all_passed: bool,
    error: serde_json::Value,
    claim: String,
    // Optional producer metadata, not evidence of comparator success.
    #[serde(default, rename = "identity")]
    _identity: Option<mesh_llm_native_runtime::model_identity::ModelIdentity>,
    #[serde(default, rename = "model_source")]
    _model_source: Option<serde_json::Value>,
    #[serde(default, rename = "interleaving")]
    _interleaving: Option<serde_json::Value>,
    #[serde(default, rename = "execution")]
    _execution: Option<serde_json::Value>,
    #[serde(default, rename = "executor")]
    _executor: Option<serde_json::Value>,
    #[serde(default, rename = "scheduler")]
    _scheduler: Option<serde_json::Value>,
    #[serde(default, rename = "prefix")]
    _prefix: Option<serde_json::Value>,
    #[serde(default, rename = "stochastic")]
    _stochastic: Option<serde_json::Value>,
    #[serde(default, rename = "context_vmm")]
    _context_vmm: Option<serde_json::Value>,
    #[serde(default, rename = "context_state")]
    _context_state: Option<serde_json::Value>,
    #[serde(default, rename = "chunk_head_equivalence")]
    _chunk_head_equivalence: Option<serde_json::Value>,
}

/// Revalidation of saved evidence, not a new execution or provenance claim.
#[derive(Debug, Serialize)]
pub struct Verdict {
    pub schema: &'static str,
    pub input_report_sha256: String,
    pub all_passed: bool,
    pub error: Option<String>,
    pub claim: &'static str,
    pub comparator: &'static str,
}

/// Reopens the immutable snapshots through the same comparator as `qualify`.
/// Snapshot paths have their original semantics; this does not relocate them.
pub fn revalidate(input: &[u8]) -> Verdict {
    let result = validate(input);
    Verdict {
        schema: "prefill-boundary-replay-v1",
        input_report_sha256: hex::encode(Sha256::digest(input)),
        all_passed: result.is_ok(),
        error: result
            .err()
            .map(|error| format!("{error:#}").chars().take(4096).collect()),
        claim: "phase-b-evidence-only",
        comparator: "mesh_specialize::kernels::prefill_boundary_check::compare::trials",
    }
}

fn validate(input: &[u8]) -> Result<()> {
    ensure!(
        input.len() <= MAX_REPORT_BYTES,
        "boundary report exceeds replay size limit"
    );
    let report: Report = serde_json::from_slice(input)?;
    ensure!(
        report.schema == "prefill-boundary-v2",
        "unsupported boundary report schema"
    );
    ensure!(
        report.claim == "phase-b-evidence-only",
        "unsupported boundary report claim"
    );
    ensure!(
        report.all_passed && report.error.is_null(),
        "recorded boundary qualification failed"
    );
    report.request.validate()?;
    compare::trials(&report.request, &report.run, &report.skip)
}

#[cfg(test)]
mod tests {
    use super::super::{
        Boundary, ChunkHead, Continuation, Dispatch, Failure, Graph, Kv, Path, Phase, qualify,
    };
    use super::*;
    use crate::{
        engine::layout::Layout, kernels::kv_dtype::KvDtype,
        packages::qwen3_8_27b::schedule::Schedule,
    };
    use serde_json::{Value, json};
    use std::fs;

    fn capture(directory: &std::path::Path, length: usize) -> compare::Blob {
        compare::Blob::capture(directory, length, |_, bytes| {
            bytes.fill(0);
            Ok(())
        })
        .unwrap()
    }

    fn state(directory: &std::path::Path, layout: &Layout) -> compare::State {
        compare::read_defined(directory, layout, 1, 4, false, Kv::Bf16, |_, _, bytes| {
            bytes.fill(0);
            Ok(())
        })
        .unwrap()
    }

    // Canonical state ranges and real immutable Blob storage, with synthetic
    // zero payloads. This is comparator coverage, not native execution evidence.
    fn fixture(directory: &std::path::Path) -> Value {
        let request = BoundaryCheckRequest {
            tokens: vec![7],
            chunk_rows: 512,
            capacity: 4,
            output_tokens: 2,
            path: Path::Fresh,
            depth: 1,
            graph: Graph::Off,
            kv: Kv::Bf16,
            stop_tokens: vec![7],
            failure: Failure::None,
        };
        let target_layout = Schedule::with_kv_dtype(4, KvDtype::Bf16).unwrap().states;
        let draft_layout = Layout::new([
            ("mtp.attention.k".into(), 4 * 2048),
            ("mtp.attention.v".into(), 4 * 2048),
        ])
        .unwrap();
        let target = state(directory, &target_layout);
        let draft = state(directory, &draft_layout);
        let terminal = Boundary {
            index: 0,
            first: 0,
            rows: 1,
            phase: Phase::TargetExported,
            target: target.clone(),
            draft: None,
            hidden: capture(directory, 10240),
            terminal_logits: Some(capture(directory, 248320 * 2)),
            terminal_token: Some(7),
            dispatch: Dispatch {
                body_entries: vec!["synthetic-fixture-body".into()],
                head_launches: 1,
                selection_launches: 1,
            },
        };
        let mut initialized = terminal.clone();
        initialized.phase = Phase::DraftInitialized;
        initialized.draft = Some(draft.clone());
        let trial = Trial {
            boundaries: vec![terminal, initialized],
            continuation: Some(Continuation {
                ordinary_ids: vec![7],
                speculative_ids: vec![7],
                accepted: vec![],
                rounds: vec![],
                verify_comparisons: vec![],
                stopped: true,
                discarded_after_stop: 0,
                target,
                draft,
            }),
            failure: None,
            retained_primed: false,
            draft_chunk_rows: 6,
        };
        request.validate().unwrap();
        compare::trials(&request, &trial, &trial).unwrap();
        let mut policies = Vec::new();
        let report = qualify(&request, |policy| {
            policies.push(policy);
            Ok(trial.clone())
        })
        .unwrap();
        assert_eq!(policies, [ChunkHead::Run, ChunkHead::Skip]);
        assert_eq!(report["all_passed"], true);
        report
    }

    fn replay(report: &Value) -> Verdict {
        revalidate(&serde_json::to_vec(report).unwrap())
    }

    fn add_producer_metadata(report: &mut Value) {
        report["identity"] =
            serde_json::to_value(mesh_llm_native_runtime::model_identity::ModelIdentity {
                model_id: "test:qwen-boundary".into(),
                weights_id: "test:synthetic-snapshot-weights".into(),
            })
            .unwrap();
        report["model_source"] = json!({"container": "mspec"});
        report["execution"] = json!({"mode": "stream"});
        for field in [
            "interleaving",
            "executor",
            "scheduler",
            "prefix",
            "stochastic",
            "context_vmm",
            "context_state",
            "chunk_head_equivalence",
        ] {
            report[field] = Value::Null;
        }
    }

    #[test]
    fn complete_snapshot_fixture_replays_with_exact_input_digest() {
        let directory = tempfile::tempdir().unwrap();
        let report = fixture(directory.path());
        let input = serde_json::to_vec(&report).unwrap();
        let verdict = revalidate(&input);
        assert!(verdict.all_passed);
        assert!(verdict.error.is_none());
        assert_eq!(
            verdict.input_report_sha256,
            hex::encode(Sha256::digest(&input))
        );
        let parsed: Report = serde_json::from_slice(&input).unwrap();
        compare::trials(&parsed.request, &parsed.run, &parsed.skip).unwrap();
    }

    #[test]
    fn producer_metadata_is_admitted_without_weakening_evidence_gates() {
        let directory = tempfile::tempdir().unwrap();
        let mut report = fixture(directory.path());
        add_producer_metadata(&mut report);
        let input = serde_json::to_vec(&report).unwrap();
        let verdict = revalidate(&input);
        assert!(verdict.all_passed, "{:?}", verdict.error);
        assert_eq!(
            verdict.input_report_sha256,
            hex::encode(Sha256::digest(&input))
        );
        // Auxiliary results are not replayed and cannot change the comparator verdict.
        let mut auxiliary = report.clone();
        auxiliary["context_state"] = json!({"all_passed": false});
        assert!(replay(&auxiliary).all_passed);
        let mut changed = report.clone();
        changed["unrelated"] = json!(true);
        assert!(!replay(&changed).all_passed);
        changed = report.clone();
        changed["all_passed"] = json!(false);
        assert!(!replay(&changed).all_passed);
        changed = report.clone();
        changed["error"] = json!("recorded failure");
        assert!(!replay(&changed).all_passed);
        changed = report.clone();
        changed["skip"]["boundaries"][0]["terminal_token"] = json!(8);
        assert!(!replay(&changed).all_passed);
        changed = report.clone();
        changed["run"]["boundaries"][0]["target"]["regions"] = json!([]);
        assert!(!replay(&changed).all_passed);
        changed = report;
        changed["run"]["continuation"]["target"]["past"] = json!(999);
        assert!(!replay(&changed).all_passed);
    }

    #[test]
    fn malformed_schema_request_claim_and_recorded_failures_are_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let report = fixture(directory.path());
        assert!(!revalidate(b"{").all_passed);
        for (field, value) in [
            ("schema", json!("prefill-boundary-v1")),
            ("claim", json!("native-qualified")),
            ("all_passed", json!(false)),
            ("error", json!("recorded failure")),
        ] {
            let mut changed = report.clone();
            changed[field] = value;
            assert!(!replay(&changed).all_passed);
        }
        for field in [
            "schema",
            "claim",
            "all_passed",
            "error",
            "request",
            "run",
            "skip",
        ] {
            let mut changed = report.clone();
            changed.as_object_mut().unwrap().remove(field);
            assert!(!replay(&changed).all_passed);
        }
        let mut changed = report.clone();
        changed["request"]["tokens"] = json!([]);
        assert!(!replay(&changed).all_passed);
        changed = report;
        changed["request"]["chunk_rows"] = json!(0);
        assert!(!replay(&changed).all_passed);
    }

    #[test]
    fn mismatched_run_skip_and_missing_state_fail_the_existing_comparator() {
        let directory = tempfile::tempdir().unwrap();
        let report = fixture(directory.path());
        let mut changed = report.clone();
        changed["skip"]["boundaries"][0]["dispatch"]["selection_launches"] = json!(0);
        assert!(!replay(&changed).all_passed);
        changed = report.clone();
        changed["skip"]["boundaries"][0]["terminal_token"] = json!(8);
        assert!(!replay(&changed).all_passed);
        changed = report;
        changed["run"]["boundaries"][0]["target"]["regions"] = json!([]);
        assert!(!replay(&changed).all_passed);
    }

    fn replace(path: &std::path::Path, bytes: &[u8], readonly: bool) {
        fs::remove_file(path).unwrap();
        fs::write(path, bytes).unwrap();
        if readonly {
            let mut permissions = fs::metadata(path).unwrap().permissions();
            permissions.set_readonly(true);
            fs::set_permissions(path, permissions).unwrap();
        }
    }

    #[test]
    fn snapshot_manifests_and_chunks_reject_tampering_missing_and_writable_files() {
        let directory = tempfile::tempdir().unwrap();
        let mut report = fixture(directory.path());
        add_producer_metadata(&mut report);
        let manifest = std::path::PathBuf::from(
            report["run"]["boundaries"][0]["hidden"]["path"]
                .as_str()
                .unwrap(),
        );
        let chunks: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
        let chunk = manifest
            .parent()
            .unwrap()
            .join(format!("{}-chunk", chunks[0]["sha256"].as_str().unwrap()));
        for path in [&manifest, &chunk] {
            let original = fs::read(path).unwrap();
            fs::remove_file(path).unwrap();
            assert!(!replay(&report).all_passed);
            fs::write(path, &original).unwrap();
            assert!(!replay(&report).all_passed);
            let mut damaged = original.clone();
            damaged[0] ^= 1;
            replace(path, &damaged, true);
            assert!(!replay(&report).all_passed);
            replace(path, &original, true);
            assert!(replay(&report).all_passed);
        }
    }
}
