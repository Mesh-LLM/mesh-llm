use super::*;
use crate::{
    engine::layout::Layout,
    kernels::prefill_boundary_check::{
        Boundary, Continuation, Dispatch, Failure, Path as RequestPath, Phase, Trial, qualify,
    },
};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn blob(directory: &Path, bytes: usize) -> compare::Blob {
    compare::Blob::capture(directory, bytes, |_, data| {
        data.fill(0);
        Ok(())
    })
    .unwrap()
}

fn state(directory: &Path, layout: &Layout, past: usize, kv: Kv) -> compare::State {
    compare::read_defined(directory, layout, past, 8, false, kv, |_, _, data| {
        data.fill(0);
        Ok(())
    })
    .unwrap()
}

fn baseline(directory: &Path, request: &BoundaryCheckRequest, suffix: &compare::State) -> Value {
    let draft_layout = Layout::new([
        ("mtp.attention.k".into(), 8 * 2048),
        ("mtp.attention.v".into(), 8 * 2048),
    ])
    .unwrap();
    let draft = state(directory, &draft_layout, 4, Kv::Bf16);
    let boundary = Boundary {
        index: 0,
        first: 0,
        rows: 4,
        phase: Phase::TargetExported,
        target: suffix.clone(),
        draft: None,
        hidden: blob(directory, 4 * 10240),
        terminal_logits: Some(blob(directory, VOCABULARY * 2)),
        terminal_token: Some(7),
        dispatch: Dispatch {
            body_entries: vec!["fixture".into()],
            head_launches: 1,
            selection_launches: 1,
        },
    };
    let mut initialized = boundary.clone();
    initialized.phase = Phase::DraftInitialized;
    initialized.draft = Some(draft.clone());
    let trial = Trial {
        boundaries: vec![boundary, initialized],
        continuation: Some(Continuation {
            ordinary_ids: vec![7],
            speculative_ids: vec![7],
            accepted: vec![],
            rounds: vec![],
            verify_comparisons: vec![],
            stopped: true,
            discarded_after_stop: 0,
            target: suffix.clone(),
            draft,
        }),
        failure: None,
        retained_primed: false,
        draft_chunk_rows: 6,
    };
    qualify(request, |_| Ok(trial.clone())).unwrap()
}

// Canonical synthetic zero sidecars exercise the real storage/comparators, not CUDA.
fn fixture(directory: &Path, kv: Kv) -> Value {
    let request = BoundaryCheckRequest {
        tokens: vec![7, 8, 9, 10],
        chunk_rows: 512,
        capacity: 8,
        output_tokens: 2,
        path: RequestPath::Fresh,
        depth: 1,
        graph: Graph::Off,
        kv,
        stop_tokens: vec![7],
        failure: Failure::None,
    };
    let layout = Schedule::with_kv_dtype(
        8,
        match kv {
            Kv::Bf16 => KvDtype::Bf16,
            Kv::Fp8 => KvDtype::Fp8,
        },
    )
    .unwrap()
    .states;
    let prefix = state(directory, &layout, 3, kv);
    let suffix = state(directory, &layout, 4, kv);
    let mut report = baseline(directory, &request, &suffix);
    let bytes = prefix.regions.iter().map(|r| r.range.bytes).sum::<usize>();
    let status = prefix
        .regions
        .iter()
        .filter(|r| r.range.name.ends_with("_status"))
        .map(|r| r.range.bytes)
        .sum::<usize>();
    let packed = (1024_u64, bytes + HIDDEN_BYTES);
    let restored = (1_u64 << 32, layout.bytes as usize);
    let hidden_extent = (2_u64 << 32, HIDDEN_BYTES);
    let hidden = blob(directory, HIDDEN_BYTES);
    report["prefix"] = json!({"all_passed":true,"mode":"eager-pending-eviction",
        "request_tokens":request.tokens,"partition":[3,1],"selected_id":7,"cold_control_id":7,
        "ids_exact":true,"logits_exact":true,"logits":vec![0_u16;VOCABULARY],
        "cold_control_logits":vec![0_u16;VOCABULARY],
        "copies":{"capture":{"state_bytes":bytes,"ranges":prefix.regions.len(),
            "hidden_bytes":HIDDEN_BYTES,"status_read_bytes":status},
            "restore":{"state_bytes":bytes,"ranges":prefix.regions.len(),
                "hidden_bytes":HIDDEN_BYTES,"hidden_copies":1}},
        "extents":{"packed":packed,"restored_state":restored,"restored_hidden":hidden_extent},
        "observed":{"pending":{"before_clear":true,"after_clear":true,"busy_before_clear":true,
            "busy_after_clear":true,"work_retained":true,"cache_miss_after_clear":true,
            "clear_started_seconds":0.0,"clear_returned_seconds":1.0,"second_query_seconds":2.0,
            "eviction":{"cache_entries_before":1,"cache_bytes_before":packed.1,"rc_before":2,
                "cache_entries_after":0,"cache_bytes_after":0,"rc_after":1,"retained_packed_bytes":packed.1}},
            "retired_seconds":3.0,"watchdogs":[{"armed":true,"retired":true,"joined":true,
                "release_cause":"controller","failure":null}],"stale_ticket_rejected":true,
            "closed":true,"empty":true,"committed_extent":restored,"committed_past":4,
            "cache_counters":{"hits":1,"misses":1,"evictions":0}},
        "rc_before_payload_drop":1,"states":{"prefix_source":prefix,"prefix_restored":prefix,
            "cold_suffix":suffix,"pending_suffix":suffix},
        "hidden":{"prefix_source":hidden,"retained_restored":hidden},"scope":"synthetic",
        "packed_owner_destroyed_after_retirement":true});
    report
}

fn parsed(report: &Value) -> (BoundaryCheckRequest, Prefix) {
    (
        serde_json::from_value(report["request"].clone()).unwrap(),
        parse_prefix(report["prefix"].clone()).unwrap(),
    )
}

#[test]
fn complete_bf16_and_fp8_sidecars_replay_with_input_digest() {
    for kv in [Kv::Bf16, Kv::Fp8] {
        let directory = tempfile::tempdir().unwrap();
        let report = fixture(directory.path(), kv);
        let input = serde_json::to_vec(&report).unwrap();
        let verdict = revalidate(&input);
        assert!(verdict.all_passed, "{:?}", verdict.error);
        assert_eq!(
            verdict.input_report_sha256,
            hex::encode(Sha256::digest(&input))
        );
        let (request, prefix) = parsed(&report);
        validate_prefix(&request, &prefix).unwrap();
    }
}

#[test]
fn metadata_cannot_replace_complete_canonical_state_or_actual_vectors() {
    let directory = tempfile::tempdir().unwrap();
    let report = fixture(directory.path(), Kv::Bf16);
    let (request, _) = parsed(&report);
    let cases = [
        ("/states/prefix_restored/regions", json!([])),
        ("/states/pending_suffix/past", json!(3)),
        ("/states/prefix_source/capacity", json!(9)),
        ("/states/cold_suffix/poisoned", json!(true)),
        ("/states/pending_suffix/regions/0/range/bytes", json!(1)),
        ("/logits", json!([])),
        ("/cold_control_logits/0", json!(1)),
        ("/selected_id", json!(248320)),
        ("/cold_control_id", json!(8)),
        ("/request_tokens/3", json!(11)),
        ("/partition/0", json!(4)),
        ("/observed/committed_past", json!(3)),
        ("/observed/committed_extent/0", json!(55)),
        ("/observed/pending/eviction/cache_bytes_after", json!(1)),
        ("/observed/pending/eviction/retained_packed_bytes", json!(0)),
        ("/observed/pending/after_clear", json!(false)),
        ("/observed/pending/second_query_seconds", json!(4.0)),
        ("/observed/watchdogs/0/failure", json!("deadline")),
        ("/observed/watchdogs/0/release_cause", json!("deadline")),
        ("/extents/restored_state/0", json!(1024)),
        ("/extents/packed/0", json!(u64::MAX)),
        ("/copies/capture/status_read_bytes", json!(1)),
        ("/packed_owner_destroyed_after_retirement", json!(false)),
    ];
    for (pointer, value) in cases {
        let mut changed = report["prefix"].clone();
        *changed.pointer_mut(pointer).unwrap() = value;
        let prefix: Prefix = serde_json::from_value(changed).unwrap();
        assert!(validate_prefix(&request, &prefix).is_err(), "{pointer}");
    }
    for pointer in [
        "/states/prefix_source/regions",
        "/states/prefix_restored/regions",
    ] {
        let mut changed = report.clone();
        *changed["prefix"].pointer_mut(pointer).unwrap() = json!([]);
        assert!(!revalidate(&serde_json::to_vec(&changed).unwrap()).all_passed);
    }
    let (_, prefix) = parsed(&report);
    let mut wrong_kv = request;
    wrong_kv.kv = Kv::Fp8;
    assert!(validate_prefix(&wrong_kv, &prefix).is_err());
}

#[test]
fn prefix_shape_is_strict_while_baseline_replay_ignores_auxiliary_prefix() {
    let directory = tempfile::tempdir().unwrap();
    let original = fixture(directory.path(), Kv::Bf16);
    let mut report = original.clone();
    report["prefix"] = json!({"all_passed":true});
    let input = serde_json::to_vec(&report).unwrap();
    assert!(replay::revalidate(&input).all_passed);
    assert!(!revalidate(&input).all_passed);
    assert!(!revalidate(b"{}").all_passed);
    let report = original;
    for pointer in [
        "",
        "/observed",
        "/observed/pending",
        "/copies/capture",
        "/states/prefix_source",
    ] {
        let mut prefix = report["prefix"].clone();
        prefix
            .pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("extra".into(), json!(0));
        assert!(parse_prefix(prefix).is_err());
    }
    let mut prefix = report["prefix"].clone();
    prefix["logits"][0] = json!(65536);
    assert!(parse_prefix(prefix).is_err());
    let mut changed = report;
    changed["all_passed"] = json!(false);
    assert!(!revalidate(&serde_json::to_vec(&changed).unwrap()).all_passed);
}

fn replace(path: &Path, bytes: &[u8], readonly: bool) {
    fs::remove_file(path).unwrap();
    fs::write(path, bytes).unwrap();
    if readonly {
        let mut permissions = fs::metadata(path).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(path, permissions).unwrap();
    }
}

#[test]
fn prefix_sidecars_reject_missing_writable_tampered_and_changed_bytes() {
    let directory = tempfile::tempdir().unwrap();
    let report = fixture(directory.path(), Kv::Bf16);
    let (request, prefix) = parsed(&report);
    let manifest = std::path::PathBuf::from(
        report["prefix"]["hidden"]["prefix_source"]["path"]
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
        assert!(validate_prefix(&request, &prefix).is_err());
        fs::write(path, &original).unwrap();
        assert!(validate_prefix(&request, &prefix).is_err());
        let mut damaged = original.clone();
        damaged[0] ^= 1;
        replace(path, &damaged, true);
        assert!(validate_prefix(&request, &prefix).is_err());
        replace(path, &original, true);
    }
    let mut changed = report["prefix"].clone();
    let bytes = prefix.states.pending_suffix.regions[0].range.bytes;
    let other = compare::Blob::capture(directory.path(), bytes, |_, data| {
        data.fill(1);
        Ok(())
    })
    .unwrap();
    changed["states"]["pending_suffix"]["regions"][0]["data"] =
        serde_json::to_value(other).unwrap();
    assert!(validate_prefix(&request, &serde_json::from_value(changed).unwrap()).is_err());
}
