use super::*;
use serde_json::json;

fn fixture() -> (Manifest, serde_json::Value, Launch) {
    let (mut manifest, _) = super::super::tests::fixture();
    for build in manifest.builds.values_mut() {
        build.driver = "13040".into();
    }
    manifest.cells[0].resolved.startup_warmup = "one-full-prompt-plus-depth+2-outputs".into();
    let cell = &manifest.cells[0];
    let build = &manifest.builds[&Side::Ours];
    let warm = json!({
        "input_token_ids":cell.prompt_token_ids,"generated_token_ids":[11,12],
        "final_cursor_past":cell.key.input_tokens+1,
        "request_timing":{"contract":TIMING,"request_enter_ns":10,
            "result_return_ns":20,"request_wall_ns":10,"retained_outputs":2,
            "first_accepted_output_ns":12,"last_accepted_output_ns":18,"accepted_output_wall_ns":6},
    });
    let measured = json!({
        "generated_token_ids":vec![13;256],"final_cursor_past":cell.key.input_tokens+255,
        "prefill_seconds":0.1,"decode_total_seconds":99.0,
        "request_timing":{"contract":TIMING,"request_enter_ns":30,
            "result_return_ns":1_600_000_030_u64,"request_wall_ns":1_600_000_000_u64,
            "retained_outputs":256,"first_accepted_output_ns":100_000_030,
            "last_accepted_output_ns":1_600_000_030_u64,"accepted_output_wall_ns":1_500_000_000},
    });
    let report = json!({
        "completed":true,"process_id":42,"executable_sha256":build.executable_sha256,
        "ptx_sha256":build.ptx_sha256,"configured_capacity":40960,
        "prompt_token_ids":cell.prompt_token_ids,"fixed_output_tokens":256,
        "repetition_count":1,"speculation_mode":"off","gpu_greedy":true,
        "benchmark_selectors":{
            "MESH_SPECIALIZE_BENCH_TIMING":"raw-ids-v2",
            "MESH_SPECIALIZE_DECODE_GRAPH":null,"MESH_SPECIALIZE_VERIFY_GRAPH":"auto",
            "MESH_SPECIALIZE_DEVICE_POOL":null,"MESH_SPECIALIZE_SAMPLING":null,
            "MESH_SPECIALIZE_PREFIX_CACHE":null,"MESH_SPECIALIZE_SPECULATION_STOP":null},
        "raw_token_identity":{"tokenizer_sha256":build.tokenizer_sha256,"head":"full",
            "head_domain_sha256":cell.resolved.head_domain_sha256,"prompt_transform":"raw-ids-no-transform"},
        "model_source":{"source_sha256":build.model_sha256,"source_dirty":false},
        "device":{"uuid":build.gpu_uuid,"driver_version":13040},
        "execution":{"execution":"stream","prefix_cache":null,"stream_forward":{"kv_dtype":"bf16",
            "max_rows":cell.key.input_tokens.min(2048),"stream_max_rows":2048}},
        "warmup":warm,"repetitions":[measured],
    });
    let launch = Launch {
        cell: cell.key.clone(),
        pair: 0,
        pair_position: 0,
        exit_code: 0,
        raw_sha256: "a".repeat(64),
    };
    (manifest, report, launch)
}

#[test]
fn converts_observed_ids_clock_and_phases_without_claiming_peak_memory() {
    let (manifest, value, launch) = fixture();
    let raw = serde_json::from_value(value).unwrap();
    let [warm, measured] = receipts(&raw, &manifest.cells[0], &manifest, &launch).unwrap();
    assert_eq!(warm.generated_token_ids, [11, 12]);
    assert_eq!(measured.generated_token_ids, vec![13; 256]);
    assert_eq!(measured.request_wall_ns, 1_600_000_000.0);
    assert_eq!(
        measured.attribution_metrics["target_prefill_ms"],
        Some(100.0)
    );
    assert_eq!(measured.attribution_metrics["decode_tok_s"], Some(170.0));
    assert!(measured.peak_memory_bytes.is_none());
}

#[test]
fn rejects_mismatched_observed_identity_and_settings() {
    let (manifest, value, launch) = fixture();
    for pointer in [
        "/executable_sha256",
        "/ptx_sha256",
        "/model_source/source_sha256",
        "/raw_token_identity/tokenizer_sha256",
        "/raw_token_identity/head_domain_sha256",
        "/raw_token_identity/prompt_transform",
        "/device/uuid",
        "/execution/stream_forward/kv_dtype",
        "/benchmark_selectors/MESH_SPECIALIZE_DECODE_GRAPH",
        "/benchmark_selectors/MESH_SPECIALIZE_SPECULATION_STOP",
    ] {
        let mut altered = value.clone();
        *altered.pointer_mut(pointer).unwrap() = json!("different");
        let raw = serde_json::from_value(altered).unwrap();
        assert!(
            receipts(&raw, &manifest.cells[0], &manifest, &launch).is_err(),
            "{pointer}"
        );
    }
}

#[test]
fn rejects_failed_process_and_incorrect_alternating_launch_position() {
    let (manifest, value, mut launch) = fixture();
    let raw = serde_json::from_value(value).unwrap();
    launch.exit_code = 9;
    assert!(receipts(&raw, &manifest.cells[0], &manifest, &launch).is_err());
    launch.exit_code = 0;
    launch.pair_position = 1;
    assert!(receipts(&raw, &manifest.cells[0], &manifest, &launch).is_err());
}

#[test]
fn rejects_warmup_without_actual_prepared_prompt_ids() {
    let (manifest, mut value, launch) = fixture();
    value["warmup"]
        .as_object_mut()
        .unwrap()
        .remove("input_token_ids");
    let raw = serde_json::from_value(value).unwrap();
    assert!(receipts(&raw, &manifest.cells[0], &manifest, &launch).is_err());
}

#[test]
fn rejects_configured_chunk_ceiling_even_when_active_short_prompt_extent_matches() {
    let (manifest, mut value, launch) = fixture();
    value["execution"]["stream_forward"]["stream_max_rows"] = json!(512);
    let raw = serde_json::from_value(value).unwrap();
    assert!(receipts(&raw, &manifest.cells[0], &manifest, &launch).is_err());
}

#[test]
fn rejects_empty_truncated_nonmonotonic_and_legacy_requests() {
    let (manifest, value, launch) = fixture();
    for (pointer, replacement) in [
        ("/repetitions/0/generated_token_ids", json!([])),
        ("/repetitions/0/generated_token_ids", json!([13])),
        ("/repetitions/0/request_timing/contract", json!("legacy")),
        ("/repetitions/0/request_timing/request_wall_ns", json!(5)),
        (
            "/repetitions/0/request_timing/accepted_output_wall_ns",
            json!(5),
        ),
        ("/warmup/request_timing/result_return_ns", json!(40)),
        ("/repetition_count", json!(2)),
        ("/gpu_greedy", json!(false)),
        ("/execution/prefix_cache", json!({"hits":1})),
    ] {
        let mut altered = value.clone();
        *altered
            .pointer_mut(pointer)
            .unwrap_or_else(|| panic!("{pointer}")) = replacement;
        let raw = serde_json::from_value(altered).unwrap();
        assert!(
            receipts(&raw, &manifest.cells[0], &manifest, &launch).is_err(),
            "{pointer}"
        );
    }
}

#[test]
fn converts_speculative_reports_only_with_matching_full_warmup_and_unstopped_depth() {
    let (mut manifest, mut value, mut launch) = fixture();
    let cell = &mut manifest.cells[0];
    cell.key.profile = Profile::Bf16Mtp4;
    cell.resolved.mtp_depth = 4;
    cell.resolved.head = "optimized".into();
    launch.cell = cell.key.clone();
    value["raw_token_identity"]["head"] = json!("optimized");
    value["speculation_mode"] = json!("mtp4");
    value["warmup"]["generated_token_ids"] = json!([11, 12, 13, 14, 15, 16]);
    value["warmup"]["final_cursor_past"] = json!(cell.key.input_tokens + 5);
    value["warmup"]["request_timing"]["retained_outputs"] = json!(6);
    for pointer in ["/warmup", "/repetitions/0"] {
        value.pointer_mut(pointer).unwrap()["speculation"] = json!({
            "depth":4,"stopped":false,"discarded_after_stop":0});
    }
    let raw = serde_json::from_value(value.clone()).unwrap();
    assert!(receipts(&raw, &manifest.cells[0], &manifest, &launch).is_ok());
    value["repetitions"][0]["speculation"]["stopped"] = json!(true);
    let raw = serde_json::from_value(value).unwrap();
    assert!(receipts(&raw, &manifest.cells[0], &manifest, &launch).is_err());
}

#[test]
fn measured_clock_lead_must_equal_the_manifest_warm_up_and_warmup_never_leads() {
    let (mut manifest, mut value, launch) = fixture();
    let accepts = |manifest: &Manifest, value: &serde_json::Value| {
        let raw = serde_json::from_value(value.clone()).unwrap();
        receipts(&raw, &manifest.cells[0], manifest, &launch).is_ok()
    };
    assert!(accepts(&manifest, &value));
    value["repetitions"][0]["clock_lead_us"] = json!(null);
    assert!(accepts(&manifest, &value));
    manifest.clock_lead_us = 2_000;
    assert!(!accepts(&manifest, &value));
    value["repetitions"][0]["clock_lead_us"] = json!(2_000);
    assert!(accepts(&manifest, &value));
    value["repetitions"][0]["clock_lead_us"] = json!(5_000);
    assert!(!accepts(&manifest, &value));
    value["repetitions"][0]["clock_lead_us"] = json!(2_000);
    value["warmup"]["clock_lead_us"] = json!(2_000);
    assert!(!accepts(&manifest, &value));
    manifest.clock_lead_us = 0;
    value["warmup"]["clock_lead_us"] = json!(null);
    assert!(!accepts(&manifest, &value));
}

#[test]
fn recorded_opt_ins_must_equal_the_manifest_declaration() {
    let (mut manifest, mut value, launch) = fixture();
    let accepts = |manifest: &Manifest, value: &serde_json::Value| {
        let raw = serde_json::from_value(value.clone()).unwrap();
        receipts(&raw, &manifest.cells[0], manifest, &launch).is_ok()
    };
    let both = json!({"MESH_SPECIALIZE_FP8_PREFILL_BOUNDS":"on",
        "MESH_SPECIALIZE_FP8_PREFILL_TRIPLE":"on"});
    value["benchmark_opt_ins"] = both.clone();
    assert!(!accepts(&manifest, &value));
    manifest.ours_opt_in_env = vec![
        ("MESH_SPECIALIZE_FP8_PREFILL_TRIPLE".into(), "on".into()),
        ("MESH_SPECIALIZE_FP8_PREFILL_BOUNDS".into(), "on".into()),
    ];
    assert!(accepts(&manifest, &value));
    value.as_object_mut().unwrap().remove("benchmark_opt_ins");
    assert!(!accepts(&manifest, &value));
    value["benchmark_opt_ins"] = json!({"MESH_SPECIALIZE_FP8_PREFILL_TRIPLE":"on"});
    assert!(!accepts(&manifest, &value));
    value["benchmark_opt_ins"] = both;
    value["benchmark_opt_ins"]["MESH_SPECIALIZE_FP8_PREFILL_BOUNDS"] = json!("off");
    assert!(!accepts(&manifest, &value));
    value["benchmark_opt_ins"]["MESH_SPECIALIZE_FP8_PREFILL_BOUNDS"] = json!("on");
    value["benchmark_opt_ins"]["MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED"] = json!("on");
    assert!(!accepts(&manifest, &value));
}

#[test]
fn import_command_writes_joinable_receipts_and_rejects_changed_raw_file() {
    use sha2::{Digest, Sha256};
    let (manifest, value, mut launch) = fixture();
    let temporary = std::env::temp_dir().join(format!("raw-import-{}", std::process::id()));
    std::fs::create_dir(&temporary).unwrap();
    let raw_bytes = serde_json::to_vec(&value).unwrap();
    launch.raw_sha256 = hex::encode(Sha256::digest(&raw_bytes));
    let manifest_path = temporary.join("manifest.json");
    let report_path = temporary.join("raw.json");
    let launch_path = temporary.join("launch.json");
    let output_path = temporary.join("receipts");
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    std::fs::write(&report_path, raw_bytes).unwrap();
    std::fs::write(
        &launch_path,
        serde_json::to_vec(&json!({
            "cell":launch.cell,"pair":launch.pair,"pair_position":launch.pair_position,
            "exit_code":launch.exit_code,"raw_sha256":launch.raw_sha256,
        }))
        .unwrap(),
    )
    .unwrap();
    let args = [
        "--manifest".into(),
        manifest_path.display().to_string(),
        "--raw-report".into(),
        report_path.display().to_string(),
        "--launch".into(),
        launch_path.display().to_string(),
        "--output".into(),
        output_path.display().to_string(),
    ];
    super::super::run_raw(&args).unwrap();
    let samples = collect::collect(&manifest, &output_path).unwrap();
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].measured.generated_token_ids, vec![13; 256]);
    std::fs::write(&report_path, b"{}").unwrap();
    assert!(super::super::run_raw(&args).is_err());
    std::fs::remove_dir_all(temporary).unwrap();
}
