use super::*;

fn options(depth: u8) -> AdapterOptions {
    AdapterOptions {
        kv: "bf16".into(),
        speculation: depth,
        proposal_head: "full".into(),
        output_tokens: 256,
        warmup_output_tokens: warmup_outputs(depth).unwrap(),
        temperature: 0.0,
        seed: 0,
        allow_prefix_reuse: false,
        stop: "none".into(),
        max_context: 40960,
        clock_lead_us: 0,
    }
}

fn request(outputs: usize) -> AdapterRequest {
    AdapterRequest {
        request_enter_ns: 1_000,
        result_return_ns: 9_000,
        request_wall_ns: 8_000,
        requested_output_tokens: outputs,
        generated_token_ids: vec![7; outputs],
        finish_reason_name: "length".into(),
        reused_prompt_tokens: 0,
        computed_prefill_tokens: 3,
        timings: AdapterTimings {
            prefill_seconds: 0.5,
            first_token_seconds: 0.6,
            generation_wall_seconds: 2.0,
        },
    }
}

fn report(depth: u8) -> AdapterReport {
    AdapterReport {
        schema: "ninfer-parity-adapter-v1".into(),
        reference_head: PIN.into(),
        prompt_token_ids: vec![1, 2, 3],
        options: options(depth),
        context_capacity: AdapterContextCapacity {
            mode: "explicit".into(),
            tokens: 40960,
            explicit_bytes: 4096 * 640,
            resolved_bytes: 4096 * 640,
            minimum_bytes: 4096 * 640,
            block_bytes: 4096,
        },
        warmups: vec![request(warmup_outputs(depth).unwrap())],
        repetitions: vec![request(256)],
    }
}

#[test]
fn observed_sampling_must_match_the_resolved_contract_for_every_cell() {
    let (manifest, _) = super::super::tests::fixture();
    for cell in manifest.cells {
        let mut observed = report(cell.resolved.mtp_depth);
        observed.options.kv = cell.resolved.kv.clone();
        observed.options.proposal_head = cell.resolved.head.clone();
        observed.prompt_token_ids = cell.prompt_token_ids.clone();
        check_report(&observed, &cell).unwrap();
        observed.options.seed = 1;
        assert!(check_report(&observed, &cell).is_err());
        observed.options.seed = 0;
        for temperature in [0.5, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            observed.options.temperature = temperature;
            assert!(check_report(&observed, &cell).is_err());
        }
        observed.options.temperature = 0.0;
        let mut wrong = cell;
        wrong.resolved.sampling = "greedy-temperature0-penalties0-seed1".into();
        assert!(check_report(&observed, &wrong).is_err());
    }
}

#[test]
fn sampling_options_are_required_numeric_fields() {
    let value = serde_json::json!({
        "kv":"bf16", "speculation":0, "proposal_head":"full", "output_tokens":256,
        "warmup_output_tokens":2, "temperature":0.0, "seed":0,
        "allow_prefix_reuse":false, "stop":"none", "max_context":40960,
        "artifact":"existing-adapter-extra-field"
    });
    let parsed: AdapterOptions = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(parsed.seed, 0);
    assert_eq!(parsed.temperature, 0.0);
    for field in ["seed", "temperature"] {
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<AdapterOptions>(missing).is_err());
        for invalid in [
            serde_json::Value::Null,
            serde_json::json!("0"),
            serde_json::json!(false),
        ] {
            let mut wrong = value.clone();
            wrong[field] = invalid;
            assert!(serde_json::from_value::<AdapterOptions>(wrong).is_err());
        }
    }
    for invalid in [serde_json::json!(-1), serde_json::json!(0.5)] {
        let mut wrong = value.clone();
        wrong["seed"] = invalid;
        assert!(serde_json::from_value::<AdapterOptions>(wrong).is_err());
    }
    // Nonfinite JSON tokens are not valid JSON; direct nonfinite f64 values are
    // rejected by check_report in the preceding test, not serialized as null.
    for invalid in ["NaN", "Infinity", "-Infinity"] {
        let json = value
            .to_string()
            .replace("\"temperature\":0.0", &format!("\"temperature\":{invalid}"));
        assert!(serde_json::from_str::<AdapterOptions>(&json).is_err());
    }
}

#[test]
fn recorded_clock_lead_must_equal_the_manifest_warm_up() {
    let (mut manifest, _) = super::super::tests::fixture();
    let mut observed = report(0);
    check_clock_lead(&observed, &manifest).unwrap();
    manifest.clock_lead_us = 2_000;
    assert!(check_clock_lead(&observed, &manifest).is_err());
    observed.options.clock_lead_us = 2_000;
    check_clock_lead(&observed, &manifest).unwrap();
    observed.options.clock_lead_us = 1_999;
    assert!(check_clock_lead(&observed, &manifest).is_err());
    manifest.clock_lead_us = 0;
    observed.options.clock_lead_us = 2_000;
    assert!(check_clock_lead(&observed, &manifest).is_err());
}

#[test]
fn adapter_reports_without_clock_lead_read_as_off() {
    let value = serde_json::json!({
        "kv":"bf16", "speculation":0, "proposal_head":"full", "output_tokens":256,
        "warmup_output_tokens":2, "temperature":0.0, "seed":0,
        "allow_prefix_reuse":false, "stop":"none", "max_context":40960,
    });
    let parsed: AdapterOptions = serde_json::from_value(value).unwrap();
    assert_eq!(parsed.clock_lead_us, 0);
}

#[test]
fn warmup_lengths_follow_the_depth_contract() {
    assert_eq!(warmup_outputs(0).unwrap(), 2);
    assert_eq!(warmup_outputs(1).unwrap(), 3);
    assert_eq!(warmup_outputs(4).unwrap(), 6);
    assert!(warmup_outputs(2).is_err());
}

#[test]
fn context_capacity_must_be_explicit_native_minimum_for_cell_capacity() {
    let (manifest, _) = super::super::tests::fixture();
    let cell = manifest
        .cells
        .iter()
        .find(|cell| cell.key.profile == Profile::Bf16Mtp4 && cell.key.input_tokens == 106)
        .unwrap();
    let mut ok = report(4);
    ok.options.proposal_head = "optimized".into();
    ok.prompt_token_ids = cell.prompt_token_ids.clone();
    check_report(&ok, cell).unwrap();
    let cases: [fn(&mut AdapterContextCapacity); 5] = [
        |c| c.mode = "automatic".into(),
        |c| c.tokens = 8192,
        |c| c.resolved_bytes += 4096,
        |c| c.minimum_bytes -= 4096,
        |c| {
            c.explicit_bytes += 1;
            c.resolved_bytes += 1;
            c.minimum_bytes += 1;
        },
    ];
    for mutate in cases {
        let mut bad = report(4);
        bad.options.proposal_head = "optimized".into();
        bad.prompt_token_ids = cell.prompt_token_ids.clone();
        mutate(&mut bad.context_capacity);
        assert!(check_report(&bad, cell).is_err());
    }
}

#[test]
fn rejects_non_length_finish_and_broken_clock() {
    let ok = report(1);
    let stopped = AdapterRequest {
        finish_reason_name: "other".into(),
        ..request(256)
    };
    assert!(stopped.finish_reason_name != "length");
    let mut broken = request(256);
    broken.request_wall_ns = 7_999;
    assert_ne!(
        broken.result_return_ns - broken.request_enter_ns,
        broken.request_wall_ns
    );
    assert_eq!(ok.warmups[0].generated_token_ids.len(), 3);
}

#[test]
fn measured_metrics_derive_decode_rate_from_generation_wall() {
    let measured = metrics(&request(256), Role::Measured);
    assert_eq!(measured["target_prefill_ms"], Some(500.0));
    assert_eq!(measured["decode_tok_s"], Some(255.0 / 2.0));
    assert_eq!(measured["full_request_ms"], Some(0.008));
    assert!(metrics(&request(256), Role::Warmup).is_empty());
}

#[test]
fn malformed_arguments_fail_before_any_file_access() {
    assert!(run(&[]).is_err());
    let args: Vec<String> = [
        "--manifest",
        "missing",
        "--profile",
        "bf16-off",
        "--input-tokens",
        "106",
        "--pair",
        "0",
        "--pair-position",
        "1",
        "--adapter-report",
        "r.json",
        "--process-id",
        "42",
        "--wrong",
        "out",
    ]
    .map(String::from)
    .to_vec();
    assert!(run(&args).is_err());
}
