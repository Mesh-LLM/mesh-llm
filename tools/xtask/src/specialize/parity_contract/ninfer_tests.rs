use super::*;

fn options(depth: u8) -> AdapterOptions {
    AdapterOptions {
        kv: "bf16".into(),
        speculation: depth,
        proposal_head: "full".into(),
        output_tokens: 256,
        warmup_output_tokens: warmup_outputs(depth).unwrap(),
        allow_prefix_reuse: false,
        stop: "none".into(),
        max_context: 40960,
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
