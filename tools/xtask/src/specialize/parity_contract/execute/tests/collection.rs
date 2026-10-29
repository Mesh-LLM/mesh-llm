use super::*;

// These are synthetic protocol fixtures, never model qualification evidence.
#[test]
fn valid_child_receipts_reach_collector_and_preserve_nonqualifying_gate() {
    let sandbox = Sandbox::new();
    let output = sandbox.0.join("run");
    let (mut manifest, _) = fixture(&output);
    manifest.claim = Claim::PhaseBEvidenceOnly;
    manifest.pairs = 1;
    manifest.required_quality.clear();
    manifest.cells.retain(|cell| {
        [
            Profile::Bf16Off,
            Profile::Bf16Mtp4,
            Profile::Fp8Off,
            Profile::Fp8Mtp4,
        ]
        .contains(&cell.key.profile)
            && [106, 8192].contains(&cell.key.input_tokens)
    });
    let mut jobs = Vec::new();
    for cell in &mut manifest.cells {
        cell.output_tokens = 16;
        for (position, side) in [Side::Ours, Side::Ninfer].into_iter().enumerate() {
            let id = format!("{:?}-{}-{side:?}", cell.key.profile, cell.key.input_tokens);
            let warm_count = match cell.resolved.mtp_depth {
                0 => 2,
                4 => 6,
                _ => unreachable!(),
            };
            let warm = RequestReceipt {
                schema: SCHEMA.into(),
                receipt_id: format!("{id}-w"),
                process_id: String::new(),
                cell: cell.key.clone(),
                side,
                pair: 0,
                pair_position: u8::try_from(position).unwrap(),
                role: Role::Warmup,
                request_id: format!("{id}-w"),
                result_request_id: format!("{id}-w"),
                warmup_request_id: None,
                build: manifest.builds[&side].clone(),
                resolved: cell.resolved.clone(),
                prompt_token_ids: cell.prompt_token_ids.clone(),
                prompt_sha256: cell.prompt_sha256.clone(),
                prepared_prompt_count: cell.key.input_tokens,
                generated_token_ids: vec![1; warm_count],
                actual_output_count: warm_count,
                finish_reason: "length".into(),
                reused_prompt_tokens: 0,
                request_enter_ns: 1,
                result_return_ns: 2,
                request_wall_ns: 1.0,
                attribution_metrics: Default::default(),
                peak_memory_bytes: None,
                peak_memory_method: String::new(),
                exit_code: Some(0),
                completed: true,
            };
            let mut measured = warm.clone();
            measured.role = Role::Measured;
            measured.receipt_id = format!("{id}-m");
            measured.request_id = measured.receipt_id.clone();
            measured.result_request_id = measured.request_id.clone();
            measured.warmup_request_id = Some(warm.request_id.clone());
            measured.generated_token_ids = vec![1; 16];
            measured.actual_output_count = 16;
            measured.request_enter_ns = 3;
            measured.result_return_ns = 4;
            let sample = Sample {
                warmup: warm,
                measured,
                ordinary_target_receipt_id: None,
                ordinary_target_token_ids: None,
                ordinary_target_identity: None,
            };
            let mut job = Job {
                executable: std::env::current_exe().unwrap(),
                args: Vec::new(),
                env: Vec::new(),
                cell: cell.key.clone(),
                side,
                pair: 0,
                pair_position: u8::try_from(position).unwrap(),
                receipt_directory: output.join(format!("job-{}", jobs.len())),
            };
            child_job(&mut job, "receipts");
            job.env.push((
                "PARITY_TEST_SAMPLE".into(),
                serde_json::to_string(&sample).unwrap(),
            ));
            jobs.push(job);
        }
    }
    let plan = Plan {
        schema: PLAN_SCHEMA.into(),
        jobs,
    };
    for (name, value) in [
        ("manifest.json", serde_json::to_value(&manifest).unwrap()),
        ("commands.json", serde_json::to_value(&plan).unwrap()),
        ("quality.json", serde_json::json!([])),
    ] {
        save_json(&sandbox.0.join(name), &value).unwrap();
    }
    let args = [
        "--manifest".into(),
        sandbox.0.join("manifest.json").display().to_string(),
        "--commands".into(),
        sandbox.0.join("commands.json").display().to_string(),
        "--quality".into(),
        sandbox.0.join("quality.json").display().to_string(),
        "--output".into(),
        output.display().to_string(),
    ];
    assert!(run(&args).is_err());
    let samples: Vec<Sample> =
        serde_json::from_slice(&fs::read(output.join("samples.json")).unwrap()).unwrap();
    assert_eq!(samples.len(), 16);
    assert!(
        samples
            .iter()
            .filter(|s| s.measured.side == Side::Ours && s.measured.resolved.mtp_depth > 0)
            .all(|s| s.ordinary_target_receipt_id.is_some())
    );
    let parity: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("parity.json")).unwrap()).unwrap();
    assert_eq!(parity["complete"], false);
    assert_eq!(parity["verdict"], "INCOMPLETE");
}
