use super::*;

fn receipt(job: &Job, manifest: &Manifest, role: Role) -> RequestReceipt {
    let cell = &manifest.cells[0];
    let count = if role == Role::Warmup {
        2
    } else {
        cell.output_tokens
    };
    RequestReceipt {
        schema: SCHEMA.into(),
        receipt_id: format!("{role:?}"),
        process_id: "ours-1".into(),
        cell: job.cell.clone(),
        side: job.side,
        pair: job.pair,
        pair_position: job.pair_position,
        role,
        request_id: format!("{role:?}"),
        result_request_id: format!("{role:?}"),
        warmup_request_id: None,
        build: manifest.builds[&job.side].clone(),
        resolved: cell.resolved.clone(),
        prompt_token_ids: cell.prompt_token_ids.clone(),
        prompt_sha256: cell.prompt_sha256.clone(),
        prepared_prompt_count: cell.key.input_tokens,
        generated_token_ids: vec![1; count],
        actual_output_count: count,
        finish_reason: "length".into(),
        reused_prompt_tokens: 0,
        request_enter_ns: 0,
        result_return_ns: 1,
        request_wall_ns: 1.0,
        attribution_metrics: Default::default(),
        peak_memory_bytes: None,
        peak_memory_method: String::new(),
        exit_code: Some(0),
        completed: true,
    }
}

#[test]
fn receipt_identity_build_exit_and_observed_position_mismatches_are_rejected() {
    let sandbox = Sandbox::new();
    let (manifest, plan) = fixture(&sandbox.0);
    let job = &plan.jobs[0];
    fs::create_dir(&job.receipt_directory).unwrap();
    let attempt = Attempt {
        job_index: 0,
        observed_pair_position: 0,
        process_id: Some(1),
        exit_code: Some(0),
        status: None,
        success: true,
        error: None,
    };
    let original = receipt(job, &manifest, Role::Warmup);
    let measured = receipt(job, &manifest, Role::Measured);
    save_json(&job.receipt_directory.join("measured.json"), &measured).unwrap();
    let mut variants = Vec::new();
    let mut wrong = original.clone();
    wrong.role = Role::Measured;
    variants.push(wrong);
    let mut wrong = original.clone();
    wrong.side = Side::Ninfer;
    variants.push(wrong);
    let mut wrong = original.clone();
    wrong.cell.input_tokens += 1;
    variants.push(wrong);
    let mut wrong = original.clone();
    wrong.pair = 1;
    variants.push(wrong);
    let mut wrong = original.clone();
    wrong.pair_position = 1;
    variants.push(wrong);
    let mut wrong = original.clone();
    wrong.build.executable_sha256 = "0".repeat(64);
    variants.push(wrong);
    let mut wrong = original.clone();
    wrong.exit_code = Some(1);
    variants.push(wrong);
    let mut wrong = original.clone();
    wrong.completed = false;
    variants.push(wrong);
    let mut wrong = original.clone();
    wrong.process_id = "ours-9999".into();
    variants.push(wrong);
    for wrong in variants {
        let path = job.receipt_directory.join("warmup.json");
        save_json(&path, &wrong).unwrap();
        assert!(verify_receipts(job, 0, &manifest, &attempt).is_err());
        fs::remove_file(path).unwrap();
    }
    save_json(&job.receipt_directory.join("warmup.json"), &original).unwrap();
    assert!(verify_receipts(job, 0, &manifest, &attempt).is_ok());
    // Even correct self-declared positions cannot replace a different observed launch slot.
    assert!(verify_receipts(job, 1, &manifest, &attempt).is_err());
}
