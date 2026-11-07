use super::*;

#[test]
fn exact_coverage_and_alternating_adjacent_pairs_are_admitted() {
    // Given a complete preassigned plan, when admitting it, all cells must survive.
    let sandbox = Sandbox::new();
    let (manifest, plan) = fixture(&sandbox.0);
    assert!(admit(&manifest, &plan, &sandbox.0).is_ok());
    assert_eq!(plan.jobs.len(), 35 * 7 * 2);
}

#[test]
fn duplicate_missing_extra_and_wrong_order_jobs_are_rejected() {
    let sandbox = Sandbox::new();
    let (manifest, plan) = fixture(&sandbox.0);
    let mut variants = Vec::new();
    let mut missing = plan.clone();
    missing.jobs.pop();
    variants.push(missing);
    let mut duplicate = plan.clone();
    duplicate.jobs.push(plan.jobs[0].clone());
    variants.push(duplicate);
    let mut extra = plan.clone();
    extra.jobs[0].pair = manifest.pairs;
    variants.push(extra);
    let mut swapped = plan.clone();
    swapped.jobs.swap(0, 1);
    variants.push(swapped);
    let mut position = plan.clone();
    position.jobs[0].pair_position = 1;
    variants.push(position);
    let mut separated = plan.clone();
    separated.jobs.swap(1, 3);
    variants.push(separated);
    // When each malformed plan crosses admission, none may launch.
    for variant in variants {
        assert!(admit(&manifest, &variant, &sandbox.0).is_err());
    }
}

#[test]
fn unsafe_paths_environment_and_builds_are_rejected() {
    let sandbox = Sandbox::new();
    let (manifest, plan) = fixture(&sandbox.0);
    let mut variants = Vec::new();
    let mut relative = plan.clone();
    relative.jobs[0].executable = "xtask".into();
    variants.push(relative);
    let mut outside = plan.clone();
    outside.jobs[0].receipt_directory = sandbox.0.parent().unwrap().join("outside");
    variants.push(outside);
    let mut overlapping = plan.clone();
    overlapping.jobs[1].receipt_directory = overlapping.jobs[0].receipt_directory.join("nested");
    variants.push(overlapping);
    let mut no_output = plan.clone();
    no_output.jobs[0].args.clear();
    variants.push(no_output);
    let mut duplicate_env = plan.clone();
    duplicate_env.jobs[0].env = vec![("KEY".into(), "a".into()), ("KEY".into(), "b".into())];
    variants.push(duplicate_env);
    let mut wrong_build = manifest.clone();
    wrong_build
        .builds
        .get_mut(&Side::Ours)
        .unwrap()
        .executable_sha256 = "0".repeat(64);
    assert!(admit(&wrong_build, &plan, &sandbox.0).is_err());
    for variant in variants {
        assert!(admit(&manifest, &variant, &sandbox.0).is_err());
    }
    fs::create_dir(&plan.jobs[0].receipt_directory).unwrap();
    assert!(admit(&manifest, &plan, &sandbox.0).is_err());
}

#[test]
fn clock_lead_environment_must_match_the_manifest_for_ours_only() {
    const KEY: &str = "MESH_SPECIALIZE_BENCH_CLOCK_LEAD_US";
    let sandbox = Sandbox::new();
    let (mut manifest, mut plan) = fixture(&sandbox.0);
    let ours = plan.jobs.iter().position(|j| j.side == Side::Ours).unwrap();
    let ninfer = plan
        .jobs
        .iter()
        .position(|j| j.side == Side::Ninfer)
        .unwrap();
    let mut stray = plan.clone();
    stray.jobs[ours].env = vec![(KEY.into(), "2000".into())];
    assert!(admit(&manifest, &stray, &sandbox.0).is_err());
    manifest.clock_lead_us = 2_000;
    assert!(admit(&manifest, &plan, &sandbox.0).is_err());
    for job in plan.jobs.iter_mut().filter(|j| j.side == Side::Ours) {
        job.env = vec![(KEY.into(), "2000".into())];
    }
    assert!(admit(&manifest, &plan, &sandbox.0).is_ok());
    let mut wrong = plan.clone();
    wrong.jobs[ours].env = vec![(KEY.into(), "1999".into())];
    assert!(admit(&manifest, &wrong, &sandbox.0).is_err());
    let mut ninfer_env = plan.clone();
    ninfer_env.jobs[ninfer].env = vec![(KEY.into(), "2000".into())];
    assert!(admit(&manifest, &ninfer_env, &sandbox.0).is_err());
}

#[test]
fn ours_jobs_carry_exactly_the_manifest_opt_ins_and_ninfer_none() {
    let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
    let triple = pair("MESH_SPECIALIZE_FP8_PREFILL_TRIPLE", "on");
    let bounds = pair("MESH_SPECIALIZE_FP8_PREFILL_BOUNDS", "on");
    let harness = pair("MESH_SPECIALIZE_KV_DTYPE", "bf16");
    let sandbox = Sandbox::new();
    let (mut manifest, mut plan) = fixture(&sandbox.0);
    let ours = plan.jobs.iter().position(|j| j.side == Side::Ours).unwrap();
    let ninfer = plan
        .jobs
        .iter()
        .position(|j| j.side == Side::Ninfer)
        .unwrap();
    let mut stray = plan.clone();
    stray.jobs[ours].env = vec![triple.clone()];
    assert!(admit(&manifest, &stray, &sandbox.0).is_err());
    manifest.ours_opt_in_env = vec![triple.clone(), bounds.clone()];
    assert!(admit(&manifest, &plan, &sandbox.0).is_err());
    for job in plan.jobs.iter_mut().filter(|j| j.side == Side::Ours) {
        job.env = vec![harness.clone(), bounds.clone(), triple.clone()];
    }
    assert!(admit(&manifest, &plan, &sandbox.0).is_ok());
    let mut missing = plan.clone();
    missing.jobs[ours].env = vec![harness.clone(), triple.clone()];
    assert!(admit(&manifest, &missing, &sandbox.0).is_err());
    let mut wrong = plan.clone();
    wrong.jobs[ours].env = vec![harness.clone(), triple.clone(), pair(&bounds.0, "off")];
    assert!(admit(&manifest, &wrong, &sandbox.0).is_err());
    let mut extra = plan.clone();
    extra.jobs[ours]
        .env
        .push(pair("MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED", "on"));
    assert!(admit(&manifest, &extra, &sandbox.0).is_err());
    let mut ninfer_env = plan.clone();
    ninfer_env.jobs[ninfer].env = vec![triple];
    assert!(admit(&manifest, &ninfer_env, &sandbox.0).is_err());
}

#[test]
fn plan_parser_requires_schema_positions_and_known_fields() {
    let sandbox = Sandbox::new();
    let (_, plan) = fixture(&sandbox.0);
    let mut value = serde_json::to_value(&plan).unwrap();
    value["jobs"][0]
        .as_object_mut()
        .unwrap()
        .remove("pair_position");
    assert!(serde_json::from_value::<Plan>(value).is_err());
    let mut value = serde_json::to_value(&plan).unwrap();
    value["shell"] = true.into();
    assert!(serde_json::from_value::<Plan>(value).is_err());
}
