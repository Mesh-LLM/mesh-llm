use super::{collect, model::*, statistics, token_sha256, validate};
use std::collections::BTreeMap;

fn hash() -> String {
    "a".repeat(64)
}

fn build() -> BuildIdentity {
    BuildIdentity {
        source_revision: "source".into(),
        source_tree_sha256: hash(),
        build_receipt_sha256: hash(),
        executable_sha256: hash(),
        ptx_sha256: hash(),
        model_sha256: "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82".into(),
        tokenizer_sha256: hash(),
        gpu_uuid: "gpu".into(),
        driver: "driver".into(),
    }
}

fn reference_build() -> BuildIdentity {
    BuildIdentity {
        source_revision: "2c94555b8a74c3feff25df8a50b767c22961e559".into(),
        ..build()
    }
}

fn resolved(profile: Profile) -> Resolved {
    let (kv, depth) = match profile {
        Profile::Bf16Off => ("bf16", 0),
        Profile::Bf16Mtp1 => ("bf16", 1),
        Profile::Bf16Mtp4 => ("bf16", 4),
        Profile::Fp8Off => ("fp8", 0),
        Profile::Fp8Mtp1 => ("fp8", 1),
        Profile::Fp8Mtp4 | Profile::Fastest => ("fp8", 4),
    };
    Resolved {
        capacity: 40960,
        kv: kv.into(),
        mtp_depth: depth,
        head: if depth == 0 { "full" } else { "optimized" }.into(),
        head_domain_sha256: hash(),
        sampling: "greedy-temperature0-penalties0-seed0".into(),
        stop_policy: "fixed-output-ignore-eos".into(),
        thinking: false,
        bos_policy: "raw-ids-no-transform".into(),
        graph: "auto".into(),
        chunk_rows: 2048,
        completion_policy: "synchronous-public-call-return".into(),
        timing_contract: TIMING.into(),
        allow_prefix_identity: false,
        allocation_reuse: true,
        startup_warmup: "explicit".into(),
    }
}

fn quality_key(
    kind: QualityKind,
    kv: &str,
    context: usize,
    stride: usize,
    domain: &str,
) -> QualityKey {
    QualityKey {
        kind,
        stack: "frozen".into(),
        kv: kv.into(),
        context,
        stride,
        domain: domain.into(),
        mode: "decode".into(),
        case: "case".into(),
    }
}

pub(super) fn fixture() -> (Manifest, Vec<QualityRow>) {
    let cells = Profile::ALL
        .into_iter()
        .flat_map(|profile| {
            [106, 512, 2048, 8192, 32767].map(move |input_tokens| {
                let tokens = vec![7; input_tokens];
                Cell {
                    key: ScenarioKey {
                        profile,
                        input_tokens,
                    },
                    prompt_sha256: token_sha256(&tokens),
                    prompt_token_ids: tokens,
                    output_tokens: 256,
                    resolved: resolved(profile),
                }
            })
        })
        .collect();
    let mut rows = Vec::new();
    for kv in ["bf16", "fp8"] {
        for (context, stride) in [(512, 256), (4096, 2048), (8192, 4096)] {
            for domain in ["overall", "a", "b", "c", "d"] {
                rows.push(row(
                    quality_key(QualityKind::Nll, kv, context, stride, domain),
                    QualityEvidence::Nll {
                        control: 2.0,
                        candidate: 2.0,
                        reference: 2.0,
                        tail_loss_fraction: 0.0,
                        overall: domain == "overall",
                        logits_sha256: hash(),
                        repeated_logits_sha256: hash(),
                        targets: if domain == "overall" { 49_148 } else { 12_287 },
                    },
                ));
            }
        }
    }
    for (kind, evidence) in [
        (
            QualityKind::Generation,
            QualityEvidence::Generation {
                token_ids: vec![1; 256],
                control_token_ids: vec![1; 256],
                mtp: true,
                runaway_special_tokens: false,
                novel_repeated_eightgram: false,
            },
        ),
        (
            QualityKind::Task,
            QualityEvidence::Task {
                control_correct: true,
                candidate_correct: true,
                reference_correct: true,
            },
        ),
        (
            QualityKind::Operator,
            QualityEvidence::Operator {
                within_bound: true,
                guards_intact: true,
            },
        ),
        (
            QualityKind::State,
            QualityEvidence::State {
                equal: true,
                boundaries_expected: 2,
                boundaries_observed: 2,
            },
        ),
        (
            QualityKind::Memcheck,
            QualityEvidence::Sanitizer {
                errors: 0,
                completion_summary: true,
            },
        ),
        (
            QualityKind::Synccheck,
            QualityEvidence::Sanitizer {
                errors: 0,
                completion_summary: true,
            },
        ),
        (
            QualityKind::Racecheck,
            QualityEvidence::Sanitizer {
                errors: 0,
                completion_summary: true,
            },
        ),
    ] {
        rows.push(row(quality_key(kind, "bf16", 0, 0, "case"), evidence));
    }
    for (index, row) in rows.iter_mut().enumerate() {
        row.receipt_id = format!("quality-{index}");
    }
    let manifest = Manifest {
        schema: SCHEMA.into(),
        claim: Claim::FinalEngineParity,
        speculative_identity: SpeculativeIdentity::Exact,
        statistical_contract: statistics::CONTRACT.into(),
        stats_source_sha256: super::validate::statistics_source_hash(),
        pairs: 7,
        cells,
        builds: BTreeMap::from([(Side::Ours, build()), (Side::Ninfer, reference_build())]),
        required_quality: rows.iter().map(|r| r.key.clone()).collect(),
        clock_lead_us: 0,
        ours_opt_in_env: Vec::new(),
    };
    (manifest, rows)
}

fn row(key: QualityKey, evidence: QualityEvidence) -> QualityRow {
    QualityRow {
        schema: SCHEMA.into(),
        key,
        evidence,
        receipt_id: String::new(),
        source_sha256: hash(),
        raw_output_sha256: Some(hash()),
        completed: true,
        exit_code: Some(0),
        dispatch_count: 1,
        opt_in_env: Vec::new(),
    }
}

pub(super) fn sample(cell: &Cell, side: Side, pair: usize) -> Sample {
    let id = format!(
        "{:?}-{}-{side:?}-{pair}",
        cell.key.profile, cell.key.input_tokens
    );
    let warmup = RequestReceipt {
        schema: SCHEMA.into(),
        receipt_id: format!("{id}-wr"),
        process_id: id.clone(),
        cell: cell.key.clone(),
        side,
        pair,
        pair_position: u8::from(
            side != if pair.is_multiple_of(2) {
                Side::Ours
            } else {
                Side::Ninfer
            },
        ),
        role: Role::Warmup,
        request_id: format!("{id}-w"),
        result_request_id: format!("{id}-w"),
        warmup_request_id: None,
        build: match side {
            Side::Ours => build(),
            Side::Ninfer => reference_build(),
        },
        resolved: cell.resolved.clone(),
        prompt_token_ids: cell.prompt_token_ids.clone(),
        prompt_sha256: cell.prompt_sha256.clone(),
        prepared_prompt_count: cell.key.input_tokens,
        generated_token_ids: vec![
            1;
            match cell.resolved.mtp_depth {
                0 => 2,
                1 => 3,
                _ => 6,
            }
        ],
        actual_output_count: match cell.resolved.mtp_depth {
            0 => 2,
            1 => 3,
            _ => 6,
        },
        finish_reason: "length".into(),
        reused_prompt_tokens: 0,
        request_enter_ns: 0,
        result_return_ns: 10,
        request_wall_ns: 10.0,
        attribution_metrics: ["target_prefill_ms", "decode_tok_s", "full_request_ms"]
            .map(|name| (name.into(), Some(1.0)))
            .into(),
        peak_memory_bytes: Some(100.0),
        peak_memory_method: "actual-device-high-water".into(),
        exit_code: Some(0),
        completed: true,
    };
    let mut measured = warmup.clone();
    measured.receipt_id = format!("{id}-mr");
    measured.request_id = format!("{id}-m");
    measured.result_request_id = measured.request_id.clone();
    measured.warmup_request_id = Some(warmup.request_id.clone());
    measured.role = Role::Measured;
    measured.request_enter_ns = 20;
    measured.result_return_ns = 30;
    measured.generated_token_ids = vec![1; cell.output_tokens];
    measured.actual_output_count = cell.output_tokens;
    Sample {
        measured,
        warmup,
        ordinary_target_receipt_id: Some(format!(
            "{:?}-{}-Ours-{pair}-mr",
            if cell.resolved.kv == "bf16" {
                Profile::Bf16Off
            } else {
                Profile::Fp8Off
            },
            cell.key.input_tokens
        )),
        ordinary_target_token_ids: Some(vec![1; cell.output_tokens]),
        ordinary_target_identity: Some(IdentityComparison {
            matches: true,
            first_divergence_index: None,
        }),
    }
}

#[test]
fn complete_evidence_passes_with_certified_statistics() {
    let (manifest, rows) = fixture();
    let samples: Vec<_> = manifest
        .cells
        .iter()
        .flat_map(|c| {
            (0..7).flat_map(move |p| [Side::Ours, Side::Ninfer].map(move |s| sample(c, s, p)))
        })
        .collect();
    let report = validate(&manifest, &samples, &rows).unwrap();
    assert_eq!(report.verdict, Verdict::Pass);
    assert!(report.failures.is_empty());
    assert_eq!(report.metrics.len(), 175);
    assert!(report.incomplete.is_empty());
    assert!(report.statistics_verified);
}

#[test]
fn missing_samples_and_quality_are_incomplete() {
    let (manifest, _) = fixture();
    let report = validate(&manifest, &[], &[]).unwrap();
    assert_eq!(report.verdict, Verdict::Incomplete);
    assert!(report.failures.is_empty());
}

#[test]
fn missing_or_slower_prefill_decode_and_full_request_cannot_pass() {
    let (manifest, rows) = fixture();
    let baseline: Vec<_> = manifest
        .cells
        .iter()
        .flat_map(|c| {
            (0..7).flat_map(move |p| [Side::Ours, Side::Ninfer].map(move |s| sample(c, s, p)))
        })
        .collect();
    for name in ["target_prefill_ms", "decode_tok_s", "full_request_ms"] {
        let mut missing = baseline.clone();
        missing[0].measured.attribution_metrics.remove(name);
        assert_ne!(
            validate(&manifest, &missing, &rows).unwrap().verdict,
            Verdict::Pass
        );
        let mut slower = baseline.clone();
        for sample in &mut slower {
            if sample.measured.side == Side::Ours {
                sample.measured.attribution_metrics.insert(
                    name.into(),
                    Some(if name == "decode_tok_s" { 0.8 } else { 1.2 }),
                );
            }
        }
        assert_eq!(
            validate(&manifest, &slower, &rows).unwrap().verdict,
            Verdict::Fail
        );
    }
}

#[test]
fn duplicate_and_missing_manifest_cells_are_invalid() {
    let (mut manifest, _) = fixture();
    manifest.cells[1] = manifest.cells[0].clone();
    assert!(super::validate::manifest(&manifest).is_err());
}

#[test]
fn historical_schema_and_unknown_fields_are_rejected() {
    let (manifest, _) = fixture();
    let mut value = serde_json::to_value(manifest).unwrap();
    value["schema"] = "matched-semantic-gate-v1".into();
    let parsed = serde_json::from_value::<Manifest>(value.clone()).unwrap();
    assert!(super::validate::manifest(&parsed).is_err());
    value["forged_ci"] = 1.0.into();
    assert!(serde_json::from_value::<Manifest>(value).is_err());
}

#[test]
fn receipt_contract_mutations_fail_closed() {
    let (manifest, _) = fixture();
    let cell = &manifest.cells[0];
    let original = sample(cell, Side::Ours, 0);
    for mutation in 0..10 {
        let mut value = original.clone();
        match mutation {
            0 => value.measured.prompt_token_ids[0] = 8,
            1 => value.measured.role = Role::Warmup,
            2 => value.measured.result_request_id = "wrong".into(),
            3 => value.measured.resolved.capacity = 1,
            4 => value.measured.request_wall_ns = f64::NAN,
            5 => value.measured.result_return_ns = 19,
            6 => value
                .measured
                .generated_token_ids
                .pop()
                .map(|_| ())
                .unwrap(),
            7 => value.measured.build.executable_sha256 = "b".repeat(64),
            8 => value.measured.resolved.thinking = true,
            _ => value.measured.warmup_request_id = Some("wrong".into()),
        }
        assert!(collect::validate_sample(&value, cell, &manifest).is_err());
    }
    assert!(collect::validate_sample(&original, cell, &manifest).is_ok());
}

#[test]
fn fixed_engine_order_and_missing_position_cannot_qualify_alternating_pairs() {
    let (manifest, _) = fixture();
    let cell = &manifest.cells[0];
    for pair in 0..7 {
        for side in [Side::Ours, Side::Ninfer] {
            let original = sample(cell, side, pair);
            assert!(collect::validate_sample(&original, cell, &manifest).is_ok());
            let mut wrong = original.clone();
            wrong.measured.pair_position ^= 1;
            assert!(collect::validate_sample(&wrong, cell, &manifest).is_err());
            let mut wrong_warmup = original.clone();
            wrong_warmup.warmup.pair_position ^= 1;
            assert!(collect::validate_sample(&wrong_warmup, cell, &manifest).is_err());
            let mut missing = serde_json::to_value(&original.measured).unwrap();
            missing.as_object_mut().unwrap().remove("pair_position");
            assert!(serde_json::from_value::<RequestReceipt>(missing).is_err());
        }
    }
}

#[test]
fn duplicate_samples_and_quality_rows_are_invalid() {
    let (manifest, rows) = fixture();
    let sample = sample(&manifest.cells[0], Side::Ours, 0);
    assert!(validate(&manifest, &[sample.clone(), sample], &rows).is_err());
    let mut duplicate = rows.clone();
    duplicate.push(rows[0].clone());
    assert!(validate(&manifest, &[], &duplicate).is_err());
}

#[test]
fn incomplete_sanitizer_is_not_pass() {
    let (manifest, mut rows) = fixture();
    let sanitizer = rows
        .iter_mut()
        .find(|r| r.key.kind == QualityKind::Racecheck)
        .unwrap();
    sanitizer.evidence = QualityEvidence::Sanitizer {
        errors: 0,
        completion_summary: false,
    };
    let report = validate(&manifest, &[], &rows).unwrap();
    assert_eq!(report.verdict, Verdict::Incomplete);
    assert!(report.failures.is_empty());
}

#[test]
fn overall_nll_above_one_tenth_percent_fails_even_when_reference_is_worse() {
    let (manifest, mut rows) = fixture();
    let overall = rows
        .iter_mut()
        .find(|row| {
            row.key.kind == QualityKind::Nll
                && row.key.domain == "overall"
                && row.key.kv == "fp8"
                && row.key.context == 4096
        })
        .unwrap();
    if let QualityEvidence::Nll {
        control,
        candidate,
        reference,
        ..
    } = &mut overall.evidence
    {
        *control = 2.0;
        *candidate = 2.004;
        *reference = 2.01;
    } else {
        panic!("fixture is not NLL");
    }
    let report = validate(&manifest, &[], &rows).unwrap();
    assert_eq!(report.verdict, Verdict::Fail);
    assert!(
        report
            .failures
            .iter()
            .any(|failure| failure.contains("quality threshold failed"))
    );
}

#[test]
fn hand_numeric_cases_keep_point_and_uncertainty_separate() {
    assert_eq!(statistics::median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    assert_eq!(
        statistics::verdict(1.01, [0.99, 1.02], [0.98, 1.03]),
        Verdict::Incomplete
    );
    assert_eq!(
        statistics::verdict(1.01, [1.001, 1.02], [1.002, 1.03]),
        Verdict::Fail
    );
    assert_eq!(
        statistics::verdict(1.0, [1.0, 1.0], [1.0, 1.0]),
        Verdict::Pass
    );
    let (boot, t) = statistics::intervals(&[1.0; 7], &mut statistics::PythonRandom::new(1393));
    assert_eq!(boot, [1.0; 2]);
    assert_eq!(t, [1.0; 2]);
}

#[test]
fn mt19937_matches_known_cpython_seed_zero_stream() {
    let mut rng = statistics::PythonRandom::new(0);
    assert_eq!(rng.random(), 0.8444218515250481);
    assert_eq!(rng.random(), 0.7579544029403025);
    assert_eq!(rng.random(), 0.420571580830845);
}

fn bounded_fixture(claim: Claim) -> Manifest {
    let (mut manifest, _) = fixture();
    manifest.claim = claim;
    manifest.required_quality.clear();
    manifest.cells.retain(|cell| match claim {
        Claim::PhaseBEvidenceOnly => {
            [
                Profile::Bf16Off,
                Profile::Bf16Mtp4,
                Profile::Fp8Off,
                Profile::Fp8Mtp4,
            ]
            .contains(&cell.key.profile)
                && [106, 8192].contains(&cell.key.input_tokens)
        }
        Claim::DiagnosticEvidenceOnly => {
            cell.key.profile == Profile::Fp8Mtp4 && [8192, 32767].contains(&cell.key.input_tokens)
        }
        Claim::FinalEngineParity => true,
    });
    manifest.pairs = if claim == Claim::PhaseBEvidenceOnly {
        1
    } else {
        2
    };
    for cell in &mut manifest.cells {
        cell.output_tokens = if claim == Claim::PhaseBEvidenceOnly {
            16
        } else {
            256
        };
    }
    manifest
}

#[test]
fn exact_bounded_contracts_admit_evidence_but_never_final_pass() {
    for claim in [Claim::PhaseBEvidenceOnly, Claim::DiagnosticEvidenceOnly] {
        let manifest = bounded_fixture(claim);
        let samples: Vec<_> = manifest
            .cells
            .iter()
            .flat_map(|cell| {
                (0..manifest.pairs).flat_map(move |pair| {
                    [Side::Ours, Side::Ninfer].map(move |side| sample(cell, side, pair))
                })
            })
            .collect();
        let report = validate(&manifest, &samples, &[]).unwrap();
        assert_eq!(report.verdict, Verdict::Incomplete);
        assert!(report.failures.is_empty());
        let mut missing = manifest.clone();
        missing.cells.pop();
        assert!(super::validate::manifest(&missing).is_err());
        let mut promoted = manifest.clone();
        promoted.claim = Claim::FinalEngineParity;
        assert!(super::validate::manifest(&promoted).is_err());
        let mut wrong_budget = manifest.clone();
        wrong_budget.cells[0].output_tokens += 1;
        assert!(super::validate::manifest(&wrong_budget).is_err());
        let mut wrong_pairs = manifest.clone();
        wrong_pairs.pairs += 1;
        assert!(super::validate::manifest(&wrong_pairs).is_err());
        assert_eq!(
            manifest.cells.len(),
            if claim == Claim::PhaseBEvidenceOnly {
                8
            } else {
                2
            }
        );
    }
}

#[test]
fn single_pair_phase_b_reports_measured_regression() {
    let manifest = bounded_fixture(Claim::PhaseBEvidenceOnly);
    let mut measured = sample(&manifest.cells[0], Side::Ours, 0);
    measured.measured.request_wall_ns = 11.0;
    measured.measured.result_return_ns = 31;
    let reference = sample(&manifest.cells[0], Side::Ninfer, 0);
    let report = validate(&manifest, &[measured, reference], &[]).unwrap();
    assert_eq!(report.verdict, Verdict::Fail);
}

#[test]
fn cpython_seed_1393_stream_crosses_twist_boundaries() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("python-reference.json")).unwrap();
    let mut rng = statistics::PythonRandom::new(1393);
    let positions = [0, 1, 310, 311, 312, 623, 624, 629];
    let mut found = Vec::new();
    for index in 0..630 {
        let value = rng.random();
        if positions.contains(&index) {
            found.push(value);
        }
    }
    assert_eq!(serde_json::to_value(found).unwrap(), reference["random"]);
    let mut rng = statistics::PythonRandom::new(1393);
    let positions = [0, 1, 622, 623, 624, 1247, 1248, 1249];
    let mut found = Vec::new();
    for index in 0..1250 {
        let value = rng.getrandbits(32);
        if positions.contains(&index) {
            found.push(value);
        }
    }
    assert_eq!(serde_json::to_value(found).unwrap(), reference["words"]);
}

#[test]
fn choices_indices_match_independent_cpython_reference() {
    let mut rng = statistics::PythonRandom::new(1393);
    let indices: Vec<_> = (0..14).map(|_| (rng.random() * 7.0) as usize).collect();
    assert_eq!(indices, [2, 2, 2, 0, 1, 0, 2, 4, 5, 2, 1, 0, 3, 0]);
}

#[test]
fn all_archived_metrics_consume_the_registered_stream() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("python-reference.json")).unwrap();
    let mut rng = statistics::PythonRandom::new(1393);
    let mut step = 0;
    for cell in reference["traversal"]["cells"].as_array().unwrap() {
        for (index, (name, _)) in statistics::METRICS.into_iter().enumerate() {
            let ratios: Vec<_> = (0..7)
                .map(|pair| 0.91 + pair as f64 * 0.02 + index as f64 * 0.001)
                .collect();
            let (boot, _) = statistics::intervals(&ratios, &mut rng);
            assert_eq!(name, cell["metrics"][index]["metric"].as_str().unwrap());
            assert_eq!(
                serde_json::to_value(boot).unwrap(),
                cell["metrics"][index]["boot_ci"]
            );
            assert_eq!(
                rng.clone().random(),
                reference["traversal_next_random"][step].as_f64().unwrap()
            );
            step += 1;
        }
    }
}

#[test]
fn independent_numeric_and_threshold_neighbors_remain_distinct() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("python-reference.json")).unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let ratios: Vec<_> = case["ratios"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let (boot, t) = statistics::intervals(&ratios, &mut statistics::PythonRandom::new(1393));
        assert_eq!(serde_json::to_value(boot).unwrap(), case["boot"]);
        for (actual, expected) in t.iter().zip(case["t"].as_array().unwrap()) {
            assert_eq!(actual.to_bits(), expected.as_f64().unwrap().to_bits());
        }
    }
    for row in reference["thresholds"].as_array().unwrap() {
        let expected = if row["verdict"] == "PASS" {
            Verdict::Pass
        } else {
            Verdict::Incomplete
        };
        assert_eq!(
            statistics::verdict(1.0, [0.99, row["high"].as_f64().unwrap()], [0.99, 1.0]),
            expected
        );
    }
}

#[test]
fn exact_reductions_match_independent_python_input_bits() {
    // Given independently generated CPython reductions, without decimal parsing.
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("python-reference.json")).unwrap();
    for row in reference["numeric"]["reductions"].as_array().unwrap() {
        let values: Vec<_> = row["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| f64::from_bits(fixture_bits(value)))
            .collect();
        // When reducing the exact same binary64 values.
        let actual = [
            statistics::numeric::fsum(&values),
            statistics::numeric::fmean(&values),
            statistics::numeric::stdev(&values),
        ];
        // Then every result must match bit for bit, including signed zero.
        for (value, name) in actual.into_iter().zip(["fsum", "fmean", "stdev"]) {
            assert_eq!(
                value.to_bits(),
                fixture_bits(&row[name]),
                "{name}: {values:?}"
            );
        }
    }
}

#[test]
fn exact_fraction_roots_resolve_midpoint_ties_and_extremes() {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    // Given fractions surrounding normal and subnormal squared midpoints.
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("python-reference.json")).unwrap();
    for row in reference["numeric"]["roots"].as_array().unwrap() {
        let numerator = row["numerator"]
            .as_str()
            .unwrap()
            .parse::<BigInt>()
            .unwrap();
        let denominator = row["denominator"]
            .as_str()
            .unwrap()
            .parse::<BigInt>()
            .unwrap();
        // When rounding the exact root, not a rounded binary64 variance.
        let actual = statistics::numeric::sqrt_fraction(&BigRational::new(numerator, denominator));
        // Then ties and their immediate rational neighbors match CPython.
        assert_eq!(actual.to_bits(), fixture_bits(&row["sqrt"]));
    }
}

#[test]
fn platform_transcendentals_match_independent_python_bits() {
    // Given representative logs and exponentials, including range boundaries.
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("python-reference.json")).unwrap();
    for operation in ["log", "exp"] {
        for row in reference["numeric"][operation].as_array().unwrap() {
            let input = f64::from_bits(fixture_bits(&row["input"]));
            // When executing the platform operation used by intervals.
            let actual = if operation == "log" {
                input.ln()
            } else {
                input.exp()
            };
            // Then platform disagreement stays visible, never tolerance-masked.
            assert_eq!(
                actual.to_bits(),
                fixture_bits(&row["output"]),
                "{operation}({input})"
            );
        }
    }
}

fn fixture_bits(value: &serde_json::Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
}

#[test]
fn manifest_clock_lead_is_optional_and_bounded() {
    let (manifest, _) = fixture();
    let mut value = serde_json::to_value(&manifest).unwrap();
    assert!(value.get("clock_lead_us").is_none());
    let parsed: Manifest = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(parsed.expected_clock_lead_us(), None);
    super::validate::manifest(&parsed).unwrap();
    value["clock_lead_us"] = 2_000.into();
    let parsed: Manifest = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(parsed.expected_clock_lead_us(), Some(2_000));
    super::validate::manifest(&parsed).unwrap();
    value["clock_lead_us"] = 20_001.into();
    let parsed: Manifest = serde_json::from_value(value).unwrap();
    assert!(super::validate::manifest(&parsed).is_err());
}

fn opt_ins() -> Vec<(String, String)> {
    [
        ("MESH_SPECIALIZE_FP8_PREFILL_TRIPLE", "on"),
        ("MESH_SPECIALIZE_FP8_PREFILL_BOUNDS", "on"),
    ]
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .to_vec()
}

#[test]
fn manifest_opt_ins_are_optional_distinct_and_never_harness_keys() {
    let (manifest, _) = fixture();
    let mut value = serde_json::to_value(&manifest).unwrap();
    assert!(value.get("ours_opt_in_env").is_none());
    let parsed: Manifest = serde_json::from_value(value.clone()).unwrap();
    assert!(parsed.ours_opt_in_env.is_empty());
    super::validate::manifest(&parsed).unwrap();
    value["ours_opt_in_env"] = serde_json::json!(opt_ins());
    let parsed: Manifest = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(parsed.ours_opt_in_env, opt_ins());
    super::validate::manifest(&parsed).unwrap();
    for bad in [
        serde_json::json!([
            ["MESH_SPECIALIZE_FP8_PREFILL_TRIPLE", "on"],
            ["MESH_SPECIALIZE_FP8_PREFILL_TRIPLE", "off"]
        ]),
        serde_json::json!([["MESH_SPECIALIZE_KV_DTYPE", "fp8"]]),
        serde_json::json!([["MESH_SPECIALIZE_BENCH_CLOCK_LEAD_US", "2000"]]),
        serde_json::json!([["CUDA_VISIBLE_DEVICES", "0"]]),
        serde_json::json!([["MESH_SPECIALIZE_", "on"]]),
        serde_json::json!([["MESH_SPECIALIZE_FP8_PREFILL_TRIPLE", ""]]),
    ] {
        value["ours_opt_in_env"] = bad;
        let parsed: Manifest = serde_json::from_value(value.clone()).unwrap();
        assert!(super::validate::manifest(&parsed).is_err());
    }
}

#[test]
fn quality_rows_must_state_exactly_the_manifest_opt_ins() {
    let (mut manifest, mut rows) = fixture();
    let failures = |manifest: &Manifest, rows: &[QualityRow]| {
        let mut report = GateReport {
            schema: SCHEMA.into(),
            claim: manifest.claim,
            speculative_identity: None,
            speculative_identity_comparisons: Vec::new(),
            verdict: Verdict::Incomplete,
            statistics_verified: false,
            incomplete: Vec::new(),
            failures: Vec::new(),
            metrics: Vec::new(),
        };
        super::quality::validate(rows, manifest, &mut report).is_err()
    };
    assert!(!failures(&manifest, &rows));
    manifest.ours_opt_in_env = opt_ins();
    assert!(failures(&manifest, &rows));
    for row in &mut rows {
        row.opt_in_env = opt_ins();
        row.opt_in_env.reverse();
    }
    assert!(!failures(&manifest, &rows));
    rows[0].opt_in_env.pop();
    assert!(failures(&manifest, &rows));
    rows[0].opt_in_env = opt_ins();
    rows[0].opt_in_env.push(opt_ins()[0].clone());
    assert!(failures(&manifest, &rows));
}

#[test]
fn cell_names_use_historical_lexicographic_not_numeric_order() {
    let mut keys: Vec<_> = [8192, 512, 32767, 2048, 106]
        .map(|input_tokens| ScenarioKey {
            profile: Profile::Bf16Off,
            input_tokens,
        })
        .into();
    keys.sort_by_key(statistics::cell_name);
    assert_eq!(
        keys.iter().map(|key| key.input_tokens).collect::<Vec<_>>(),
        [106, 2048, 32767, 512, 8192]
    );
}

#[test]
fn gate_orders_attribution_cells_and_metrics_like_archived_analyze() {
    let (manifest, _) = fixture();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("python-reference.json")).unwrap();
    let mut samples = Vec::new();
    for input_tokens in [8192, 106] {
        let cell = manifest
            .cells
            .iter()
            .find(|c| c.key.profile == Profile::Bf16Off && c.key.input_tokens == input_tokens)
            .unwrap();
        for pair in 0..7 {
            for side in [Side::Ours, Side::Ninfer] {
                let mut value = sample(cell, side, pair);
                value.measured.attribution_metrics = statistics::METRICS
                    .iter()
                    .enumerate()
                    .map(|(index, (name, _))| {
                        (
                            (*name).into(),
                            Some(if side == Side::Ours {
                                0.91 + pair as f64 * 0.02 + index as f64 * 0.001
                            } else {
                                1.0
                            }),
                        )
                    })
                    .collect();
                samples.push(value);
            }
        }
    }
    let report = validate(&manifest, &samples, &[]).unwrap();
    let actual: Vec<_> = report
        .metrics
        .iter()
        .filter(|metric| {
            statistics::METRICS
                .iter()
                .any(|(name, _)| *name == metric.metric)
        })
        .collect();
    assert_eq!(actual.len(), 24);
    for (cell_index, cell) in reference["traversal"]["cells"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        for (index, row) in cell["metrics"].as_array().unwrap().iter().enumerate() {
            let metric = actual[cell_index * 12 + index];
            assert_eq!(
                statistics::cell_name(&metric.cell),
                cell["cell"].as_str().unwrap()
            );
            assert_eq!(metric.metric, row["metric"].as_str().unwrap());
            let expected: Vec<_> = row["boot_ci"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let expected = if metric.metric == "decode_tok_s" {
                [1.0 / expected[1], 1.0 / expected[0]]
            } else {
                [expected[0], expected[1]]
            };
            assert_eq!(metric.bootstrap_ci, expected);
        }
    }
}
