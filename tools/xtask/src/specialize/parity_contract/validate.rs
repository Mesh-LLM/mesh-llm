use super::{collect, is_hash, model::*, quality, require, statistics, token_sha256};
use crate::command::DynResult;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub fn manifest(manifest: &Manifest) -> DynResult<()> {
    require(manifest.schema == SCHEMA, "unsupported manifest schema")?;
    require(
        manifest.statistical_contract == statistics::CONTRACT
            && manifest.stats_source_sha256 == statistics_source_hash(),
        "wrong/unbound statistical contract",
    )?;
    let (profiles, lengths, pairs, outputs): (&[Profile], &[usize], usize, usize) =
        match manifest.claim {
            Claim::FinalEngineParity => (&Profile::ALL, &[106, 512, 2048, 8192, 32767], 7, 256),
            Claim::PhaseBEvidenceOnly => (
                &[
                    Profile::Bf16Off,
                    Profile::Bf16Mtp4,
                    Profile::Fp8Off,
                    Profile::Fp8Mtp4,
                ],
                &[106, 8192],
                1,
                16,
            ),
            Claim::DiagnosticEvidenceOnly => (&[Profile::Fp8Mtp4], &[8192, 32767], 2, 256),
        };
    require(manifest.pairs == pairs, "wrong pair count for claim")?;
    require(
        manifest.clock_lead_us <= 20_000,
        "manifest clock_lead_us must be in 0..=20000 microseconds",
    )?;
    opt_in_env(&manifest.ours_opt_in_env)?;
    require(
        manifest.builds.len() == 2
            && manifest.builds.contains_key(&Side::Ours)
            && manifest.builds.contains_key(&Side::Ninfer),
        "missing engine build",
    )?;
    if manifest.claim == Claim::FinalEngineParity {
        require(
            manifest.builds[&Side::Ninfer].source_revision
                == "2c94555b8a74c3feff25df8a50b767c22961e559"
                && manifest.builds.values().all(|build| {
                    build.model_sha256
                        == "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82"
                }),
            "final parity requires the pinned NInfer revision and Qwen artifact",
        )?;
    }
    for build in manifest.builds.values() {
        require(
            !build.source_revision.is_empty()
                && !build.gpu_uuid.is_empty()
                && !build.driver.is_empty(),
            "missing source/device identity",
        )?;
        require(
            [
                &build.source_tree_sha256,
                &build.build_receipt_sha256,
                &build.executable_sha256,
                &build.ptx_sha256,
                &build.model_sha256,
                &build.tokenizer_sha256,
            ]
            .iter()
            .all(|h| is_hash(h)),
            "missing/invalid build hash",
        )?;
    }
    let builds: Vec<_> = manifest.builds.values().collect();
    require(
        builds[0].model_sha256 == builds[1].model_sha256
            && builds[0].tokenizer_sha256 == builds[1].tokenizer_sha256
            && builds[0].gpu_uuid == builds[1].gpu_uuid
            && builds[0].driver == builds[1].driver,
        "cross-engine model/tokenizer/device mismatch",
    )?;
    let expected: BTreeSet<_> = profiles
        .iter()
        .copied()
        .flat_map(|profile| {
            lengths
                .iter()
                .copied()
                .map(move |input_tokens| ScenarioKey {
                    profile,
                    input_tokens,
                })
        })
        .collect();
    let actual: BTreeSet<_> = manifest.cells.iter().map(|c| c.key.clone()).collect();
    require(
        actual.len() == manifest.cells.len() && actual == expected,
        "manifest must declare exact claim-specific matrix",
    )?;
    for cell in &manifest.cells {
        validate_cell(cell, outputs)?;
    }
    match manifest.claim {
        Claim::FinalEngineParity => quality::validate_required(&manifest.required_quality),
        Claim::PhaseBEvidenceOnly | Claim::DiagnosticEvidenceOnly => {
            let keys: BTreeSet<_> = manifest.required_quality.iter().collect();
            require(
                keys.len() == manifest.required_quality.len(),
                "duplicate bounded quality key",
            )
        }
    }
}

/// Declared opt-ins are distinct non-harness `MESH_SPECIALIZE_*` keys with literal values.
fn opt_in_env(pairs: &[(String, String)]) -> DynResult<()> {
    let mut keys = BTreeSet::new();
    for (key, value) in pairs {
        require(
            key.len() > "MESH_SPECIALIZE_".len()
                && key.starts_with("MESH_SPECIALIZE_")
                && key
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                && !HARNESS_ENV.contains(&key.as_str())
                && !value.is_empty()
                && !value.contains(['=', '\0'])
                && keys.insert(key),
            "ours_opt_in_env needs distinct non-harness MESH_SPECIALIZE_* keys with values",
        )?;
    }
    Ok(())
}

pub(super) fn statistics_source_hash() -> String {
    hex::encode(Sha256::digest(include_bytes!(
        "../../../../../crates/mesh-specialize/KNOWLEDGE/evidence/stage3-20261024/runner/stats.py"
    )))
}

fn validate_cell(cell: &Cell, outputs: usize) -> DynResult<()> {
    require(
        cell.prompt_token_ids.len() == cell.key.input_tokens
            && cell.output_tokens == outputs
            && cell.prompt_sha256 == token_sha256(&cell.prompt_token_ids),
        "invalid frozen input/output contract",
    )?;
    let r = &cell.resolved;
    require(
        r.capacity == 40960
            && r.timing_contract == TIMING
            && !r.allow_prefix_identity
            && r.sampling == "greedy-temperature0-penalties0-seed0"
            && r.stop_policy == "fixed-output-ignore-eos"
            && !r.thinking
            && r.bos_policy == "raw-ids-no-transform"
            && r.graph == "auto"
            && r.chunk_rows == 2048
            && r.completion_policy == "synchronous-public-call-return"
            && !r.startup_warmup.is_empty(),
        "wrong resolved timing/cache/sampling/capacity contract",
    )?;
    let (kv, depth) = match cell.key.profile {
        Profile::Bf16Off => ("bf16", 0),
        Profile::Bf16Mtp1 => ("bf16", 1),
        Profile::Bf16Mtp4 => ("bf16", 4),
        Profile::Fp8Off => ("fp8", 0),
        Profile::Fp8Mtp1 => ("fp8", 1),
        Profile::Fp8Mtp4 => ("fp8", 4),
        Profile::Fastest => (r.kv.as_str(), r.mtp_depth),
    };
    require(
        r.kv == kv
            && ["bf16", "fp8"].contains(&kv)
            && r.mtp_depth == depth
            && [0, 1, 4].contains(&depth),
        "profile KV/depth mismatch",
    )?;
    require(
        is_hash(&r.head_domain_sha256) && r.head == if depth == 0 { "full" } else { "optimized" },
        "missing/wrong matched head domain",
    )?;
    require(
        cell.key.profile != Profile::Fastest || matches!(depth, 1 | 4),
        "fastest requires matched optimized proposal heads",
    )?;
    Ok(())
}

pub fn validate(
    manifest: &Manifest,
    samples: &[Sample],
    quality_rows: &[QualityRow],
) -> DynResult<GateReport> {
    self::manifest(manifest)?;
    let mut report = GateReport {
        schema: SCHEMA.into(),
        claim: manifest.claim,
        speculative_identity: Some(manifest.speculative_identity),
        speculative_identity_comparisons: Vec::new(),
        verdict: Verdict::Incomplete,
        statistics_verified: statistics::VERIFIED,
        incomplete: Vec::new(),
        failures: Vec::new(),
        metrics: Vec::new(),
    };
    let indexed = index_samples(manifest, samples, &mut report)?;
    validate_target_joins(samples, manifest.speculative_identity, &mut report)?;
    quality::validate(quality_rows, manifest, &mut report)?;
    let mut rng = statistics::PythonRandom::new(1393);
    // New primary metrics must not perturb the registered attribution stream.
    let mut primary_rng = statistics::PythonRandom::new(1393);
    let mut cells: Vec<_> = manifest.cells.iter().collect();
    cells.sort_by_key(|c| statistics::cell_name(&c.key));
    for cell in cells {
        analyze_cell(
            cell,
            manifest.pairs,
            &indexed,
            &mut rng,
            &mut primary_rng,
            &mut report,
        )?;
    }
    if !statistics::VERIFIED {
        report
            .incomplete
            .push("Python RNG/bootstrap/log-t traversal compatibility fixtures unverified".into());
    }
    if manifest.claim != Claim::FinalEngineParity {
        report
            .incomplete
            .push("evidence-only claim cannot qualify final engine parity".into());
    }
    report.verdict = if !report.failures.is_empty() {
        Verdict::Fail
    } else if !report.incomplete.is_empty() {
        Verdict::Incomplete
    } else {
        Verdict::Pass
    };
    Ok(report)
}

type SampleIndex<'a> = BTreeMap<(ScenarioKey, usize, Side), &'a Sample>;

fn validate_target_joins(
    samples: &[Sample],
    identity: SpeculativeIdentity,
    report: &mut GateReport,
) -> DynResult<()> {
    for sample in samples
        .iter()
        .filter(|s| s.measured.side == Side::Ours && s.measured.resolved.mtp_depth > 0)
    {
        if sample.ordinary_target_token_ids.is_none() {
            report.incomplete.push(format!(
                "missing ordinary target IDs {}",
                sample.measured.receipt_id
            ));
        }
        let Some(id) = &sample.ordinary_target_receipt_id else {
            report.incomplete.push(format!(
                "missing ordinary target receipt {}",
                sample.measured.receipt_id
            ));
            continue;
        };
        let Some(target) = samples.iter().find(|s| &s.measured.receipt_id == id) else {
            report
                .incomplete
                .push(format!("missing ordinary target {id}"));
            continue;
        };
        let (target, measured) = (&target.measured, &sample.measured);
        require(
            target.side == Side::Ours
                && target.resolved.mtp_depth == 0
                && target.build == measured.build
                && target.resolved.kv == measured.resolved.kv
                && target.prompt_token_ids == measured.prompt_token_ids
                && target.pair == measured.pair
                && sample.ordinary_target_token_ids.as_ref() == Some(&target.generated_token_ids),
            "ordinary target receipt join mismatch",
        )?;
        let comparison =
            IdentityComparison::compare(&measured.generated_token_ids, &target.generated_token_ids);
        require(
            sample.ordinary_target_identity.as_ref() == Some(&comparison),
            "ordinary target identity evidence mismatch",
        )?;
        require(
            identity == SpeculativeIdentity::Quality || comparison.matches,
            "local MTP differs from ordinary target IDs",
        )?;
        report
            .speculative_identity_comparisons
            .push(SpeculativeIdentityReport {
                receipt_id: measured.receipt_id.clone(),
                ordinary_target_receipt_id: id.clone(),
                comparison,
            });
    }
    Ok(())
}

fn index_samples<'a>(
    manifest: &Manifest,
    samples: &'a [Sample],
    report: &mut GateReport,
) -> DynResult<SampleIndex<'a>> {
    let mut indexed = BTreeMap::new();
    let mut receipt_ids = BTreeSet::new();
    let mut request_ids = BTreeSet::new();
    let mut processes = BTreeSet::new();
    for sample in samples {
        let measured = &sample.measured;
        let cell = manifest
            .cells
            .iter()
            .find(|c| c.key == measured.cell)
            .ok_or("unexpected sample cell")?;
        collect::validate_sample(sample, cell, manifest)?;
        require(
            indexed
                .insert(
                    (measured.cell.clone(), measured.pair, measured.side),
                    sample,
                )
                .is_none(),
            "duplicate sample key",
        )?;
        require(
            processes.insert(&measured.process_id),
            "measured samples must use independent processes",
        )?;
        for receipt in [measured, &sample.warmup] {
            require(
                receipt_ids.insert(&receipt.receipt_id),
                "duplicate receipt ID",
            )?;
            require(
                request_ids.insert(&receipt.request_id),
                "duplicate request ID",
            )?;
            if !receipt.completed || receipt.exit_code.is_none() {
                report
                    .incomplete
                    .push(format!("unfinished request {}", receipt.request_id));
            } else if receipt.exit_code != Some(0) {
                report
                    .failures
                    .push(format!("failed request {}", receipt.request_id));
            }
        }
        if measured.peak_memory_bytes.is_none()
            || measured.peak_memory_method != "actual-device-high-water"
        {
            report.incomplete.push(format!(
                "missing actual peak memory {}",
                measured.request_id
            ));
        }
    }
    Ok(indexed)
}

fn analyze_cell(
    cell: &Cell,
    expected_pairs: usize,
    indexed: &SampleIndex<'_>,
    rng: &mut statistics::PythonRandom,
    primary_rng: &mut statistics::PythonRandom,
    report: &mut GateReport,
) -> DynResult<()> {
    let mut pairs = Vec::new();
    for pair in 0..expected_pairs {
        let ours = indexed.get(&(cell.key.clone(), pair, Side::Ours));
        let theirs = indexed.get(&(cell.key.clone(), pair, Side::Ninfer));
        match (ours, theirs) {
            (Some(o), Some(n))
                if [*o, *n].iter().all(|sample| {
                    [&sample.measured, &sample.warmup]
                        .iter()
                        .all(|receipt| receipt.completed && receipt.exit_code == Some(0))
                }) =>
            {
                pairs.push((&o.measured, &n.measured))
            }
            _ => report
                .incomplete
                .push(format!("missing pair {pair} for {:?}", cell.key)),
        }
    }
    for (metric, higher) in statistics::METRICS {
        let gating = matches!(
            metric,
            "target_prefill_ms" | "decode_tok_s" | "full_request_ms"
        );
        let ratios: Vec<_> = pairs
            .iter()
            .filter_map(|(o, n)| {
                let o = o.attribution_metrics.get(metric).copied().flatten()?;
                let n = n.attribution_metrics.get(metric).copied().flatten()?;
                (o > 0.0 && n > 0.0).then_some(o / n)
            })
            .collect();
        if ratios.len() >= 2 {
            record_metric(cell, metric, &ratios, (higher, gating), rng, report)?;
        }
        if gating && ratios.len() != expected_pairs {
            report.incomplete.push(format!(
                "missing required {metric} pairs for {:?}",
                cell.key
            ));
        }
    }
    if pairs.len() != expected_pairs || pairs.len() < 2 {
        for (ours, theirs) in &pairs {
            if ours.request_wall_ns / theirs.request_wall_ns > 1.0 {
                report.failures.push(format!(
                    "observed bounded wall cost regression {:?}",
                    cell.key
                ));
            }
            if let (Some(o), Some(n)) = (ours.peak_memory_bytes, theirs.peak_memory_bytes)
                && o / n > 1.0
            {
                report.failures.push(format!(
                    "observed bounded memory cost regression {:?}",
                    cell.key
                ));
            }
        }
        report.incomplete.push(format!(
            "insufficient qualification pairs for {:?}",
            cell.key
        ));
        return Ok(());
    }
    for metric in ["request_wall_ns", "peak_memory_bytes"] {
        let ratios: Option<Vec<_>> = pairs
            .iter()
            .map(|(o, n)| match metric {
                "request_wall_ns" => Some(o.request_wall_ns / n.request_wall_ns),
                _ => Some(o.peak_memory_bytes? / n.peak_memory_bytes?),
            })
            .collect();
        let Some(ratios) = ratios else {
            continue;
        };
        record_metric(cell, metric, &ratios, (false, true), primary_rng, report)?;
    }
    Ok(())
}

fn record_metric(
    cell: &Cell,
    metric: &str,
    ratios: &[f64],
    orientation: (bool, bool),
    rng: &mut statistics::PythonRandom,
    report: &mut GateReport,
) -> DynResult<()> {
    let (higher, gating) = orientation;
    require(
        ratios.iter().all(|r| r.is_finite() && *r > 0.0),
        "nonfinite/zero derived ratio",
    )?;
    let mut point = statistics::median(ratios);
    let (mut boot, mut t) = statistics::intervals(ratios, rng);
    if higher {
        point = 1.0 / point;
        boot = [1.0 / boot[1], 1.0 / boot[0]];
        t = [1.0 / t[1], 1.0 / t[0]];
    }
    require(
        boot.iter().chain(&t).all(|v| v.is_finite() && *v > 0.0),
        "nonfinite confidence interval",
    )?;
    let verdict = statistics::verdict(point, boot, t);
    match (gating, verdict) {
        (false, _) => {}
        (true, Verdict::Pass) => {}
        (true, Verdict::Fail) => report
            .failures
            .push(format!("cost regression {metric} {:?}", cell.key)),
        (true, Verdict::Incomplete) => report
            .incomplete
            .push(format!("inconclusive parity {metric} {:?}", cell.key)),
    }
    report.metrics.push(MetricReport {
        cell: cell.key.clone(),
        metric: metric.into(),
        gating,
        cost_point: point,
        bootstrap_ci: boot,
        t_ci: t,
        verdict,
    });
    Ok(())
}
