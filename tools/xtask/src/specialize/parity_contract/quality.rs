use super::{model::*, require};
use crate::command::DynResult;
use std::collections::BTreeSet;

pub fn validate_required(keys: &[QualityKey]) -> DynResult<()> {
    let set: BTreeSet<_> = keys.iter().collect();
    require(set.len() == keys.len(), "duplicate required quality key")?;
    require(!set.is_empty(), "empty quality contract")?;
    for kind in [
        QualityKind::Nll,
        QualityKind::Generation,
        QualityKind::Task,
        QualityKind::Operator,
        QualityKind::State,
        QualityKind::Memcheck,
        QualityKind::Synccheck,
        QualityKind::Racecheck,
    ] {
        require(
            keys.iter().any(|key| key.kind == kind),
            "missing required quality kind",
        )?;
    }
    for kv in ["bf16", "fp8"] {
        for (context, stride) in [(512, 256), (4096, 2048), (8192, 4096)] {
            let domains: BTreeSet<_> = keys
                .iter()
                .filter(|k| {
                    k.kind == QualityKind::Nll
                        && k.kv == kv
                        && k.context == context
                        && k.stride == stride
                })
                .map(|k| k.domain.as_str())
                .collect();
            require(
                domains.len() >= 5 && domains.contains("overall"),
                "quality contract needs four domains and overall for every KV/window",
            )?;
        }
    }
    Ok(())
}

pub fn validate(
    rows: &[QualityRow],
    manifest: &Manifest,
    report: &mut GateReport,
) -> DynResult<()> {
    let expected: BTreeSet<_> = manifest.required_quality.iter().collect();
    let mut found = BTreeSet::new();
    let mut ids = BTreeSet::new();
    let mut tasks = (0_usize, 0_usize);
    for row in rows {
        require(row.schema == SCHEMA, "wrong quality schema")?;
        require(found.insert(&row.key), "duplicate quality row")?;
        require(
            ids.insert(&row.receipt_id) && !row.receipt_id.is_empty(),
            "duplicate/empty quality receipt ID",
        )?;
        require(expected.contains(&row.key), "unexpected quality row")?;
        require(
            super::is_hash(&row.source_sha256),
            "missing quality source hash",
        )?;
        require(
            manifest
                .builds
                .values()
                .any(|b| b.source_tree_sha256 == row.source_sha256),
            "quality source does not join a build",
        )?;
        require(
            row.opt_in_env
                .iter()
                .map(|(k, v)| (k, v))
                .collect::<std::collections::BTreeMap<_, _>>()
                == manifest.opt_in_set()
                && row.opt_in_env.len() == manifest.ours_opt_in_env.len(),
            "quality row opt-ins differ from the manifest",
        )?;
        if !row.completed || row.exit_code.is_none() || row.raw_output_sha256.is_none() {
            report
                .incomplete
                .push(format!("unfinished quality row {:?}", row.key));
            continue;
        }
        if matches!(
            row.evidence,
            QualityEvidence::Sanitizer {
                completion_summary: false,
                ..
            }
        ) || matches!(row.evidence, QualityEvidence::State { boundaries_expected, boundaries_observed, .. }
                if boundaries_observed < boundaries_expected)
        {
            report
                .incomplete
                .push(format!("missing completion/boundaries {:?}", row.key));
            continue;
        }
        require(
            row.raw_output_sha256
                .as_ref()
                .is_some_and(|h| super::is_hash(h)),
            "invalid quality raw hash",
        )?;
        if row.exit_code != Some(0) || row.dispatch_count == 0 {
            report
                .failures
                .push(format!("failed/zero-dispatch quality row {:?}", row.key));
        }
        let passed = evidence(row, manifest.speculative_identity, &mut tasks)?;
        if !passed {
            report
                .failures
                .push(format!("quality threshold failed {:?}", row.key));
        }
    }
    for key in expected.difference(&found) {
        report
            .incomplete
            .push(format!("missing quality row {key:?}"));
    }
    if tasks.0 < tasks.1 {
        report
            .failures
            .push("task accuracy regresses against reference".into());
    }
    Ok(())
}

fn evidence(
    row: &QualityRow,
    identity: SpeculativeIdentity,
    tasks: &mut (usize, usize),
) -> DynResult<bool> {
    let pass = match &row.evidence {
        QualityEvidence::Nll {
            control,
            candidate,
            reference,
            tail_loss_fraction,
            overall,
            logits_sha256,
            repeated_logits_sha256,
            targets,
        } => {
            require(row.key.kind == QualityKind::Nll, "wrong NLL evidence kind")?;
            require(
                [*control, *candidate, *reference]
                    .iter()
                    .all(|v| v.is_finite() && *v > 0.0)
                    && tail_loss_fraction.is_finite()
                    && (0.0..=1.0).contains(tail_loss_fraction),
                "invalid NLL values",
            )?;
            require(
                *overall == (row.key.domain == "overall"),
                "wrong overall NLL role",
            )?;
            require(
                super::is_hash(logits_sha256) && super::is_hash(repeated_logits_sha256),
                "invalid logits hash",
            )?;
            let count = if *overall && row.key.context == 512 {
                *targets == 49_148
            } else {
                *targets > 0
            };
            count
                && candidate / control <= if *overall { 1.001 } else { 1.01 }
                && candidate / reference <= 1.001
                && *tail_loss_fraction < 0.001
                && logits_sha256 == repeated_logits_sha256
        }
        QualityEvidence::Generation {
            token_ids,
            control_token_ids,
            mtp,
            runaway_special_tokens,
            novel_repeated_eightgram,
        } => {
            require(
                row.key.kind == QualityKind::Generation,
                "wrong generation evidence kind",
            )?;
            token_ids.len() == 256
                && !runaway_special_tokens
                && !novel_repeated_eightgram
                && (identity == SpeculativeIdentity::Quality
                    || !mtp
                    || token_ids == control_token_ids)
        }
        QualityEvidence::Task {
            control_correct,
            candidate_correct,
            reference_correct,
        } => {
            require(
                row.key.kind == QualityKind::Task,
                "wrong task evidence kind",
            )?;
            tasks.0 += usize::from(*candidate_correct);
            tasks.1 += usize::from(*reference_correct);
            !control_correct || *candidate_correct
        }
        QualityEvidence::Operator {
            within_bound,
            guards_intact,
        } => {
            require(
                row.key.kind == QualityKind::Operator,
                "wrong operator evidence kind",
            )?;
            *within_bound && *guards_intact
        }
        QualityEvidence::State {
            equal,
            boundaries_expected,
            boundaries_observed,
        } => {
            require(
                row.key.kind == QualityKind::State,
                "wrong state evidence kind",
            )?;
            *equal && *boundaries_expected > 0 && boundaries_expected == boundaries_observed
        }
        QualityEvidence::Sanitizer {
            errors,
            completion_summary,
        } => {
            require(
                matches!(
                    row.key.kind,
                    QualityKind::Memcheck | QualityKind::Synccheck | QualityKind::Racecheck
                ),
                "wrong sanitizer evidence kind",
            )?;
            *errors == 0 && *completion_summary
        }
    };
    Ok(pass)
}
