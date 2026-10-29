use super::{model::*, require, token_sha256};
use crate::command::DynResult;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

pub fn validate_receipt(
    receipt: &RequestReceipt,
    cell: &Cell,
    manifest: &Manifest,
) -> DynResult<()> {
    require(receipt.schema == SCHEMA, "wrong request receipt schema")?;
    require(
        !receipt.receipt_id.is_empty()
            && !receipt.process_id.is_empty()
            && !receipt.request_id.is_empty()
            && receipt.request_id == receipt.result_request_id,
        "missing/wrong request identity join",
    )?;
    require(receipt.pair < manifest.pairs, "pair index outside contract")?;
    let first = if receipt.pair.is_multiple_of(2) {
        Side::Ours
    } else {
        Side::Ninfer
    };
    require(
        receipt.pair_position == u8::from(receipt.side != first),
        "pair execution order must alternate ours/ninfer then ninfer/ours",
    )?;
    for (metric, value) in &receipt.attribution_metrics {
        require(
            super::statistics::METRICS
                .iter()
                .any(|(name, _)| name == metric),
            "unknown attribution metric",
        )?;
        require(
            value.is_none_or(|v| v.is_finite() && v >= 0.0),
            "invalid attribution metric",
        )?;
    }
    require(
        receipt.cell == cell.key && receipt.resolved == cell.resolved,
        "resolved cell contract mismatch",
    )?;
    require(
        manifest.builds.get(&receipt.side) == Some(&receipt.build),
        "request build identity mismatch",
    )?;
    require(
        receipt.prompt_token_ids == cell.prompt_token_ids
            && receipt.prompt_sha256 == cell.prompt_sha256
            && token_sha256(&receipt.prompt_token_ids) == receipt.prompt_sha256
            && receipt.prepared_prompt_count == cell.key.input_tokens,
        "raw prompt ID mismatch",
    )?;
    require(
        receipt.actual_output_count == receipt.generated_token_ids.len(),
        "output ID/count mismatch",
    )?;
    require(
        receipt.reused_prompt_tokens == 0,
        "cold-prefix receipt reused prompt tokens",
    )?;
    require(
        receipt.result_return_ns > receipt.request_enter_ns
            && receipt.request_wall_ns.is_finite()
            && receipt.request_wall_ns > 0.0
            && receipt.request_wall_ns
                == (receipt.result_return_ns - receipt.request_enter_ns) as f64,
        "invalid call-return clock",
    )?;
    if let Some(peak) = receipt.peak_memory_bytes {
        require(peak.is_finite() && peak > 0.0, "invalid peak memory")?;
    }
    let expected = match receipt.role {
        Role::Measured => cell.output_tokens,
        Role::Warmup => match cell.resolved.mtp_depth {
            0 => 2,
            1 => 3,
            4 => 6,
            _ => return Err("invalid depth".into()),
        },
    };
    require(
        receipt.actual_output_count == expected && receipt.finish_reason == "length",
        "early EOS, missing output, or wrong fixed-output policy",
    )?;
    Ok(())
}

pub fn validate_sample(sample: &Sample, cell: &Cell, manifest: &Manifest) -> DynResult<()> {
    let measured = &sample.measured;
    let warmup = &sample.warmup;
    validate_receipt(measured, cell, manifest)?;
    validate_receipt(warmup, cell, manifest)?;
    require(
        measured.role == Role::Measured && warmup.role == Role::Warmup,
        "warmup/measured role confusion",
    )?;
    require(
        measured.side == warmup.side
            && measured.pair == warmup.pair
            && measured.process_id == warmup.process_id
            && measured.warmup_request_id.as_ref() == Some(&warmup.request_id)
            && warmup.warmup_request_id.is_none()
            && measured.request_id != warmup.request_id
            && measured.receipt_id != warmup.receipt_id
            && warmup.result_return_ns <= measured.request_enter_ns,
        "invalid warmup request join",
    )?;
    if measured.side == Side::Ours
        && cell.resolved.mtp_depth > 0
        && let Some(tokens) = &sample.ordinary_target_token_ids
    {
        require(
            manifest.speculative_identity == SpeculativeIdentity::Quality
                || tokens == &measured.generated_token_ids,
            "local MTP differs from ordinary target IDs",
        )?;
    }
    Ok(())
}

/// Read only immediate *.json receipts. Nested run discovery is deliberately explicit.
pub fn collect(manifest: &Manifest, directory: &Path) -> DynResult<Vec<Sample>> {
    let mut paths = fs::read_dir(directory)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort();
    let mut receipts = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for path in paths {
        require(
            path.is_file() && path.extension().is_some_and(|e| e == "json"),
            "receipt directory must contain only JSON receipt files",
        )?;
        let receipt: RequestReceipt = serde_json::from_slice(&fs::read(path)?)?;
        require(
            ids.insert(receipt.receipt_id.clone()),
            "duplicate receipt ID",
        )?;
        require(
            receipts
                .insert(receipt.request_id.clone(), receipt)
                .is_none(),
            "duplicate request ID",
        )?;
    }
    let mut consumed = BTreeSet::new();
    let mut samples = Vec::new();
    for measured in receipts.values().filter(|r| r.role == Role::Measured) {
        let cell = manifest
            .cells
            .iter()
            .find(|c| c.key == measured.cell)
            .ok_or("unknown receipt cell")?;
        let warmup_id = measured
            .warmup_request_id
            .as_ref()
            .ok_or("missing warmup request ID")?;
        let warmup = receipts.get(warmup_id).ok_or("missing warmup receipt")?;
        require(
            consumed.insert(warmup_id.clone()),
            "warmup reused by multiple measured requests",
        )?;
        consumed.insert(measured.request_id.clone());
        let sample = Sample {
            measured: measured.clone(),
            warmup: warmup.clone(),
            ordinary_target_receipt_id: None,
            ordinary_target_token_ids: None,
            ordinary_target_identity: None,
        };
        // Ordinary-target evidence is joined by validate() from the local off profile below.
        validate_receipt(measured, cell, manifest)?;
        validate_receipt(warmup, cell, manifest)?;
        samples.push(sample);
    }
    require(
        consumed.len() == receipts.len(),
        "orphan/extra warmup receipt",
    )?;
    join_ordinary_targets(&mut samples);
    Ok(samples)
}

fn join_ordinary_targets(samples: &mut [Sample]) {
    let targets: BTreeMap<_, _> = samples
        .iter()
        .filter(|s| s.measured.side == Side::Ours && s.measured.resolved.mtp_depth == 0)
        .map(|s| {
            (
                (
                    s.measured.resolved.kv.clone(),
                    s.measured.cell.input_tokens,
                    s.measured.pair,
                ),
                (
                    s.measured.receipt_id.clone(),
                    s.measured.build.clone(),
                    s.measured.prompt_token_ids.clone(),
                    s.measured.generated_token_ids.clone(),
                ),
            )
        })
        .collect();
    for sample in samples {
        if let Some((receipt_id, build, prompt, tokens)) = targets.get(&(
            sample.measured.resolved.kv.clone(),
            sample.measured.cell.input_tokens,
            sample.measured.pair,
        )) && build == &sample.measured.build
            && prompt == &sample.measured.prompt_token_ids
        {
            sample.ordinary_target_receipt_id = Some(receipt_id.clone());
            sample.ordinary_target_token_ids = Some(tokens.clone());
            sample.ordinary_target_identity = Some(IdentityComparison::compare(
                &sample.measured.generated_token_ids,
                tokens,
            ));
        }
    }
}
