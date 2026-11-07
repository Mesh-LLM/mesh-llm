//! Fail-closed conversion of observed Rust model reports, never text retokenization.
use super::{collect, model::*, raw_report::*, require, token_sha256};
use crate::command::DynResult;
use std::collections::BTreeMap;

#[cfg(test)]
mod tests;

pub(super) fn receipts(
    raw: &RawReport,
    cell: &Cell,
    manifest: &Manifest,
    launch: &Launch,
) -> DynResult<[RequestReceipt; 2]> {
    require(
        launch.exit_code == 0 && launch.cell == cell.key,
        "failed or mismatched process launch",
    )?;
    let build = manifest
        .builds
        .get(&Side::Ours)
        .ok_or("missing ours build")?;
    require(
        raw.completed && !raw.model_source.source_dirty,
        "failed/dirty raw run",
    )?;
    require(
        raw.repetition_count == 1 && raw.repetitions.len() == 1,
        "one measured request per fresh paired process is required",
    )?;
    require(
        raw.executable_sha256 == build.executable_sha256
            && raw.ptx_sha256 == build.ptx_sha256
            && raw.model_source.source_sha256 == build.model_sha256
            && raw.raw_token_identity.tokenizer_sha256 == build.tokenizer_sha256
            && raw.device.uuid == build.gpu_uuid
            && raw.device.driver_version.to_string() == build.driver,
        "raw executable/PTX/model/tokenizer/device build mismatch",
    )?;
    require(
        raw.prompt_token_ids == cell.prompt_token_ids
            && raw.fixed_output_tokens == cell.output_tokens
            && raw.configured_capacity == cell.resolved.capacity
            && raw.execution.execution == "stream"
            && raw.execution.stream_forward.kv_dtype == cell.resolved.kv
            && raw.execution.stream_forward.stream_max_rows == cell.resolved.chunk_rows
            && raw.execution.stream_forward.max_rows
                == cell.key.input_tokens.min(cell.resolved.chunk_rows)
            && raw.gpu_greedy
            && raw.execution.sampling.is_none()
            && raw.execution.prefix_cache.is_none(),
        "raw request configuration mismatch",
    )?;
    let expected_mode = match cell.resolved.mtp_depth {
        0 => "off",
        1 => "mtp1",
        4 => "mtp4",
        _ => return Err("invalid depth".into()),
    };
    require(
        raw.speculation_mode == expected_mode
            && raw.raw_token_identity.head == cell.resolved.head
            && raw.raw_token_identity.head_domain_sha256 == cell.resolved.head_domain_sha256
            && raw.raw_token_identity.prompt_transform == cell.resolved.bos_policy,
        "raw proposal domain or prompt transform mismatch",
    )?;
    selectors(raw, &cell.resolved)?;
    require(
        raw.warmup.clock_lead_us.is_none()
            && raw.repetitions[0].clock_lead_us == manifest.expected_clock_lead_us(),
        "ours clock lead differs from the manifest warm-up",
    )?;
    require(
        raw.benchmark_opt_ins.iter().eq(manifest.opt_in_set()),
        "ours recorded opt-ins differ from the manifest",
    )?;
    require(
        raw.warmup.input_token_ids.as_ref() == Some(&cell.prompt_token_ids),
        "warmup omitted the actual prepared prompt IDs",
    )?;
    let warm = receipt(raw, &raw.warmup, (cell, build), launch, Role::Warmup)?;
    let measured = receipt(
        raw,
        &raw.repetitions[0],
        (cell, build),
        launch,
        Role::Measured,
    )?;
    collect::validate_sample(
        &Sample {
            measured: measured.clone(),
            warmup: warm.clone(),
            ordinary_target_receipt_id: None,
            ordinary_target_token_ids: None,
            ordinary_target_identity: None,
        },
        cell,
        manifest,
    )?;
    Ok([warm, measured])
}

fn selectors(raw: &RawReport, resolved: &Resolved) -> DynResult<()> {
    for (name, expected) in [
        ("MESH_SPECIALIZE_BENCH_TIMING", Some("raw-ids-v2")),
        ("MESH_SPECIALIZE_SAMPLING", None),
        ("MESH_SPECIALIZE_PREFIX_CACHE", None),
    ] {
        require(
            raw.benchmark_selectors.get(name).map(|v| v.as_deref()) == Some(expected),
            "raw timing/sampling/cache selector mismatch",
        )?;
    }
    for name in [
        "MESH_SPECIALIZE_DECODE_GRAPH",
        "MESH_SPECIALIZE_VERIFY_GRAPH",
    ] {
        let value = raw
            .benchmark_selectors
            .get(name)
            .ok_or("missing graph selector")?;
        require(
            value.as_deref().unwrap_or("auto") == resolved.graph,
            "raw graph policy mismatch",
        )?;
    }
    let pool = raw
        .benchmark_selectors
        .get("MESH_SPECIALIZE_DEVICE_POOL")
        .ok_or("missing allocation-pool selector")?;
    require(
        (pool.as_deref() != Some("off")) == resolved.allocation_reuse,
        "raw allocation-pool policy mismatch",
    )?;
    let stop = raw
        .benchmark_selectors
        .get("MESH_SPECIALIZE_SPECULATION_STOP")
        .ok_or("missing stop selector")?;
    require(
        stop.as_deref().unwrap_or("none") == "none",
        "raw stop policy mismatch",
    )?;
    require(
        resolved.startup_warmup == "one-full-prompt-plus-depth+2-outputs",
        "raw startup warmup protocol mismatch",
    )
}

fn receipt(
    raw: &RawReport,
    request: &Request,
    contract: (&Cell, &BuildIdentity),
    launch: &Launch,
    role: Role,
) -> DynResult<RequestReceipt> {
    let (cell, build) = contract;
    let pair = launch.pair;
    let timing = &request.request_timing;
    require(
        !request.generated_token_ids.is_empty()
            && timing.contract == TIMING
            && timing.result_return_ns.checked_sub(timing.request_enter_ns)
                == Some(timing.request_wall_ns)
            && timing.retained_outputs == request.generated_token_ids.len()
            && timing.request_enter_ns <= timing.first_accepted_output_ns
            && timing.first_accepted_output_ns < timing.last_accepted_output_ns
            && timing.last_accepted_output_ns <= timing.result_return_ns
            && timing.last_accepted_output_ns - timing.first_accepted_output_ns
                == timing.accepted_output_wall_ns
            && request
                .input_token_ids
                .as_ref()
                .is_none_or(|ids| ids == &cell.prompt_token_ids)
            && request.final_cursor_past
                == cell.key.input_tokens + request.generated_token_ids.len() - 1,
        "raw timing, cursor, or prompt mismatch",
    )?;
    require(
        request.speculation.as_ref().is_none_or(|s| {
            !s.stopped && s.discarded_after_stop == 0 && s.depth == cell.resolved.mtp_depth
        }) && (request.speculation.is_some() == (cell.resolved.mtp_depth > 0)),
        "raw request stopped or discarded outputs",
    )?;
    let id = format!(
        "{:?}-{}-{pair}-{}",
        cell.key.profile, cell.key.input_tokens, raw.process_id
    );
    let suffix = match role {
        Role::Warmup => "warmup",
        Role::Measured => "measured",
    };
    let request_id = format!("{id}-{suffix}");
    let mut metrics = BTreeMap::new();
    if role == Role::Measured {
        for (name, value) in [
            (
                "target_prefill_ms",
                request.prefill_seconds.map(|s| s * 1000.0),
            ),
            (
                "decode_tok_s",
                Some(
                    (request.generated_token_ids.len() - 1) as f64 * 1e9
                        / timing.accepted_output_wall_ns as f64,
                ),
            ),
            (
                "draft_prefill_ms",
                request.draft_prefill_seconds.map(|s| s * 1000.0),
            ),
            ("full_request_ms", Some(timing.request_wall_ns as f64 / 1e6)),
        ] {
            metrics.insert(name.into(), value);
        }
    }
    Ok(RequestReceipt {
        schema: SCHEMA.into(),
        receipt_id: request_id.clone(),
        process_id: format!("ours-{}", raw.process_id),
        cell: cell.key.clone(),
        side: Side::Ours,
        pair,
        pair_position: launch.pair_position,
        role,
        request_id: request_id.clone(),
        result_request_id: request_id,
        warmup_request_id: (role == Role::Measured).then(|| format!("{id}-warmup")),
        build: build.clone(),
        resolved: cell.resolved.clone(),
        prompt_token_ids: raw.prompt_token_ids.clone(),
        prompt_sha256: token_sha256(&raw.prompt_token_ids),
        prepared_prompt_count: raw.prompt_token_ids.len(),
        generated_token_ids: request.generated_token_ids.clone(),
        actual_output_count: request.generated_token_ids.len(),
        finish_reason: "length".into(),
        reused_prompt_tokens: 0,
        request_enter_ns: timing.request_enter_ns,
        result_return_ns: timing.result_return_ns,
        request_wall_ns: timing.request_wall_ns as f64,
        attribution_metrics: metrics,
        peak_memory_bytes: None,
        peak_memory_method: "separate-actual-device-high-water-pass-required".into(),
        exit_code: Some(0),
        completed: true,
    })
}
