//! Convert one pinned NInfer adapter report into parity request receipts.
use super::{load, model::*, require, token_sha256, validate, write_new};
use crate::command::DynResult;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct AdapterReport {
    schema: String,
    reference_head: String,
    prompt_token_ids: Vec<u32>,
    options: AdapterOptions,
    context_capacity: AdapterContextCapacity,
    warmups: Vec<AdapterRequest>,
    repetitions: Vec<AdapterRequest>,
}

#[derive(Deserialize)]
struct AdapterOptions {
    kv: String,
    speculation: u8,
    proposal_head: String,
    output_tokens: usize,
    warmup_output_tokens: usize,
    temperature: f64,
    seed: u64,
    allow_prefix_reuse: bool,
    stop: String,
    max_context: usize,
    /// Absent in reports from adapters built before the equal warm-up; read as off.
    #[serde(default)]
    clock_lead_us: u64,
}

/// Explicit NInfer Context backing resolved from native geometry for exactly `max_context`.
#[derive(Deserialize)]
struct AdapterContextCapacity {
    mode: String,
    tokens: usize,
    explicit_bytes: u64,
    resolved_bytes: u64,
    minimum_bytes: u64,
    block_bytes: u64,
}

#[derive(Deserialize)]
struct AdapterRequest {
    request_enter_ns: u64,
    result_return_ns: u64,
    request_wall_ns: u64,
    requested_output_tokens: usize,
    generated_token_ids: Vec<u32>,
    finish_reason_name: String,
    reused_prompt_tokens: usize,
    computed_prefill_tokens: usize,
    timings: AdapterTimings,
}

#[derive(Deserialize)]
struct AdapterTimings {
    prefill_seconds: f64,
    first_token_seconds: f64,
    generation_wall_seconds: f64,
}

const PIN: &str = "2c94555b8a74c3feff25df8a50b767c22961e559";

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let [
        mf,
        manifest,
        pf,
        profile,
        nf,
        tokens,
        pairf,
        pair,
        posf,
        position,
        rf,
        report,
        pidf,
        pid,
        of,
        output,
    ] = args
    else {
        return Err("usage: parity-import-ninfer --manifest FILE --profile PROFILE --input-tokens N --pair N --pair-position N --adapter-report FILE --process-id N --output NEW_DIRECTORY".into());
    };
    require(
        [mf, pf, nf, pairf, posf, rf, pidf, of]
            .into_iter()
            .map(String::as_str)
            .eq([
                "--manifest",
                "--profile",
                "--input-tokens",
                "--pair",
                "--pair-position",
                "--adapter-report",
                "--process-id",
                "--output",
            ]),
        "wrong parity-import-ninfer flags",
    )?;
    let manifest: Manifest = load(manifest)?;
    validate::manifest(&manifest)?;
    let key = ScenarioKey {
        profile: serde_json::from_value(serde_json::Value::String(profile.clone()))?,
        input_tokens: tokens.parse()?,
    };
    let cell = manifest
        .cells
        .iter()
        .find(|cell| cell.key == key)
        .ok_or("NInfer cell is outside manifest")?;
    let launch = Launch {
        pair: pair.parse()?,
        position: position.parse()?,
        process_id: pid.parse()?,
    };
    require(
        launch.pair < manifest.pairs && launch.position == u8::from(launch.pair.is_multiple_of(2)),
        "NInfer pair or observed launch position is invalid",
    )?;
    let report_directory = std::path::Path::new(report)
        .parent()
        .ok_or("adapter report has no parent")?;
    let report: AdapterReport = load(report)?;
    check_report(&report, cell)?;
    check_clock_lead(&report, &manifest)?;
    let build = manifest
        .builds
        .get(&Side::Ninfer)
        .ok_or("manifest has no NInfer build identity")?;
    std::fs::create_dir(output)?;
    for (name, role, request) in [
        ("warmup.json", Role::Warmup, &report.warmups[0]),
        ("measured.json", Role::Measured, &report.repetitions[0]),
    ] {
        let mut receipt = receipt(request, role, cell, build, &launch, &report)?;
        if report_directory.join("peak-memory.json").exists() {
            let adapter_pid: u32 = serde_json::from_slice(&std::fs::read(
                report_directory.join("adapter-process.json"),
            )?)?;
            super::peak_memory::import(report_directory, adapter_pid, &mut receipt)?;
        }
        super::collect::validate_receipt(&receipt, cell, &manifest)?;
        write_new(&format!("{output}/{name}"), &receipt)?;
    }
    Ok(())
}

struct Launch {
    pair: usize,
    position: u8,
    process_id: u32,
}

fn check_report(report: &AdapterReport, cell: &Cell) -> DynResult<()> {
    let options = &report.options;
    require(
        report.schema == "ninfer-parity-adapter-v1" && report.reference_head == PIN,
        "adapter report schema or pinned head mismatch",
    )?;
    require(
        report.prompt_token_ids == cell.prompt_token_ids,
        "adapter consumed different prompt IDs",
    )?;
    require(
        options.kv == cell.resolved.kv
            && options.speculation == cell.resolved.mtp_depth
            && options.proposal_head == cell.resolved.head
            && options.output_tokens == cell.output_tokens
            && options.warmup_output_tokens == warmup_outputs(cell.resolved.mtp_depth)?
            && cell.resolved.sampling == "greedy-temperature0-penalties0-seed0"
            && options.temperature.is_finite()
            && options.temperature == 0.0
            && options.seed == 0
            && !options.allow_prefix_reuse
            && options.stop == "none"
            && options.max_context == cell.resolved.capacity,
        "adapter options differ from the resolved cell",
    )?;
    let capacity = &report.context_capacity;
    require(
        capacity.mode == "explicit"
            && capacity.tokens == cell.resolved.capacity
            && capacity.explicit_bytes > 0
            && capacity.resolved_bytes == capacity.explicit_bytes
            && capacity.minimum_bytes == capacity.explicit_bytes
            && capacity.block_bytes > 0
            && capacity.explicit_bytes.is_multiple_of(capacity.block_bytes),
        "adapter Context capacity is not the explicit native minimum for the cell capacity",
    )?;
    require(
        report.warmups.len() == 1 && report.repetitions.len() == 1,
        "adapter must run exactly one warmup and one measured request",
    )
}

fn check_clock_lead(report: &AdapterReport, manifest: &Manifest) -> DynResult<()> {
    require(
        report.options.clock_lead_us == manifest.clock_lead_us,
        "NInfer clock lead differs from the manifest warm-up",
    )
}

fn warmup_outputs(depth: u8) -> DynResult<usize> {
    match depth {
        0 => Ok(2),
        1 => Ok(3),
        4 => Ok(6),
        _ => Err("invalid MTP depth".into()),
    }
}

fn receipt(
    request: &AdapterRequest,
    role: Role,
    cell: &Cell,
    build: &BuildIdentity,
    launch: &Launch,
    report: &AdapterReport,
) -> DynResult<RequestReceipt> {
    require(
        request.finish_reason_name == "length"
            && request.generated_token_ids.len() == request.requested_output_tokens
            && request.result_return_ns > request.request_enter_ns
            && request.result_return_ns - request.request_enter_ns == request.request_wall_ns
            && request.computed_prefill_tokens == report.prompt_token_ids.len(),
        "adapter request timing, count, or finish reason is invalid",
    )?;
    let id = format!(
        "{:?}-{}-{}-{}",
        cell.key.profile, cell.key.input_tokens, launch.pair, launch.process_id
    );
    let suffix = match role {
        Role::Warmup => "warmup",
        Role::Measured => "measured",
    };
    let request_id = format!("ninfer-{id}-{suffix}");
    Ok(RequestReceipt {
        schema: SCHEMA.into(),
        receipt_id: request_id.clone(),
        process_id: format!("ninfer-{}", launch.process_id),
        cell: cell.key.clone(),
        side: Side::Ninfer,
        pair: launch.pair,
        pair_position: launch.position,
        role,
        request_id: request_id.clone(),
        result_request_id: request_id,
        warmup_request_id: (role == Role::Measured).then(|| format!("ninfer-{id}-warmup")),
        build: build.clone(),
        resolved: cell.resolved.clone(),
        prompt_token_ids: report.prompt_token_ids.clone(),
        prompt_sha256: token_sha256(&report.prompt_token_ids),
        prepared_prompt_count: report.prompt_token_ids.len(),
        generated_token_ids: request.generated_token_ids.clone(),
        actual_output_count: request.generated_token_ids.len(),
        finish_reason: "length".into(),
        reused_prompt_tokens: request.reused_prompt_tokens,
        request_enter_ns: request.request_enter_ns,
        result_return_ns: request.result_return_ns,
        request_wall_ns: request.request_wall_ns as f64,
        attribution_metrics: metrics(request, role),
        peak_memory_bytes: None,
        peak_memory_method: "separate-actual-device-high-water-pass-required".into(),
        exit_code: Some(0),
        completed: true,
    })
}

fn metrics(request: &AdapterRequest, role: Role) -> BTreeMap<String, Option<f64>> {
    let mut metrics = BTreeMap::new();
    if role != Role::Measured {
        return metrics;
    }
    let generated = request.generated_token_ids.len();
    let decode = (generated > 1 && request.timings.generation_wall_seconds > 0.0)
        .then(|| (generated - 1) as f64 / request.timings.generation_wall_seconds);
    for (name, value) in [
        (
            "target_prefill_ms",
            Some(request.timings.prefill_seconds * 1000.0),
        ),
        (
            "ttft_ms",
            Some(request.timings.first_token_seconds * 1000.0),
        ),
        ("decode_tok_s", decode),
        (
            "full_request_ms",
            Some(request.request_wall_ns as f64 / 1e6),
        ),
    ] {
        metrics.insert(name.into(), value);
    }
    metrics
}

#[cfg(test)]
#[path = "ninfer_tests.rs"]
mod tests;
