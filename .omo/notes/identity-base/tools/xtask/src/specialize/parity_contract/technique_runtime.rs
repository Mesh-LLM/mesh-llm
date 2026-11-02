//! CPU-only reduction of raw observations under a retained independent comparison plan.
use super::{require, write_new};
use crate::command::DynResult;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

#[cfg(test)]
mod tests;

const PIN: &str = "2c94555b8a74c3feff25df8a50b767c22961e559";
const MODEL: &str = "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";
const INVENTORY: &[(&str, &str, &str)] = &[
    ("draft-fc", "Draft FC", "operator resources throughput"),
    (
        "prompt-attention",
        "Prompt attention",
        "numerics long-quality safety throughput",
    ),
    (
        "quantization",
        "Quantization",
        "operator long-quality throughput",
    ),
    (
        "prefill-normalization",
        "Prefill normalization",
        "operator resources throughput",
    ),
    (
        "gdn-normalization-gating",
        "GDN normalization/gating",
        "default-selection long-quality continuation safety",
    ),
    (
        "gdn-convolution-precision",
        "GDN convolution precision",
        "operator t2-t3-application long-quality safety throughput",
    ),
    (
        "gdn-recurrence-recovery",
        "GDN recurrence/recovery",
        "ordinary-speculative-identity verify-fold-teacher failure-cleanup",
    ),
    (
        "verify-projections",
        "Verify projections",
        "pinned-shapes resources numerics throughput",
    ),
    (
        "graph-device-control",
        "Graph/device control",
        "graph-eager rejection eos interleaving safety",
    ),
    (
        "session-initialization-reuse",
        "Session initialization/reuse",
        "fresh-poison retained-fused capacity failure-cleanup interleaving safety",
    ),
    (
        "scheduler-executor",
        "Scheduler/executor",
        "lifecycle cancellation fairness admission drain",
    ),
    (
        "context-cache-ownership",
        "Context/cache ownership",
        "memory lifetime replay-ownership throughput",
    ),
    (
        "prefix-reuse",
        "Prefix reuse",
        "identity-bound-restore suffix-continuation eviction in-flight-retirement",
    ),
    (
        "sampling",
        "Sampling",
        "seeded-filtering-penalties determinism target-distribution speculative-acceptance",
    ),
    (
        "benchmark-semantics",
        "Benchmark semantics",
        "raw-input-ids call-return capacity matched-head kernel-attribution",
    ),
];

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FileRef {
    path: String,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Oracle {
    schema: String,
    mechanism: String,
    reference_head: String,
    model_sha256: String,
    evidence_root: String,
    parity_inputs: BTreeMap<String, FileRef>,
    implementation: Vec<Value>,
    runs: BTreeMap<String, RunPlan>,
    checks: BTreeMap<String, CheckPlan>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RunPlan {
    raw_sha256: String,
    process_id: String,
    completed: String,
    exit_code: String,
    dispatch_count: String,
    observed_cases: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Direction {
    Cost,
    Throughput,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckPlan {
    domain: String,
    procedure: String,
    error_bound: f64,
    direction: Direction,
    cases: Vec<Case>,
    #[serde(default)]
    incomplete_reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    ours: String,
    ninfer: String,
    expected: Vec<f64>,
    ours_cost: String,
    ninfer_cost: String,
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let [rf, row, of, ours, nf, ninfer, cf, oracle, out, output] = args else {
        return Err("usage: technique-runtime-report --row ID --ours JSON --ninfer JSON --oracle JSON --output NEW_JSON".into());
    };
    require(
        rf == "--row"
            && of == "--ours"
            && nf == "--ninfer"
            && cf == "--oracle"
            && out == "--output",
        "wrong technique-runtime-report flags",
    )?;
    let report = assemble(row, Path::new(ours), Path::new(ninfer), Path::new(oracle))?;
    write_new(output, &report)?;
    require(
        report["result"] != "inferior" && report["result"] != "incomplete",
        "technique is inferior or incomplete; see saved report",
    )
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn file_ref(path: &Path, bytes: &[u8]) -> DynResult<FileRef> {
    let path = fs::canonicalize(path)?;
    let path = path.to_str().ok_or("non-UTF8 evidence path")?;
    require(!path.contains(['\n', '\r', '\t']), "invalid evidence path")?;
    Ok(FileRef {
        path: path.into(),
        sha256: digest(bytes),
    })
}

fn bind(reference: &FileRef, root: &Path) -> DynResult<()> {
    require(
        !reference.path.is_empty() && !reference.path.contains(['\n', '\r', '\t']),
        "invalid reference path",
    )?;
    require(
        reference.sha256.len() == 64
            && reference
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "invalid SHA256",
    )?;
    require(
        digest(&fs::read(root.join(&reference.path))?) == reference.sha256,
        "evidence SHA256 mismatch",
    )
}

fn assemble(row: &str, ours: &Path, ninfer: &Path, oracle_path: &Path) -> DynResult<Value> {
    let (_, mechanism, names) = INVENTORY
        .iter()
        .find(|(id, name, _)| row == *id || row == *name)
        .ok_or("unknown technique row")?;
    let bytes = fs::read(oracle_path)?;
    let oracle_ref = file_ref(oracle_path, &bytes)?;
    let oracle: Oracle = serde_json::from_slice(&bytes)?;
    require(
        oracle.schema == "ninfer-technique-comparison-v1"
            && oracle.mechanism == *mechanism
            && oracle.reference_head == PIN
            && oracle.model_sha256 == MODEL,
        "oracle identity mismatch",
    )?;
    validate_bindings(&oracle, &oracle_ref)?;
    let ours_bytes = fs::read(ours)?;
    let ninfer_bytes = fs::read(ninfer)?;
    require(
        digest(&ours_bytes) != digest(&ninfer_bytes),
        "raw sides must be distinct",
    )?;
    require(oracle.runs.len() == 2, "expected exactly two raw sides")?;
    let ours_value: Value = serde_json::from_slice(&ours_bytes)?;
    let ninfer_value: Value = serde_json::from_slice(&ninfer_bytes)?;
    let runs = [
        observation("ours", ours, &ours_bytes, &ours_value, &oracle)?,
        observation("ninfer", ninfer, &ninfer_bytes, &ninfer_value, &oracle)?,
    ];
    require(
        runs[0]["process_id"] != runs[1]["process_id"],
        "process identities must differ",
    )?;
    let expected: Vec<_> = names.split_whitespace().collect();
    require(
        oracle.checks.len() == expected.len()
            && expected
                .iter()
                .all(|name| oracle.checks.contains_key(*name)),
        "wrong check inventory",
    )?;
    let checks = expected
        .iter()
        .map(|name| compare(name, &oracle.checks[*name], &ours_value, &ninfer_value))
        .collect::<DynResult<Vec<_>>>()?;
    let result = if checks.iter().any(|c| c["completed"] == false) {
        "incomplete"
    } else if checks.iter().any(|c| c["passed"] != true) {
        "inferior"
    } else if checks
        .iter()
        .any(|c| c["cost_ratio"].as_f64().is_some_and(|r| r < 1.0))
    {
        "superior"
    } else {
        "matched"
    };
    Ok(
        json!({"schema":"ninfer-technique-runtime-v1", "mechanism":mechanism,
        "reference_head":PIN, "model_sha256":MODEL, "completed":true, "exit_code":0,
        "parity_report_sha256":oracle.parity_inputs["report"].sha256,
        "parity_inputs":oracle.parity_inputs, "implementation":oracle.implementation,
        "oracle":oracle_ref, "runs":runs, "checks":checks, "result":result}),
    )
}

fn validate_bindings(oracle: &Oracle, oracle_ref: &FileRef) -> DynResult<()> {
    let root = Path::new(&oracle.evidence_root);
    require(
        root.is_absolute() && root.is_dir(),
        "evidence_root must be an existing absolute directory",
    )?;
    require(
        oracle.parity_inputs.len() == 4
            && ["report", "manifest", "samples", "quality"]
                .iter()
                .all(|k| oracle.parity_inputs.contains_key(*k)),
        "expected four parity bindings",
    )?;
    for reference in oracle.parity_inputs.values() {
        bind(reference, root)?;
    }
    require(!oracle.implementation.is_empty(), "missing implementation")?;
    for source in &oracle.implementation {
        let reference: FileRef =
            serde_json::from_value(json!({"path":source["path"], "sha256":source["sha256"]}))?;
        require(
            source["symbol"].as_str().is_some_and(|s| !s.is_empty()),
            "missing implementation symbol",
        )?;
        bind(&reference, root)?;
        require(
            reference.sha256 != oracle_ref.sha256,
            "implementation cannot certify itself",
        )?;
    }
    Ok(())
}

fn pointer<'a>(raw: &'a Value, path: &str) -> DynResult<&'a Value> {
    require(
        path.starts_with('/'),
        "measurement needs a nonempty JSON pointer",
    )?;
    raw.pointer(path)
        .ok_or_else(|| format!("missing raw measurement {path}").into())
}

fn positive(raw: &Value, path: &str) -> DynResult<u64> {
    pointer(raw, path)?
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or_else(|| format!("expected positive observed counter {path}").into())
}

fn observation(
    side: &str,
    path: &Path,
    bytes: &[u8],
    raw: &Value,
    oracle: &Oracle,
) -> DynResult<Value> {
    let plan = oracle.runs.get(side).ok_or("missing raw side")?;
    require(
        digest(bytes) == plan.raw_sha256,
        "raw input SHA256 mismatch",
    )?;
    require(
        pointer(raw, &plan.completed)? == true && pointer(raw, &plan.exit_code)? == 0,
        "raw run did not complete successfully",
    )?;
    let pid = pointer(raw, &plan.process_id)?;
    let pid = match pid {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        _ => return Err("invalid process identity".into()),
    };
    require(!pid.is_empty(), "empty process identity")?;
    Ok(
        json!({"side":side, "process_id":pid, "completed":true, "exit_code":0,
        "dispatch_count":positive(raw, &plan.dispatch_count)?, "observed_cases":positive(raw, &plan.observed_cases)?,
        "raw_report":file_ref(path, bytes)?}),
    )
}

fn number(value: &Value) -> DynResult<f64> {
    value
        .as_f64()
        .filter(|n| n.is_finite())
        .ok_or_else(|| "expected finite numeric observation".into())
}

fn values(raw: &Value, path: &str) -> DynResult<Vec<f64>> {
    let value = pointer(raw, path)?;
    match value {
        Value::Array(v) => v.iter().map(number).collect(),
        _ => Ok(vec![number(value)?]),
    }
}

fn compare(name: &str, plan: &CheckPlan, ours: &Value, ninfer: &Value) -> DynResult<Value> {
    if let Some(reason) = &plan.incomplete_reason {
        require(
            !reason.trim().is_empty() && plan.cases.is_empty(),
            "incomplete checks need a reason and no invented cases",
        )?;
        return Ok(json!({"name":name,"completed":false,"passed":false,
            "ours_observations":0,"ninfer_observations":0,"reason":reason}));
    }
    require(
        !plan.domain.trim().is_empty()
            && !plan.procedure.trim().is_empty()
            && !plan.cases.is_empty(),
        "missing comparison domain, procedure or cases",
    )?;
    require(
        plan.error_bound.is_finite() && plan.error_bound >= 0.0,
        "invalid predeclared error bound",
    )?;
    let mut max_error = 0.0_f64;
    let mut ratio = 0.0_f64;
    let mut observations = 0_usize;
    for case in &plan.cases {
        let a = values(ours, &case.ours)?;
        let b = values(ninfer, &case.ninfer)?;
        require(
            !case.expected.is_empty() && a.len() == case.expected.len() && b.len() == a.len(),
            "oracle and raw observation domains differ",
        )?;
        for ((a, b), expected) in a.iter().zip(&b).zip(&case.expected) {
            require(expected.is_finite(), "nonfinite oracle observation")?;
            max_error = max_error
                .max((a - expected).abs())
                .max((b - expected).abs());
        }
        observations = observations
            .checked_add(a.len())
            .ok_or("observation count overflow")?;
        let a = number(pointer(ours, &case.ours_cost)?)?;
        let b = number(pointer(ninfer, &case.ninfer_cost)?)?;
        require(a > 0.0 && b > 0.0, "nonpositive measured cost/throughput")?;
        let cost = match plan.direction {
            Direction::Cost => a / b,
            Direction::Throughput => b / a,
        };
        require(
            cost.is_finite() && cost > 0.0 && max_error.is_finite(),
            "comparison overflow or underflow",
        )?;
        ratio = ratio.max(cost);
    }
    Ok(
        json!({"name":name, "passed": max_error <= plan.error_bound && ratio <= 1.0,
        "ours_observations":observations, "ninfer_observations":observations,
        "max_error":max_error, "error_bound":plan.error_bound, "cost_ratio":ratio}),
    )
}
