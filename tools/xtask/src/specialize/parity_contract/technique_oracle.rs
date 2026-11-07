//! CPU-only generator of the `ninfer-technique-comparison-v1` oracle consumed by
//! `technique-runtime-report`, from a predeclared plan plus actual file bytes.
use super::require;
use crate::command::{DynResult, print_json};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::{Component, Path, PathBuf},
};

const PLAN_SCHEMA: &str = "ninfer-technique-oracle-plan-v1";
const PIN: &str = "2c94555b8a74c3feff25df8a50b767c22961e559";
const MODEL: &str = "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";
/// C2 ROOT file names written by `parity-run` (`execute.rs`), keyed as the reducer expects.
const PARITY_FILES: [(&str, &str); 4] = [
    ("report", "parity.json"),
    ("manifest", "manifest.json"),
    ("samples", "samples.json"),
    ("quality", "quality.json"),
];
/// Same literal inventory as `verify-techniques.sh` and `technique_runtime.rs`; the
/// tests tie it to both.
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
const RUN_POINTERS: [&str; 5] = [
    "process_id",
    "completed",
    "exit_code",
    "dispatch_count",
    "observed_cases",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    row: String,
    implementation: Vec<Source>,
    runs: BTreeMap<String, BTreeMap<String, String>>,
    checks: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    repo_path: String,
    symbol: String,
}

struct Inputs<'a> {
    row: &'a str,
    ours: &'a Path,
    ninfer: &'a Path,
    plan: &'a Path,
    parity_root: &'a Path,
    source_root: &'a Path,
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let [
        rf,
        row,
        of,
        ours,
        nf,
        ninfer,
        pf,
        plan,
        rootf,
        root,
        out,
        output,
    ] = args
    else {
        return Err("usage: technique-oracle-gen --row ID --ours JSON --ninfer JSON --plan PLAN.json --parity-root DIR --output NEW_JSON".into());
    };
    require(
        rf == "--row"
            && of == "--ours"
            && nf == "--ninfer"
            && pf == "--plan"
            && rootf == "--parity-root"
            && out == "--output",
        "wrong technique-oracle-gen flags",
    )?;
    let source_root = crate::repo_consistency::repo_root()?;
    let bytes = generate(&Inputs {
        row,
        ours: Path::new(ours),
        ninfer: Path::new(ninfer),
        plan: Path::new(plan),
        parity_root: Path::new(root),
        source_root: &source_root,
    })?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    print_json(&json!({"output": output, "sha256": digest(&bytes)}))
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn read(path: &Path) -> DynResult<Vec<u8>> {
    fs::read(path).map_err(|error| format!("read {}: {error}", path.display()).into())
}

fn file_ref(path: &Path) -> DynResult<(Value, String)> {
    let bytes = read(path)?;
    let canonical = fs::canonicalize(path)?;
    let canonical = canonical.to_str().ok_or("non-UTF8 evidence path")?;
    require(
        !canonical.contains(['\n', '\r', '\t']),
        "invalid evidence path",
    )?;
    let sha = digest(&bytes);
    Ok((json!({"path": canonical, "sha256": sha}), sha))
}

fn generate(inputs: &Inputs) -> DynResult<Vec<u8>> {
    let (_, mechanism, names) = INVENTORY
        .iter()
        .find(|(id, name, _)| inputs.row == *id || inputs.row == *name)
        .ok_or("unknown technique row")?;
    let plan_bytes = read(inputs.plan)?;
    let plan: Plan = serde_json::from_slice(&plan_bytes)?;
    require(plan.schema == PLAN_SCHEMA, "wrong oracle plan schema")?;
    require(
        plan.row == inputs.row || plan.row == *mechanism,
        "plan is declared for a different row",
    )?;
    validate_checks(&plan.checks, names)?;
    let runs = runs(&plan, inputs)?;
    let parity_inputs = parity_inputs(inputs.parity_root)?;
    let (implementation, digests) = implementation(&plan.implementation, inputs.source_root)?;
    require(
        !digests.contains(&digest(&plan_bytes)),
        "implementation cannot certify itself: source bytes equal the oracle plan",
    )?;
    let evidence_root = fs::canonicalize(inputs.parity_root)?;
    let oracle = json!({"schema": "ninfer-technique-comparison-v1", "mechanism": mechanism,
        "reference_head": PIN, "model_sha256": MODEL, "evidence_root": evidence_root,
        "parity_inputs": parity_inputs, "implementation": implementation, "runs": runs,
        "checks": plan.checks});
    let mut bytes = serde_json::to_vec_pretty(&oracle)?;
    bytes.push(b'\n');
    require(
        !digests.contains(&digest(&bytes)),
        "implementation cannot certify itself: source bytes equal the oracle",
    )?;
    Ok(bytes)
}

fn validate_checks(checks: &Map<String, Value>, names: &str) -> DynResult<()> {
    let required: Vec<_> = names.split_whitespace().collect();
    if let Some(name) = checks.keys().find(|n| !required.contains(&n.as_str())) {
        return Err(format!("plan check {name} is not required for this row").into());
    }
    if let Some(name) = required.iter().find(|n| !checks.contains_key(**n)) {
        return Err(format!("plan omits required check {name}").into());
    }
    require(
        checks.values().all(Value::is_object),
        "every predeclared check must be an object",
    )
}

fn runs(plan: &Plan, inputs: &Inputs) -> DynResult<Value> {
    require(
        plan.runs.len() == 2 && plan.runs.contains_key("ours") && plan.runs.contains_key("ninfer"),
        "plan must declare exactly the ours and ninfer runs",
    )?;
    let ours = read(inputs.ours)?;
    let ninfer = read(inputs.ninfer)?;
    require(
        digest(&ours) != digest(&ninfer),
        "raw sides must be distinct",
    )?;
    let mut runs = Map::new();
    for (side, bytes) in [("ours", ours), ("ninfer", ninfer)] {
        let raw: Value = serde_json::from_slice(&bytes)?;
        let pointers = &plan.runs[side];
        require(
            pointers.len() == RUN_POINTERS.len(),
            "run plan must declare exactly the five raw pointers",
        )?;
        let mut run = Map::new();
        run.insert("raw_sha256".into(), json!(digest(&bytes)));
        for key in RUN_POINTERS {
            let pointer = pointers
                .get(key)
                .ok_or_else(|| format!("{side} run plan omits {key}"))?;
            require(
                pointer.starts_with('/') && raw.pointer(pointer).is_some(),
                &format!("{side} raw report lacks {key} at {pointer:?}"),
            )?;
            run.insert(key.into(), json!(pointer));
        }
        runs.insert(side.into(), Value::Object(run));
    }
    Ok(Value::Object(runs))
}

fn parity_inputs(root: &Path) -> DynResult<Value> {
    require(
        root.is_absolute() && root.is_dir(),
        "parity root must be an existing absolute directory",
    )?;
    let mut inputs = Map::new();
    for (key, name) in PARITY_FILES {
        inputs.insert(key.into(), file_ref(&root.join(name))?.0);
    }
    Ok(Value::Object(inputs))
}

fn repo_file(root: &Path, repo_path: &str) -> DynResult<PathBuf> {
    let relative = Path::new(repo_path);
    require(
        !repo_path.is_empty()
            && relative
                .components()
                .all(|c| matches!(c, Component::Normal(_))),
        "implementation repo_path must be a plain repository-relative path",
    )?;
    Ok(root.join(relative))
}

fn implementation(sources: &[Source], root: &Path) -> DynResult<(Vec<Value>, Vec<String>)> {
    require(!sources.is_empty(), "plan declares no implementation")?;
    let mut entries = Vec::with_capacity(sources.len());
    let mut digests = Vec::with_capacity(sources.len());
    for source in sources {
        require(
            !source.symbol.trim().is_empty(),
            "missing implementation symbol",
        )?;
        let (mut reference, sha) = file_ref(&repo_file(root, &source.repo_path)?)?;
        reference["symbol"] = json!(source.symbol);
        entries.push(reference);
        digests.push(sha);
    }
    Ok((entries, digests))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::unique_temp_dir;

    struct Fixture {
        root: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let root = unique_temp_dir("technique-oracle");
            for dir in ["parity", "src/owner", "runs"] {
                fs::create_dir_all(root.join(dir)).unwrap();
            }
            for (_, name) in PARITY_FILES {
                fs::write(root.join("parity").join(name), format!("{{\"{name}\":1}}")).unwrap();
            }
            fs::write(root.join("src/owner/select.rs"), b"fn select() {}").unwrap();
            let side = |pid: &str| {
                json!({"process_id": pid, "completed": true, "exit_code": 0, "dispatch_count": 4,
                    "observed_cases": 1, "out": [1.0, 2.0], "cost": 5.0})
            };
            for (name, pid) in [("ours.json", "11"), ("ninfer.json", "12")] {
                fs::write(root.join("runs").join(name), side(pid).to_string()).unwrap();
            }
            Self { root }
        }

        fn plan(&self, row: &str, names: &str) -> Value {
            let check = json!({"domain": "two outputs", "procedure": "abs error, cost ratio",
                "error_bound": 0.0, "direction": "cost", "cases": [{"ours": "/out", "ninfer": "/out",
                "expected": [1.0, 2.0], "ours_cost": "/cost", "ninfer_cost": "/cost"}]});
            let pointers: BTreeMap<_, _> =
                RUN_POINTERS.iter().map(|k| (*k, format!("/{k}"))).collect();
            let checks: Map<_, _> = names
                .split_whitespace()
                .map(|n| (n.to_owned(), check.clone()))
                .collect();
            json!({"schema": PLAN_SCHEMA, "row": row,
                "implementation": [{"repo_path": "src/owner/select.rs", "symbol": "select"}],
                "runs": {"ours": pointers, "ninfer": pointers}, "checks": checks})
        }

        fn generate(&self, row: &str, plan: &Value) -> DynResult<Vec<u8>> {
            let plan_path = self.root.join(format!("{row}-plan.json"));
            fs::write(&plan_path, serde_json::to_vec_pretty(plan)?)?;
            generate(&Inputs {
                row,
                ours: &self.root.join("runs/ours.json"),
                ninfer: &self.root.join("runs/ninfer.json"),
                plan: &plan_path,
                parity_root: &self.root.join("parity"),
                source_root: &self.root,
            })
        }

        fn path(&self, name: &str) -> String {
            self.root.join(name).display().to_string()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.root).unwrap();
        }
    }

    #[test]
    fn every_generated_oracle_is_accepted_by_the_runtime_reducer() {
        let fixture = Fixture::new();
        for (row, mechanism, names) in INVENTORY {
            let oracle = fixture.generate(row, &fixture.plan(row, names)).unwrap();
            let oracle_path = fixture.path(&format!("{row}-oracle.json"));
            fs::write(&oracle_path, &oracle).unwrap();
            let report_path = fixture.path(&format!("{row}-runtime.json"));
            let args = [
                "--row",
                row,
                "--ours",
                &fixture.path("runs/ours.json"),
                "--ninfer",
                &fixture.path("runs/ninfer.json"),
                "--oracle",
                &oracle_path,
                "--output",
                &report_path,
            ]
            .map(String::from);
            super::super::technique_runtime::run(&args).unwrap();
            let report: Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
            assert_eq!(report["mechanism"], *mechanism);
            assert_eq!(report["result"], "matched");
            assert_eq!(report["implementation"][0]["symbol"], "select");
            let parity = &report["parity_inputs"]["report"]["sha256"];
            assert_eq!(report["parity_report_sha256"], *parity);
        }
    }

    #[test]
    fn rejects_check_outside_the_row_inventory() {
        let fixture = Fixture::new();
        let mut plan = fixture.plan("draft-fc", "operator resources throughput");
        plan["checks"]["numerics"] = plan["checks"]["operator"].clone();
        let error = fixture.generate("draft-fc", &plan).unwrap_err();
        assert!(error.to_string().contains("numerics is not required"));
        let mut plan = fixture.plan("draft-fc", "operator resources throughput");
        plan["checks"].as_object_mut().unwrap().remove("resources");
        assert!(fixture.generate("draft-fc", &plan).is_err());
    }

    #[test]
    fn rejects_missing_file_and_implementation_equal_to_oracle_source() {
        let fixture = Fixture::new();
        let plan = fixture.plan("draft-fc", "operator resources throughput");
        fs::remove_file(fixture.root.join("parity/samples.json")).unwrap();
        let error = fixture.generate("draft-fc", &plan).unwrap_err();
        assert!(error.to_string().contains("samples.json"));
        fs::write(fixture.root.join("parity/samples.json"), b"[]").unwrap();

        let mut plan = fixture.plan("draft-fc", "operator resources throughput");
        plan["implementation"][0]["repo_path"] = json!("draft-fc-plan.json");
        let error = fixture.generate("draft-fc", &plan).unwrap_err();
        assert!(error.to_string().contains("cannot certify itself"));

        plan["implementation"][0]["repo_path"] = json!("../outside.rs");
        assert!(fixture.generate("draft-fc", &plan).is_err());
    }

    #[test]
    fn rejects_raw_report_without_declared_pointer() {
        let fixture = Fixture::new();
        let mut plan = fixture.plan("draft-fc", "operator resources throughput");
        plan["runs"]["ninfer"]["dispatch_count"] = json!("/configured");
        let error = fixture.generate("draft-fc", &plan).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("ninfer raw report lacks dispatch_count")
        );
    }

    #[test]
    fn inventory_matches_verify_techniques_script() {
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/verify-techniques.sh",
        );
        let text = fs::read_to_string(script).unwrap();
        let start = text.find("inventory='").unwrap() + "inventory='".len();
        let end = start + text[start..].find('\'').unwrap();
        let rows: Vec<Value> = serde_json::from_str(&text[start..end]).unwrap();
        assert_eq!(rows.len(), INVENTORY.len());
        for (row, (_, mechanism, names)) in rows.iter().zip(INVENTORY) {
            assert_eq!(row["mechanism"], *mechanism);
            let checks: Vec<_> = row["checks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap())
                .collect();
            assert_eq!(checks, names.split_whitespace().collect::<Vec<_>>());
        }
    }

    #[test]
    fn committed_plans_parse_and_declare_exactly_their_rows_checks() {
        let plans = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/technique-plans",
        );
        for (row, _, names) in INVENTORY {
            let bytes = fs::read(plans.join(format!("{row}.json"))).unwrap();
            let plan: Plan = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(plan.schema, "ninfer-technique-oracle-plan-v1", "{row}");
            assert_eq!(plan.row, *row);
            let mut declared: Vec<_> = plan.checks.keys().map(String::as_str).collect();
            let mut required: Vec<_> = names.split_whitespace().collect();
            declared.sort_unstable();
            required.sort_unstable();
            assert_eq!(declared, required, "{row}");
            assert!(!plan.implementation.is_empty(), "{row}");
        }
    }
}
