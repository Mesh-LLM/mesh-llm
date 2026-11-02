use super::*;
use crate::command::unique_temp_dir;

struct Fixture {
    root: std::path::PathBuf,
    oracle: Value,
}

impl Fixture {
    fn new(cost: f64) -> Self {
        let root = unique_temp_dir("technique-runtime");
        fs::create_dir(&root).unwrap();
        let ours = json!({"pid": "ours-42", "done":true, "exit":0, "dispatches":2,
            "cases":1, "output":[1.0, 2.0], "cost":cost});
        let ninfer = json!({"pid": "ninfer-43", "done":true, "exit":0, "dispatches":3,
            "cases":1, "output":[1.0, 2.0], "cost":10.0});
        for (name, value) in [("ours.json", ours), ("ninfer.json", ninfer)] {
            fs::write(root.join(name), serde_json::to_vec(&value).unwrap()).unwrap();
        }
        fs::write(root.join("source.rs"), b"implementation bytes").unwrap();
        let reference =
            |name: &str| json!({"path":name, "sha256":digest(&fs::read(root.join(name)).unwrap())});
        let mut parity = json!({});
        for name in ["report", "manifest", "samples", "quality"] {
            fs::write(root.join(name), b"{}").unwrap();
            parity[name] = reference(name);
        }
        let run = |name: &str| {
            json!({"raw_sha256":reference(name)["sha256"],
            "process_id":"/pid", "completed":"/done", "exit_code":"/exit",
            "dispatch_count":"/dispatches", "observed_cases":"/cases"})
        };
        let check = json!({"domain":"two retained operator outputs", "procedure":"absolute error against independent expected outputs; worst-case cost ratio",
            "error_bound":0.0, "direction":"cost", "cases":[{"ours":"/output", "ninfer":"/output",
                "expected":[1.0,2.0], "ours_cost":"/cost", "ninfer_cost":"/cost"}]});
        let oracle = json!({"schema":"ninfer-technique-comparison-v1", "mechanism":"Draft FC",
            "reference_head":PIN, "model_sha256":MODEL, "evidence_root":root,
            "parity_inputs":parity, "implementation":[{"path":"source.rs",
                "sha256":reference("source.rs")["sha256"], "symbol":"dispatch"}],
            "runs":{"ours":run("ours.json"), "ninfer":run("ninfer.json")},
            "checks":{"operator":check, "resources":check, "throughput":check}});
        Self { root, oracle }
    }

    fn assemble(&self) -> DynResult<Value> {
        let path = self.root.join("oracle.json");
        fs::write(&path, serde_json::to_vec(&self.oracle)?)?;
        super::assemble(
            "draft-fc",
            &self.root.join("ours.json"),
            &self.root.join("ninfer.json"),
            &path,
        )
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.root).unwrap();
    }
}

#[test]
fn matched_when_measured_costs_and_outputs_match() {
    let fixture = Fixture::new(10.0);
    let report = fixture.assemble().unwrap();
    assert_eq!(report["result"], "matched");
    assert_eq!(report["checks"][0]["ours_observations"], 2);
    assert_eq!(report["runs"][0]["dispatch_count"], 2);
    let reference: FileRef =
        serde_json::from_value(report["runs"][0]["raw_report"].clone()).unwrap();
    bind(&reference, &fixture.root).unwrap();
}

#[test]
fn superior_when_measured_cost_is_lower() {
    let fixture = Fixture::new(9.0);
    let report = fixture.assemble().unwrap();
    assert_eq!(report["result"], "superior");
}

#[test]
fn missing_observation_is_incomplete_not_matched_or_inferior() {
    let mut fixture = Fixture::new(9.0);
    fixture.oracle["checks"]["operator"]["cases"] = json!([]);
    fixture.oracle["checks"]["operator"]["incomplete_reason"] = json!("no device observation");
    let report = fixture.assemble().unwrap();
    assert_eq!(report["result"], "incomplete");
    assert_eq!(report["checks"][0]["completed"], false);
    assert_eq!(report["checks"][0]["ours_observations"], 0);
}

#[test]
fn incomplete_reason_cannot_hide_measured_cases() {
    let mut fixture = Fixture::new(9.0);
    fixture.oracle["checks"]["operator"]["incomplete_reason"] = json!("unobserved");
    assert!(fixture.assemble().is_err());
}

#[test]
fn inferior_when_measured_cost_is_higher() {
    let fixture = Fixture::new(10.1);
    let report = fixture.assemble().unwrap();
    assert_eq!(report["result"], "inferior");
    assert_eq!(report["checks"][0]["passed"], false);
}

#[test]
fn inferior_when_independent_expected_values_disagree() {
    let mut fixture = Fixture::new(9.0);
    fixture.oracle["checks"]["operator"]["cases"][0]["expected"][0] = json!(3.0);
    let report = fixture.assemble().unwrap();
    assert_eq!(report["result"], "inferior");
    assert_eq!(report["checks"][0]["max_error"], 2.0);
}

#[test]
fn throughput_is_inverted_before_cost_comparison() {
    let mut fixture = Fixture::new(9.0);
    for check in fixture.oracle["checks"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        check["direction"] = json!("throughput");
    }
    let report = fixture.assemble().unwrap();
    assert_eq!(report["result"], "inferior");
}

#[test]
fn rejects_tampered_input_hash() {
    let mut fixture = Fixture::new(10.0);
    fixture.oracle["runs"]["ours"]["raw_sha256"] = json!("0".repeat(64));
    let error = fixture.assemble().unwrap_err();
    assert!(error.to_string().contains("raw input SHA256 mismatch"));
}

#[test]
fn rejects_tampered_implementation_bytes() {
    let fixture = Fixture::new(10.0);
    fs::write(fixture.root.join("source.rs"), b"altered").unwrap();
    let error = fixture.assemble().unwrap_err();
    assert!(error.to_string().contains("evidence SHA256 mismatch"));
}

#[test]
fn rejects_missing_side() {
    let mut fixture = Fixture::new(10.0);
    fixture.oracle["runs"]
        .as_object_mut()
        .unwrap()
        .remove("ninfer");
    let error = fixture.assemble().unwrap_err();
    assert!(error.to_string().contains("exactly two raw sides"));
}

#[test]
fn rejects_missing_observed_counter() {
    let mut fixture = Fixture::new(10.0);
    fixture.oracle["runs"]["ninfer"]["dispatch_count"] = json!("/configured-not-observed");
    let error = fixture.assemble().unwrap_err();
    assert!(error.to_string().contains("missing raw measurement"));
}

#[test]
fn cli_saves_inferior_and_returns_failure_without_overwriting() {
    let fixture = Fixture::new(10.1);
    fixture.assemble().unwrap();
    let output = fixture.root.join("runtime.json");
    let args = [
        "--row".into(),
        "draft-fc".into(),
        "--ours".into(),
        fixture.root.join("ours.json").display().to_string(),
        "--ninfer".into(),
        fixture.root.join("ninfer.json").display().to_string(),
        "--oracle".into(),
        fixture.root.join("oracle.json").display().to_string(),
        "--output".into(),
        output.display().to_string(),
    ];
    let error = run(&args).unwrap_err();
    assert!(error.to_string().contains("inferior"));
    let saved: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(saved["result"], "inferior");
    assert!(run(&args).is_err());
}
