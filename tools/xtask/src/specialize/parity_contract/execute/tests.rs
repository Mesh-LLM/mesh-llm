use super::*;
mod admission;
mod collection;
mod receipts;
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};

static SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct Sandbox(PathBuf);

impl Sandbox {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "parity-execute-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(fs::canonicalize(path).unwrap())
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn fixture(root: &Path) -> (Manifest, Plan) {
    let (mut manifest, _) = super::super::tests::fixture();
    let executable = std::env::current_exe().unwrap();
    let hash = hex::encode(Sha256::digest(fs::read(&executable).unwrap()));
    for build in manifest.builds.values_mut() {
        build.executable_sha256 = hash.clone();
    }
    let mut jobs = Vec::new();
    for cell in &manifest.cells {
        for pair in 0..manifest.pairs {
            let sides = if pair.is_multiple_of(2) {
                [Side::Ours, Side::Ninfer]
            } else {
                [Side::Ninfer, Side::Ours]
            };
            for (position, side) in sides.into_iter().enumerate() {
                let receipt_directory = root.join(format!("job-{}", jobs.len()));
                jobs.push(Job {
                    executable: executable.clone(),
                    args: vec![receipt_directory.to_str().unwrap().into()],
                    env: Vec::new(),
                    cell: cell.key.clone(),
                    side,
                    pair,
                    pair_position: u8::try_from(position).unwrap(),
                    receipt_directory,
                });
            }
        }
    }
    (
        manifest,
        Plan {
            schema: PLAN_SCHEMA.into(),
            jobs,
        },
    )
}

fn child_job(job: &mut Job, mode: &str) {
    job.args = vec![
        "--exact".into(),
        "specialize::parity_contract::execute::tests::producer_child".into(),
        "--ignored".into(),
        "--nocapture".into(),
        "--skip".into(),
        job.receipt_directory.to_str().unwrap().into(),
    ];
    job.env = vec![
        ("PARITY_TEST_MODE".into(), mode.into()),
        (
            "PARITY_TEST_OUTPUT".into(),
            job.receipt_directory.to_str().unwrap().into(),
        ),
    ];
}

// This child never supplies qualifying benchmark data. It exercises only failure evidence.
#[test]
#[ignore = "explicit subprocess fixture"]
fn producer_child() {
    let mode = std::env::var("PARITY_TEST_MODE").unwrap();
    let output = PathBuf::from(std::env::var("PARITY_TEST_OUTPUT").unwrap());
    fs::create_dir(&output).unwrap();
    save_json(
        &output.join("raw.json"),
        &serde_json::json!({"observed": true}),
    )
    .unwrap();
    if mode == "malformed" {
        save_json(
            &output.join("warmup.json"),
            &serde_json::json!({"invalid": true}),
        )
        .unwrap();
    }
    if mode == "receipts" {
        let mut sample: Sample =
            serde_json::from_str(&std::env::var("PARITY_TEST_SAMPLE").unwrap()).unwrap();
        for (name, receipt) in [
            ("warmup.json", &mut sample.warmup),
            ("measured.json", &mut sample.measured),
        ] {
            let side = match receipt.side {
                Side::Ours => "ours",
                Side::Ninfer => "ninfer",
            };
            receipt.process_id = format!("{side}-{}", std::process::id());
            save_json(&output.join(name), receipt).unwrap();
        }
    }
    if mode == "failure" {
        panic!("intentional subprocess failure");
    }
    assert!(
        std::env::vars_os().all(|(key, _)| !key.to_string_lossy().starts_with("MESH_SPECIALIZE_"))
    );
}

#[test]
fn nonzero_child_keeps_streams_status_and_raw_without_fabricating_receipts() {
    let sandbox = Sandbox::new();
    let (manifest, mut plan) = fixture(&sandbox.0);
    let job = &mut plan.jobs[0];
    child_job(job, "failure");
    fs::create_dir(sandbox.0.join("attempts")).unwrap();
    let mut attempts = Vec::new();
    // When an actual Rust test subprocess fails, its evidence remains observable.
    launch(&sandbox.0, 0, 0, job, &manifest, &mut attempts).unwrap();
    assert!(!attempts[0].success);
    assert!(attempts[0].exit_code.is_some_and(|code| code != 0));
    assert!(sandbox.0.join("attempts/0000/stdout").is_file());
    assert!(sandbox.0.join("attempts/0000/stderr").is_file());
    assert!(sandbox.0.join("attempts/0000/status.json").is_file());
    assert!(job.receipt_directory.join("raw.json").is_file());
    assert!(!job.receipt_directory.join("measured.json").exists());
    assert!(verify_receipts(job, 0, &manifest, &attempts[0]).is_err());
}

#[test]
fn zero_exit_missing_or_malformed_receipts_cannot_qualify() {
    for mode in ["missing", "malformed"] {
        let sandbox = Sandbox::new();
        let output = sandbox.0.join("run");
        let (manifest, mut plan) = fixture(&output);
        child_job(&mut plan.jobs[0], mode);
        for (name, value) in [
            ("manifest.json", serde_json::to_value(&manifest).unwrap()),
            ("commands.json", serde_json::to_value(&plan).unwrap()),
            ("quality.json", serde_json::json!([])),
        ] {
            save_json(&sandbox.0.join(name), &value).unwrap();
        }
        let args = [
            "--manifest",
            sandbox.0.join("manifest.json").to_str().unwrap(),
            "--commands",
            sandbox.0.join("commands.json").to_str().unwrap(),
            "--quality",
            sandbox.0.join("quality.json").to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
        ]
        .map(String::from);
        // When the producer exits zero without valid receipts, the saved gate stays incomplete.
        assert!(run(&args).is_err());
        let status: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("runner-status.json")).unwrap()).unwrap();
        let parity: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("parity.json")).unwrap()).unwrap();
        assert_eq!(status["complete"], false);
        assert_eq!(status["attempts"].as_array().unwrap().len(), 1);
        assert_eq!(status["attempts"][0]["exit_code"], 0);
        assert_eq!(status["attempts"][0]["observed_pair_position"], 0);
        assert_eq!(parity["complete"], false);
        assert_eq!(parity["verdict"], "INCOMPLETE");
        assert!(!output.join("samples.json").exists());
        assert_eq!(fs::read_dir(output.join("collector")).unwrap().count(), 0);
    }
}

#[test]
fn existing_output_is_never_overwritten() {
    let sandbox = Sandbox::new();
    let sentinel = sandbox.0.join("parity.json");
    save_json(&sentinel, &123).unwrap();
    let args = [
        "--manifest",
        "missing",
        "--commands",
        "missing",
        "--quality",
        "missing",
        "--output",
        sandbox.0.to_str().unwrap(),
    ]
    .map(String::from);
    assert!(run(&args).is_err());
    assert_eq!(fs::read(&sentinel).unwrap(), b"123\n");
}

#[test]
fn failed_spawn_preserves_attempt_error_and_empty_streams() {
    let sandbox = Sandbox::new();
    let (mut manifest, mut plan) = fixture(&sandbox.0);
    let executable = sandbox.0.join("not-an-executable");
    save_json(&executable, &false).unwrap();
    plan.jobs[0].executable = executable.clone();
    manifest
        .builds
        .get_mut(&Side::Ours)
        .unwrap()
        .executable_sha256 = hex::encode(Sha256::digest(fs::read(executable).unwrap()));
    fs::create_dir(sandbox.0.join("attempts")).unwrap();
    let mut attempts = Vec::new();
    assert!(launch(&sandbox.0, 0, 0, &plan.jobs[0], &manifest, &mut attempts).is_err());
    assert_eq!(attempts.len(), 1);
    assert!(attempts[0].error.is_some());
    assert!(attempts[0].process_id.is_none());
    assert!(attempts[0].exit_code.is_none());
    assert_eq!(
        fs::read(sandbox.0.join("attempts/0000/stdout")).unwrap(),
        b""
    );
    assert_eq!(
        fs::read(sandbox.0.join("attempts/0000/stderr")).unwrap(),
        b""
    );
}
