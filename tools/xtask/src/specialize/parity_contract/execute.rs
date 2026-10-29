//! Explicit, serial contract producers. No command text is interpreted by a shell.
use super::{collect, model::*, require, validate, write_new};
use crate::command::DynResult;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
mod admission;
mod receipts;
use admission::{admit, verify_executable};
use receipts::verify_receipts;

#[cfg(test)]
mod tests;

const PLAN_SCHEMA: &str = "ninfer-parity-commands-v1";

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    jobs: Vec<Job>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Job {
    executable: PathBuf,
    args: Vec<String>,
    env: Vec<(String, String)>,
    cell: ScenarioKey,
    side: Side,
    pair: usize,
    pair_position: u8,
    receipt_directory: PathBuf,
}

#[derive(Serialize)]
struct Attempt {
    job_index: usize,
    observed_pair_position: u8,
    process_id: Option<u32>,
    exit_code: Option<i32>,
    status: Option<String>,
    success: bool,
    error: Option<String>,
}

#[derive(Serialize)]
struct RunnerStatus<'a> {
    schema: &'static str,
    complete: bool,
    attempts: &'a [Attempt],
    error: Option<String>,
}

#[derive(Serialize)]
struct ParityReport {
    complete: bool,
    #[serde(flatten)]
    gate: GateReport,
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let [mf, manifest, cf, commands, qf, quality, of, output] = args else {
        return Err("usage: parity-run --manifest FILE --commands FILE --quality FILE --output NEW_DIRECTORY".into());
    };
    require(
        mf == "--manifest" && cf == "--commands" && qf == "--quality" && of == "--output",
        "wrong parity-run flags",
    )?;
    // Never write into an existing run. Canonicalize only after exclusive creation.
    fs::create_dir(output)?;
    let root = fs::canonicalize(output)?;
    let mut attempts = Vec::new();
    let mut claim = Claim::DiagnosticEvidenceOnly;
    let mut identity = None;
    let result = execute(
        &root,
        manifest,
        commands,
        quality,
        &mut claim,
        &mut identity,
        &mut attempts,
    );
    let error = result.as_ref().err().map(ToString::to_string);
    let gate = match result {
        Ok(gate) => gate,
        Err(error) => GateReport {
            schema: SCHEMA.into(),
            claim,
            speculative_identity: identity,
            speculative_identity_comparisons: Vec::new(),
            verdict: Verdict::Incomplete,
            statistics_verified: super::statistics::VERIFIED,
            incomplete: vec![error.to_string()],
            failures: Vec::new(),
            metrics: Vec::new(),
        },
    };
    let report = ParityReport {
        complete: gate.claim == Claim::FinalEngineParity && gate.verdict == Verdict::Pass,
        gate,
    };
    save_json(&root.join("parity.json"), &report)?;
    save_json(
        &root.join("runner-status.json"),
        &RunnerStatus {
            schema: PLAN_SCHEMA,
            complete: report.complete,
            attempts: &attempts,
            error: error.or_else(|| {
                (!report.complete).then(|| "gate did not qualify final engine parity".into())
            }),
        },
    )?;
    require(
        report.complete,
        "parity gate is FAIL or INCOMPLETE; see parity.json",
    )
}

fn execute(
    root: &Path,
    manifest_path: &str,
    commands_path: &str,
    quality_path: &str,
    claim: &mut Claim,
    identity: &mut Option<SpeculativeIdentity>,
    attempts: &mut Vec<Attempt>,
) -> DynResult<GateReport> {
    let manifest: Manifest = archive_input(root, "manifest.json", manifest_path)?;
    *claim = manifest.claim;
    *identity = Some(manifest.speculative_identity);
    validate::manifest(&manifest)?;
    let plan: Plan = archive_input(root, "commands.json", commands_path)?;
    let quality: Vec<QualityRow> = archive_input(root, "quality.json", quality_path)?;
    admit(&manifest, &plan, root)?;
    let collector = root.join("collector");
    fs::create_dir(&collector)?;
    fs::create_dir(root.join("attempts"))?;
    for (index, job) in plan.jobs.iter().enumerate() {
        // Admission requires adjacent pairs; this is the actual serial launch slot.
        let observed = u8::try_from(index % 2)?;
        launch(root, index, observed, job, &manifest, attempts)?;
        verify_receipts(
            job,
            observed,
            &manifest,
            attempts.last().ok_or("missing attempt")?,
        )?;
        require(
            attempts.last().is_some_and(|a| a.success),
            "producer exited unsuccessfully",
        )?;
        for name in ["warmup", "measured"] {
            copy_new(
                &job.receipt_directory.join(format!("{name}.json")),
                &collector.join(format!("{index:04}-{name}.json")),
            )?;
        }
    }
    let samples = collect::collect(&manifest, &collector)?;
    save_json(&root.join("samples.json"), &samples)?;
    validate::validate(&manifest, &samples, &quality)
}

fn archive_input<T: serde::de::DeserializeOwned>(
    root: &Path,
    name: &str,
    source: &str,
) -> DynResult<T> {
    let bytes = fs::read(source)?;
    let mut file = new_file(&root.join(name))?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn launch(
    root: &Path,
    index: usize,
    observed: u8,
    job: &Job,
    manifest: &Manifest,
    attempts: &mut Vec<Attempt>,
) -> DynResult<()> {
    let directory = root.join("attempts").join(format!("{index:04}"));
    fs::create_dir(&directory)?;
    save_json(&directory.join("command.json"), job)?;
    let mut attempt = Attempt {
        job_index: index,
        observed_pair_position: observed,
        process_id: None,
        exit_code: None,
        status: None,
        success: false,
        error: None,
    };
    let result = (|| -> DynResult<()> {
        verify_executable(job, manifest)?;
        let parent = job
            .receipt_directory
            .parent()
            .ok_or("missing receipt parent")?;
        fs::create_dir_all(parent)?;
        require(
            fs::canonicalize(parent)? == parent,
            "receipt parent contains a symlink",
        )?;
        require(
            fs::symlink_metadata(&job.receipt_directory).is_err(),
            "receipt directory appeared before launch",
        )?;
        let mut command = Command::new(&job.executable);
        // Only the explicit env vector reaches the child, including specialization keys.
        command
            .env_clear()
            .envs(job.env.iter().map(|(key, value)| (key, value)))
            .args(&job.args)
            .current_dir(root)
            .stdin(Stdio::null())
            .stdout(new_file(&directory.join("stdout"))?)
            .stderr(new_file(&directory.join("stderr"))?);
        let mut child = command.spawn()?;
        attempt.process_id = Some(child.id());
        let status = child.wait()?;
        attempt.exit_code = status.code();
        attempt.success = status.success();
        attempt.status = Some(status.to_string());
        Ok(())
    })();
    if let Err(error) = &result {
        attempt.error = Some(error.to_string());
    }
    save_json(&directory.join("status.json"), &attempt)?;
    attempts.push(attempt);
    result
}

fn new_file(path: &Path) -> io::Result<File> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

fn copy_new(source: &Path, destination: &Path) -> DynResult<()> {
    let mut input = File::open(source)?;
    let mut output = new_file(destination)?;
    io::copy(&mut input, &mut output)?;
    output.sync_all()?;
    Ok(())
}

fn save_json(path: &Path, value: &impl Serialize) -> DynResult<()> {
    write_new(path.to_str().ok_or("non-UTF8 output path")?, value)
}
