mod bench;
mod collect;
mod execute;
pub mod model;
mod ninfer;
mod ninfer_bench;
mod peak_memory;
mod quality;
mod raw;
mod raw_report;
mod statistics;
mod technique_oracle;
mod technique_raw;
mod technique_runtime;
mod validate;

#[cfg(test)]
mod identity_tests;
#[cfg(test)]
mod pin_tests;
#[cfg(test)]
mod tests;

use crate::command::DynResult;
use model::*;
use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};

pub(super) fn run_technique_runtime(args: &[String]) -> DynResult<()> {
    technique_runtime::run(args)
}

pub(super) fn run_technique_oracle(args: &[String]) -> DynResult<()> {
    technique_oracle::run(args)
}

pub(super) fn run_technique_raw(args: &[String]) -> DynResult<()> {
    technique_raw::run(args)
}

pub(super) fn run_bench(args: &[String]) -> DynResult<()> {
    bench::run(args)
}

pub(super) fn run_bench_ninfer(args: &[String]) -> DynResult<()> {
    ninfer_bench::run(args)
}

pub(super) fn run_import_ninfer(args: &[String]) -> DynResult<()> {
    ninfer::run(args)
}

pub(super) fn run_execute(args: &[String]) -> DynResult<()> {
    execute::run(args)
}
pub use validate::validate;

pub(super) fn run_raw(args: &[String]) -> DynResult<()> {
    let [mf, manifest, rf, report, lf, launch, of, output] = args else {
        return Err("usage: parity-import-ours --manifest FILE --raw-report FILE --launch FILE --output NEW_DIRECTORY".into());
    };
    require(
        mf == "--manifest" && rf == "--raw-report" && lf == "--launch" && of == "--output",
        "wrong parity-import-ours flags",
    )?;
    let manifest: Manifest = load(manifest)?;
    validate::manifest(&manifest)?;
    let launch: raw_report::Launch = load(launch)?;
    let bytes = fs::read(report)?;
    require(
        hex::encode(Sha256::digest(&bytes)) == launch.raw_sha256,
        "raw report differs from process launch digest",
    )?;
    let report_directory = Path::new(report)
        .parent()
        .ok_or("raw report has no parent")?;
    let report: raw_report::RawReport = serde_json::from_slice(&bytes)?;
    let cell = manifest
        .cells
        .iter()
        .find(|cell| cell.key == launch.cell)
        .ok_or("launch cell is outside manifest")?;
    let receipts = raw::receipts(&report, cell, &manifest, &launch)?;
    fs::create_dir(output)?;
    for (name, mut receipt) in ["warmup.json", "measured.json"].into_iter().zip(receipts) {
        peak_memory::import(report_directory, report.process_id, &mut receipt)?;
        write_new(
            Path::new(output)
                .join(name)
                .to_str()
                .ok_or("non-UTF8 output path")?,
            &receipt,
        )?;
    }
    Ok(())
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let [mf, manifest, sf, samples, qf, quality, of, output] = args else {
        return Err(
            "usage: parity-gate --manifest FILE --samples FILE --quality FILE --output NEW_FILE"
                .into(),
        );
    };
    require(
        mf == "--manifest" && sf == "--samples" && qf == "--quality" && of == "--output",
        "wrong parity-gate flags",
    )?;
    let manifest: Manifest = load(manifest)?;
    let samples: Vec<Sample> = load(samples)?;
    let quality: Vec<QualityRow> = load(quality)?;
    let report = validate(&manifest, &samples, &quality)?;
    write_new(output, &report)?;
    require(
        report.verdict == Verdict::Pass,
        "parity gate is FAIL or INCOMPLETE; see saved report",
    )
}

pub(super) fn run_collect(args: &[String]) -> DynResult<()> {
    let [mf, manifest, rf, receipts, of, output] = args else {
        return Err(
            "usage: parity-collect --manifest FILE --receipts DIRECTORY --output NEW_FILE".into(),
        );
    };
    require(
        mf == "--manifest" && rf == "--receipts" && of == "--output",
        "wrong parity-collect flags",
    )?;
    let manifest: Manifest = load(manifest)?;
    validate::manifest(&manifest)?;
    let samples = collect::collect(&manifest, Path::new(receipts))?;
    // Validate every join before producing a sample bundle. Coverage is adjudicated by the gate.
    for sample in &samples {
        let cell = manifest
            .cells
            .iter()
            .find(|c| c.key == sample.measured.cell)
            .ok_or("unknown sample cell")?;
        collect::validate_sample(sample, cell, &manifest)?;
    }
    write_new(output, &samples)
}

fn load<T: DeserializeOwned>(path: &str) -> DynResult<T> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn write_new(path: &str, value: &impl Serialize) -> DynResult<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(&bytes)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}

fn require(condition: bool, message: &str) -> DynResult<()> {
    if condition {
        Ok(())
    } else {
        Err(message.into())
    }
}

fn is_hash(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn token_sha256(tokens: &[u32]) -> String {
    let mut hash = Sha256::new();
    for token in tokens {
        hash.update(token.to_le_bytes());
    }
    hex::encode(hash.finalize())
}
