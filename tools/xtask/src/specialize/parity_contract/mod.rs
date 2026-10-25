mod collect;
pub mod model;
mod quality;
mod statistics;
mod validate;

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

pub use validate::validate;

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
