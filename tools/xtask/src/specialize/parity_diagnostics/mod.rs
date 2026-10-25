//! Offline export of the same prepared PTX bytes used by the driver.

pub(super) mod manifest;
#[cfg(test)]
mod tests;

use crate::command::DynResult;
use manifest::{EntryHeader, ExportManifest, JitRequest, Ledger};
use mesh_specialize::kernels::ptx_diagnostics::{TRANSFORM_VERSION, prepare_ptx};
use sha2::{Digest, Sha256};
use std::{ffi::CString, fs, path::Path};

const USAGE: &str =
    "usage: xtask specialize parity-ptx --ptx FILE --output NEW_DIRECTORY [--register-limit N]";

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let (base, register_limit) = match args {
        [base @ .., flag, value] if flag == "--register-limit" => {
            (base, Some(value.parse::<u32>()?))
        }
        _ => (args, None),
    };
    let [ptx_flag, ptx, output_flag, output] = base else {
        return Err(USAGE.into());
    };
    if ptx_flag != "--ptx" || output_flag != "--output" {
        return Err(USAGE.into());
    }
    export(Path::new(ptx), Path::new(output), register_limit)
}

fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn prepare_export(raw: &str, register_limit: Option<u32>) -> DynResult<(String, ExportManifest)> {
    // Match loader ordering: register admission, four transforms, CString boundary.
    let jit = JitRequest::new(register_limit)?;
    let transformed = prepare_ptx(raw)?;
    CString::new(transformed.as_bytes())
        .map_err(|error| format!("PTX contains an interior NUL: {error}"))?;
    let report = ExportManifest {
        schema: "ninfer-ptx-export-v1".into(),
        transform_version: TRANSFORM_VERSION.into(),
        raw_sha256: sha256(raw.as_bytes()),
        transformed_sha256: sha256(transformed.as_bytes()),
        raw_bytes: raw.len(),
        transformed_bytes: transformed.len(),
        entries: entry_headers(&transformed),
        requested_jit: jit,
        cuda_loaded: false,
        ledger: Ledger { rows: Vec::new() },
    };
    report.ledger.validate()?;
    Ok((transformed, report))
}

fn export(ptx: &Path, output: &Path, register_limit: Option<u32>) -> DynResult<()> {
    let raw = fs::read_to_string(ptx)?;
    let (transformed, report) = prepare_export(&raw, register_limit)?;
    // create_dir, not create_dir_all: never overwrite or merge an earlier receipt.
    fs::create_dir(output)?;
    fs::write(output.join("raw.ptx"), raw.as_bytes())?;
    fs::write(output.join("transformed.ptx"), transformed.as_bytes())?;
    fs::write(
        output.join("manifest.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

/// Lexical inventory of emitted entry headers, not an additional PTX validator.
/// Preserve header text, including unknown directives and duplicates, verbatim.
fn entry_headers(ptx: &str) -> Vec<EntryHeader> {
    let mut entries = Vec::new();
    for tail in ptx.split(".entry ").skip(1) {
        let Some((name, parameters)) = tail.split_once('(') else {
            continue;
        };
        let Some((_, header)) = parameters.split_once(')') else {
            continue;
        };
        let Some((directives, _)) = header.split_once('{') else {
            continue;
        };
        entries.push(EntryHeader {
            entry: name.trim().into(),
            header_after_parameters: directives.into(),
        });
    }
    entries
}
