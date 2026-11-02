//! Run one native benchmark and publish its observed request receipts in-process.
use super::{load, model::*, raw, raw_report, require, validate, write_new};
use crate::command::DynResult;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let [
        mf,
        manifest_path,
        pf,
        profile,
        nf,
        input_tokens,
        pairf,
        pair,
        positionf,
        position,
        af,
        artifact,
        ptxf,
        ptx,
        of,
        output,
    ] = args
    else {
        return Err("usage: parity-bench-ours --manifest FILE --profile PROFILE --input-tokens N --pair N --pair-position N --artifact ABS_PATH --ptx ABS_PATH --output NEW_DIRECTORY".into());
    };
    require(
        [mf, pf, nf, pairf, positionf, af, ptxf, of]
            .into_iter()
            .map(String::as_str)
            .eq([
                "--manifest",
                "--profile",
                "--input-tokens",
                "--pair",
                "--pair-position",
                "--artifact",
                "--ptx",
                "--output",
            ]),
        "wrong parity-bench-ours flags",
    )?;
    require(
        [artifact, ptx, output]
            .iter()
            .all(|path| Path::new(path).is_absolute()),
        "benchmark artifact, PTX, and output paths must be absolute",
    )?;
    let manifest: Manifest = load(manifest_path)?;
    validate::manifest(&manifest)?;
    let key = ScenarioKey {
        profile: serde_json::from_value(serde_json::Value::String(profile.clone()))?,
        input_tokens: input_tokens.parse()?,
    };
    let cell = manifest
        .cells
        .iter()
        .find(|cell| cell.key == key)
        .ok_or("benchmark cell is outside manifest")?;
    let pair = pair.parse::<usize>()?;
    let position = position.parse::<u8>()?;
    require(
        pair < manifest.pairs && position == u8::from(!pair.is_multiple_of(2)),
        "benchmark pair or observed launch position is invalid",
    )?;
    fs::create_dir(output)?;
    let build = manifest
        .builds
        .get(&Side::Ours)
        .ok_or("missing ours build")?;
    super::peak_memory::measure(
        std::process::id(),
        &build.gpu_uuid,
        Path::new(output),
        || benchmark(cell, (artifact, ptx), output),
    )?;
    let bytes = fs::read(Path::new(output).join("raw.json"))?;
    let report: raw_report::RawReport = serde_json::from_slice(&bytes)?;
    let launch = raw_report::Launch {
        cell: key,
        pair,
        pair_position: position,
        exit_code: 0,
        raw_sha256: hex::encode(Sha256::digest(&bytes)),
    };
    let receipts = raw::receipts(&report, cell, &manifest, &launch)?;
    write_new(
        &format!("{output}/launch.json"),
        &serde_json::json!({
            "cell":launch.cell,"pair":launch.pair,"pair_position":launch.pair_position,
            "exit_code":launch.exit_code,"raw_sha256":launch.raw_sha256,
        }),
    )?;
    for (name, mut receipt) in ["warmup.json", "measured.json"].into_iter().zip(receipts) {
        super::peak_memory::import(Path::new(output), report.process_id, &mut receipt)?;
        write_new(&format!("{output}/{name}"), &receipt)?;
    }
    Ok(())
}

fn benchmark(cell: &Cell, inputs: (&str, &str), output: &str) -> DynResult<()> {
    let (artifact, ptx) = inputs;
    let tokens = cell
        .prompt_token_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let arguments = [
        "--artifact".into(),
        artifact.into(),
        "--tokens".into(),
        tokens,
        "--output-tokens".into(),
        cell.output_tokens.to_string(),
        "--repetitions".into(),
        "1".into(),
        "--ptx".into(),
        ptx.into(),
        "--device".into(),
        "0".into(),
        "--output".into(),
        format!("{output}/raw.json"),
        "--capacity".into(),
        cell.resolved.capacity.to_string(),
    ];
    super::super::model_bench::run(&arguments)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_arguments_and_relative_inputs_fail_before_model_access() {
        assert!(run(&[]).is_err());
        let args = [
            "--manifest",
            "missing",
            "--profile",
            "bf16-off",
            "--input-tokens",
            "106",
            "--pair",
            "0",
            "--pair-position",
            "0",
            "--artifact",
            "relative",
            "--ptx",
            "/missing",
            "--output",
            "/missing",
        ]
        .map(String::from);
        assert!(
            run(&args)
                .unwrap_err()
                .to_string()
                .contains("paths must be absolute")
        );
    }
}
