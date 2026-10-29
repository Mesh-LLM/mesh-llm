//! One NInfer job: run the pinned adapter, then publish receipts bound to this PID.
use super::{load, model::*, require, validate};
use crate::command::DynResult;
use std::{fs, path::Path, process::Command};

const ARGS: [&str; 9] = [
    "--manifest",
    "--profile",
    "--input-tokens",
    "--pair",
    "--pair-position",
    "--artifact",
    "--adapter",
    "--library-path",
    "--output",
];

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let values = flags(args)?;
    let [
        manifest_path,
        profile,
        input_tokens,
        pair,
        position,
        artifact,
        adapter,
        libraries,
        output,
    ] = values;
    require(
        [artifact, adapter, libraries, output]
            .iter()
            .all(|path| Path::new(path).is_absolute()),
        "NInfer artifact, adapter, library, and output paths must be absolute",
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
        .ok_or("NInfer cell is outside manifest")?;
    fs::create_dir(output)?;
    let tokens = format!("{output}/prompt.u32");
    fs::write(&tokens, encode(&cell.prompt_token_ids))?;
    let report = format!("{output}/adapter-report.json");
    let status = Command::new(adapter)
        .args(adapter_args(cell, artifact, &tokens, &report)?)
        .env_clear()
        .env("LD_LIBRARY_PATH", libraries)
        .env("CUDA_VISIBLE_DEVICES", "0")
        .stdout(fs::File::create(format!("{output}/adapter.stdout"))?)
        .stderr(fs::File::create(format!("{output}/adapter.stderr"))?)
        .status()?;
    require(status.success(), "pinned NInfer adapter failed")?;
    let receipts = format!("{output}/receipts");
    super::ninfer::run(&[
        "--manifest".into(),
        manifest_path.clone(),
        "--profile".into(),
        profile.clone(),
        "--input-tokens".into(),
        input_tokens.clone(),
        "--pair".into(),
        pair.clone(),
        "--pair-position".into(),
        position.clone(),
        "--adapter-report".into(),
        report,
        "--process-id".into(),
        std::process::id().to_string(),
        "--output".into(),
        receipts.clone(),
    ])?;
    for name in ["warmup.json", "measured.json"] {
        fs::rename(format!("{receipts}/{name}"), format!("{output}/{name}"))?;
    }
    fs::remove_dir(receipts)?;
    Ok(())
}

fn flags(args: &[String]) -> DynResult<[&String; 9]> {
    require(
        args.len() == ARGS.len() * 2 && args.iter().step_by(2).map(String::as_str).eq(ARGS),
        "usage: parity-bench-ninfer --manifest FILE --profile PROFILE --input-tokens N --pair N --pair-position N --artifact ABS --adapter ABS --library-path ABS --output NEW_DIRECTORY",
    )?;
    let values: Vec<&String> = args.iter().skip(1).step_by(2).collect();
    Ok(values.try_into().map_err(|_| "flag count mismatch")?)
}

fn encode(tokens: &[u32]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect()
}

fn adapter_args(cell: &Cell, artifact: &str, tokens: &str, report: &str) -> DynResult<Vec<String>> {
    let depth = cell.resolved.mtp_depth;
    let warmup = match depth {
        0 => 2,
        1 => 3,
        4 => 6,
        _ => return Err("invalid MTP depth".into()),
    };
    let pairs: [(&str, String); 16] = [
        ("--artifact", artifact.into()),
        ("--tokens", tokens.into()),
        ("--device", "0".into()),
        ("--max-context", cell.resolved.capacity.to_string()),
        ("--prefill-chunk", cell.resolved.chunk_rows.to_string()),
        ("--kv", cell.resolved.kv.clone()),
        ("--speculation", depth.to_string()),
        ("--proposal-head", cell.resolved.head.clone()),
        ("--output-tokens", cell.output_tokens.to_string()),
        ("--warmup-output-tokens", warmup.to_string()),
        ("--temperature", "0".into()),
        ("--seed", "1".into()),
        (
            "--allow-prefix-reuse",
            cell.resolved.allow_prefix_identity.to_string(),
        ),
        ("--stop", "none".into()),
        ("--warmup", "1".into()),
        ("--repetitions", "1".into()),
    ];
    let mut args: Vec<String> = pairs
        .into_iter()
        .flat_map(|(flag, value)| [flag.to_string(), value])
        .collect();
    args.extend(["--output".to_string(), report.to_string()]);
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_tokens_encode_little_endian_u32() {
        assert_eq!(encode(&[1, 0x0102_0304]), vec![1, 0, 0, 0, 4, 3, 2, 1]);
    }

    #[test]
    fn rejects_missing_reordered_or_extra_flags() {
        assert!(run(&[]).is_err());
        let mut args: Vec<String> = ARGS
            .iter()
            .flat_map(|flag| [flag.to_string(), "/x".to_string()])
            .collect();
        args.swap(0, 2);
        assert!(flags(&args).is_err());
        args.swap(0, 2);
        args.push("--extra".into());
        assert!(flags(&args).is_err());
    }
}
