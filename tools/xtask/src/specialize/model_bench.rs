use crate::command::{DynResult, print_json};
use mesh_specialize::{kernels::ModelBenchRequest, packages::qwen3_8_27b::model_benchmark};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    time::Instant,
};

const USAGE: &str = "usage: xtask specialize qwen-model-bench --artifact PATH --tokens COMMA_IDS|@FILE --output-tokens 2..512 --repetitions 1..3 --ptx PATH --device ORDINAL --output NEW_FILE [--capacity N]";

fn parse_args(args: &[String]) -> DynResult<(&[String], Option<usize>)> {
    let (base, capacity) = match args {
        [base @ .., flag, value] if flag == "--capacity" => (base, Some(value.parse::<usize>()?)),
        _ => (args, None),
    };
    if base.len() != 14 {
        return Err(USAGE.into());
    }
    if base.iter().step_by(2).map(String::as_str).ne([
        "--artifact",
        "--tokens",
        "--output-tokens",
        "--repetitions",
        "--ptx",
        "--device",
        "--output",
    ]) {
        return Err("benchmark flags must follow documented order".into());
    }
    Ok((base, capacity))
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let (args, capacity) = parse_args(args)?;
    let [
        _,
        artifact,
        _,
        tokens,
        _,
        output_tokens,
        _,
        repetitions,
        _,
        ptx_path,
        _,
        device,
        _,
        output,
    ] = args
    else {
        return Err(USAGE.into());
    };
    // `@PATH` reads the comma list from a file: a 32K-token list exceeds Linux's
    // 128 KiB per-argument limit.
    let tokens = match tokens.strip_prefix('@') {
        Some(path) => fs::read_to_string(path)?,
        None => tokens.clone(),
    };
    let tokens = tokens
        .trim()
        .split(',')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    let request = ModelBenchRequest {
        tokens: &tokens,
        output_tokens: output_tokens.parse()?,
        repetitions: repetitions.parse()?,
        capacity,
    };
    let device = device.parse()?;
    let ptx = fs::read_to_string(ptx_path)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let started = Instant::now();
    let result = model_benchmark::run(Path::new(artifact), &ptx, device, &request);
    let failed = result.is_err();
    let mut report =
        result.unwrap_or_else(|error| json!({"completed":false,"error":format!("{error:#}")}));
    report["harness_elapsed_seconds"] = json!(started.elapsed().as_secs_f64());
    report["artifact_path"] = json!(artifact);
    report["ptx_sha256"] = json!(hex::encode(Sha256::digest(ptx.as_bytes())));
    serde_json::to_writer_pretty(&mut file, &report)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    print_json(&json!({"output":output,"completed":!failed}))?;
    if failed {
        return Err("model benchmark failed; inspect saved report".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_args;

    fn valid() -> Vec<String> {
        [
            "--artifact",
            "model",
            "--tokens",
            "@tokens",
            "--output-tokens",
            "256",
            "--repetitions",
            "1",
            "--ptx",
            "ptx",
            "--device",
            "0",
            "--output",
            "report",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    #[test]
    fn args_preserve_original_order_when_capacity_is_omitted() {
        let args = valid();
        let parsed = parse_args(&args).unwrap();
        assert_eq!(parsed, (args.as_slice(), None));
    }

    #[test]
    fn args_parse_capacity_when_trailing_option_is_explicit() {
        let mut args = valid();
        args.extend(["--capacity", "40960"].map(String::from));
        let (base, capacity) = parse_args(&args).unwrap();
        assert_eq!(base, valid());
        assert_eq!(capacity, Some(40_960));
    }

    #[test]
    fn args_reject_when_capacity_suffix_is_malformed() {
        for suffix in [
            vec!["--capacity"],
            vec!["--capacity", ""],
            vec!["--capacity", "many"],
            vec!["--capacity", "-1"],
            vec!["--capacity", "1.5"],
            vec!["--capacity", "18446744073709551616"],
            vec!["--unknown", "40960"],
            vec!["--capacity=40960"],
            vec!["--capacity", "40960", "--capacity", "40960"],
            vec!["--capacity", "40960", "extra"],
        ] {
            let mut args = valid();
            args.extend(suffix.iter().copied().map(String::from));
            let result = parse_args(&args);
            assert!(result.is_err(), "{suffix:?}");
        }
    }

    #[test]
    fn args_reject_when_original_flags_are_reordered_or_replaced() {
        for index in (0..14).step_by(2) {
            let mut args = valid();
            args[index] = "--capacity".into();
            let result = parse_args(&args);
            assert!(result.is_err());
        }
        let mut args = valid();
        args.swap(0, 2);
        let result = parse_args(&args);
        assert!(result.is_err());
    }

    #[test]
    fn args_reject_when_capacity_precedes_output() {
        let mut args = valid();
        args.splice(12..12, ["--capacity", "40960"].map(String::from));
        let result = parse_args(&args);
        assert!(result.is_err());
    }
}
