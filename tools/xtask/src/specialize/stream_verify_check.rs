use crate::command::{DynResult, print_json};
use mesh_specialize::{
    kernels::stream_verify_check::VerifyDepth,
    packages::qwen3_8_27b::stream_verify_check::{self, MAX_PROMPT_TOKENS},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const USAGE: &str = "usage: xtask specialize qwen-stream-verify-check --artifact PATH --tokens COMMA_IDS --depth 1|4 --ptx PATH --device ORDINAL --output NEW_FILE";

#[derive(Debug)]
struct Request<'a> {
    artifact: &'a Path,
    tokens: Vec<u32>,
    depth: VerifyDepth,
    ptx: &'a Path,
    device: i32,
    output: &'a Path,
}

impl<'a> Request<'a> {
    fn parse(args: &'a [String]) -> DynResult<Self> {
        let [
            artifact_flag,
            artifact,
            tokens_flag,
            tokens,
            depth_flag,
            depth,
            ptx_flag,
            ptx,
            device_flag,
            device,
            output_flag,
            output,
        ] = args
        else {
            return Err(USAGE.into());
        };
        if [
            artifact_flag.as_str(),
            tokens_flag.as_str(),
            depth_flag.as_str(),
            ptx_flag.as_str(),
            device_flag.as_str(),
            output_flag.as_str(),
        ] != [
            "--artifact",
            "--tokens",
            "--depth",
            "--ptx",
            "--device",
            "--output",
        ] {
            return Err(
                format!("stream verify flags must follow documented order; {USAGE}").into(),
            );
        }
        let tokens = tokens
            .split(',')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        if !(1..=MAX_PROMPT_TOKENS).contains(&tokens.len()) {
            return Err(
                format!("stream verify requires 1..={MAX_PROMPT_TOKENS} prompt tokens").into(),
            );
        }
        let depth = VerifyDepth::try_from(depth.parse::<usize>()?)?;
        let device: i32 = device.parse()?;
        if device < 0 || [artifact, ptx, output].iter().any(|path| path.is_empty()) {
            return Err(
                "stream verify request requires nonempty paths and a nonnegative device".into(),
            );
        }
        Ok(Self {
            artifact: Path::new(artifact),
            tokens,
            depth,
            ptx: Path::new(ptx),
            device,
            output: Path::new(output),
        })
    }
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let request = Request::parse(args)?;
    let passed = super::native_mtp_report::retain(
        request.output,
        json!({
            "artifact_path": request.artifact, "ptx_path": request.ptx,
            "device": request.device, "depth": request.depth.get(),
            "prompt_tokens": request.tokens.len(),
        }),
        || {
            let ptx = fs::read_to_string(request.ptx)?;
            if !ptx.contains(".target sm_120a") || ptx.contains('\0') {
                return Err("stream verify request requires SM120a PTX without NUL bytes".into());
            }
            let mut report = stream_verify_check::run(stream_verify_check::Request {
                artifact: request.artifact,
                ptx: &ptx,
                device: request.device,
                tokens: &request.tokens,
                depth: request.depth,
            })?;
            report["ptx_sha256"] = json!(hex::encode(Sha256::digest(ptx.as_bytes())));
            Ok(report)
        },
    )?;
    print_json(&json!({"output": request.output, "all_passed": passed}))?;
    if !passed {
        return Err("stream verify check failed; inspect saved report".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid() -> Vec<String> {
        [
            "--artifact",
            "model",
            "--tokens",
            "1,2,3",
            "--depth",
            "4",
            "--ptx",
            "ptx",
            "--device",
            "2",
            "--output",
            "report",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    #[test]
    fn request_parses_when_flags_are_ordered() {
        let args = valid();
        let request = Request::parse(&args).unwrap();
        assert_eq!(request.artifact, Path::new("model"));
        assert_eq!(request.tokens, [1, 2, 3]);
        assert_eq!(request.depth, VerifyDepth::Four);
        assert_eq!(request.ptx, Path::new("ptx"));
        assert_eq!(request.device, 2);
        assert_eq!(request.output, Path::new("report"));
    }

    #[test]
    fn request_rejects_when_flags_values_or_shape_are_invalid() {
        for (index, value) in [
            (0, "--tokens"),
            (2, "--artifact"),
            (4, "--wrong"),
            (6, "--wrong"),
            (8, "--wrong"),
            (10, "--wrong"),
            (3, ""),
            (3, "1,,2"),
            (3, "x"),
            (5, "2"),
            (5, "0"),
            (5, "five"),
            (9, "-1"),
            (9, "2147483648"),
            (1, ""),
            (7, ""),
            (11, ""),
        ] {
            let mut args = valid();
            args[index] = value.into();
            assert!(Request::parse(&args).is_err(), "{index} {value:?}");
        }
        let args = valid();
        assert!(Request::parse(&args[..10]).is_err());
        let mut extra = valid();
        extra.push("extra".into());
        assert!(Request::parse(&extra).is_err());
    }

    #[test]
    fn request_rejects_prompts_longer_than_the_check_bound() {
        let mut args = valid();
        args[3] = vec!["1"; MAX_PROMPT_TOKENS + 1].join(",");
        assert!(Request::parse(&args).is_err());
    }
}
