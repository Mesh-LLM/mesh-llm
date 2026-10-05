use crate::command::{DynResult, print_json};
use mesh_specialize::{
    kernels::stream_verify_check::{VerifyDepth, speculation::OutputTokens},
    packages::qwen3_8_27b::stream_speculation::{self, MAX_PROMPT_TOKENS},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const USAGE: &str = "usage: xtask specialize qwen-native-mtp-stream-spec --artifact PATH --tokens COMMA_IDS --depth 1|4 --output-tokens N --ptx PATH --device ORDINAL --output NEW_FILE";

const FLAGS: [&str; 7] = [
    "--artifact",
    "--tokens",
    "--depth",
    "--output-tokens",
    "--ptx",
    "--device",
    "--output",
];

#[derive(Debug)]
struct Request<'a> {
    artifact: &'a Path,
    tokens: Vec<u32>,
    depth: VerifyDepth,
    output_tokens: OutputTokens,
    ptx: &'a Path,
    device: i32,
    output: &'a Path,
}

impl<'a> Request<'a> {
    fn parse(args: &'a [String]) -> DynResult<Self> {
        let (pairs, []) = args.as_chunks::<2>() else {
            return Err(USAGE.into());
        };
        if pairs.len() != FLAGS.len() {
            return Err(USAGE.into());
        }
        if pairs.iter().map(|[flag, _]| flag.as_str()).ne(FLAGS) {
            return Err(
                format!("stream speculation flags must follow documented order; {USAGE}").into(),
            );
        }
        let [artifact, tokens, depth, output_tokens, ptx, device, output] =
            std::array::from_fn(move |index| pairs[index][1].as_str());
        let tokens = tokens
            .split(',')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        if !(1..=MAX_PROMPT_TOKENS).contains(&tokens.len()) {
            return Err(
                format!("stream speculation requires 1..={MAX_PROMPT_TOKENS} prompt tokens")
                    .into(),
            );
        }
        let depth = VerifyDepth::try_from(depth.parse::<usize>()?)?;
        let output_tokens = OutputTokens::try_from(output_tokens.parse::<usize>()?)?;
        let device: i32 = device.parse()?;
        if device < 0 || [artifact, ptx, output].iter().any(|path| path.is_empty()) {
            return Err(
                "stream speculation request requires nonempty paths and a nonnegative device"
                    .into(),
            );
        }
        Ok(Self {
            artifact: Path::new(artifact),
            tokens,
            depth,
            output_tokens,
            ptx: Path::new(ptx),
            device,
            output: Path::new(output),
        })
    }
}

/// Saves the report even when the run fails. Exits nonzero only when the run
/// errored; unequal tokens are recorded in the report and still exit zero.
pub(super) fn run(args: &[String]) -> DynResult<()> {
    let request = Request::parse(args)?;
    let mut completed = false;
    let passed = super::native_mtp_report::retain(
        request.output,
        json!({
            "artifact_path": request.artifact, "ptx_path": request.ptx,
            "device": request.device, "depth": request.depth.get(),
            "output_tokens": request.output_tokens.get(),
            "prompt_tokens": request.tokens.len(),
        }),
        || {
            let ptx = fs::read_to_string(request.ptx)?;
            if !ptx.contains(".target sm_120a") || ptx.contains('\0') {
                return Err(
                    "stream speculation request requires SM120a PTX without NUL bytes".into(),
                );
            }
            let mut report = stream_speculation::run(stream_speculation::Request {
                artifact: request.artifact,
                ptx: &ptx,
                device: request.device,
                tokens: &request.tokens,
                depth: request.depth,
                output_tokens: request.output_tokens,
            })?;
            report["ptx_sha256"] = json!(hex::encode(Sha256::digest(ptx.as_bytes())));
            completed = report.get("error").is_none();
            Ok(report)
        },
    )?;
    print_json(&json!({
        "output": request.output, "completed": completed, "all_passed": passed,
    }))?;
    if !completed {
        return Err("stream speculation run failed; inspect saved report".into());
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
            "--output-tokens",
            "64",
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
        assert_eq!(request.output_tokens.get(), 64);
        assert_eq!(request.ptx, Path::new("ptx"));
        assert_eq!(request.device, 2);
        assert_eq!(request.output, Path::new("report"));
    }

    #[test]
    fn request_rejects_when_flags_values_or_shape_are_invalid() {
        for (index, value) in [
            (0, "--tokens"),
            (2, "--artifact"),
            (4, "--output-tokens"),
            (6, "--depth"),
            (8, "--wrong"),
            (10, "--wrong"),
            (12, "--wrong"),
            (3, ""),
            (3, "1,,2"),
            (3, "x"),
            (5, "2"),
            (5, "0"),
            (5, "five"),
            (7, "1"),
            (7, "513"),
            (7, "-4"),
            (7, "many"),
            (11, "-1"),
            (11, "2147483648"),
            (1, ""),
            (9, ""),
            (13, ""),
        ] {
            let mut args = valid();
            args[index] = value.into();
            assert!(Request::parse(&args).is_err(), "{index} {value:?}");
        }
        let args = valid();
        assert!(Request::parse(&args[..12]).is_err());
        let mut extra = valid();
        extra.push("extra".into());
        assert!(Request::parse(&extra).is_err());
    }

    #[test]
    fn request_accepts_output_token_bounds() {
        for value in ["2", "512"] {
            let mut args = valid();
            args[7] = value.into();
            assert!(Request::parse(&args).is_ok(), "{value}");
        }
    }

    #[test]
    fn request_rejects_prompts_longer_than_the_check_bound() {
        let mut args = valid();
        args[3] = vec!["1"; MAX_PROMPT_TOKENS + 1].join(",");
        assert!(Request::parse(&args).is_err());
    }
}
