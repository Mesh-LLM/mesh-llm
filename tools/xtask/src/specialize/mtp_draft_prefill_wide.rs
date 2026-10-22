use crate::command::{DynResult, print_json};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const USAGE: &str = "usage: xtask specialize mtp-draft-prefill-wide-check --artifact PATH --ptx PATH --device ORDINAL --output NEW_FILE";

struct Request<'a> {
    artifact: &'a Path,
    ptx: &'a Path,
    device: i32,
    output: &'a Path,
}

impl<'a> Request<'a> {
    fn parse(args: &'a [String]) -> DynResult<Self> {
        let [
            artifact_flag,
            artifact,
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
            ptx_flag.as_str(),
            device_flag.as_str(),
            output_flag.as_str(),
        ] != ["--artifact", "--ptx", "--device", "--output"]
        {
            return Err(USAGE.into());
        }
        let device: i32 = device.parse()?;
        if device < 0 || [artifact, ptx, output].iter().any(|path| path.is_empty()) {
            return Err(USAGE.into());
        }
        Ok(Self {
            artifact: Path::new(artifact),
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
            "artifact_path": request.artifact, "ptx_path": request.ptx, "device": request.device,
        }),
        || {
            let ptx = fs::read_to_string(request.ptx)?;
            let mut report = mesh_specialize::kernels::mtp_draft_prefill_wide_check::run(
                request.artifact,
                &ptx,
                request.device,
            )?;
            report["ptx_sha256"] = json!(hex::encode(Sha256::digest(ptx.as_bytes())));
            Ok(report)
        },
    )?;
    print_json(&json!({"output": request.output, "all_passed": passed}))?;
    if !passed {
        return Err("wide Q8 draft prefill check failed; inspect saved report".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| (*word).to_owned()).collect()
    }

    #[test]
    fn request_parses_ordered_flags() {
        let args = args(&[
            "--artifact",
            "model",
            "--ptx",
            "ptx",
            "--device",
            "1",
            "--output",
            "report",
        ]);
        let request = Request::parse(&args).unwrap();
        assert_eq!(request.artifact, Path::new("model"));
        assert_eq!(request.ptx, Path::new("ptx"));
        assert_eq!(request.device, 1);
        assert_eq!(request.output, Path::new("report"));
    }

    #[test]
    fn request_rejects_bad_flags_device_or_paths() {
        let valid = args(&[
            "--artifact",
            "model",
            "--ptx",
            "ptx",
            "--device",
            "0",
            "--output",
            "report",
        ]);
        for (index, value) in [(0, "--ptx"), (2, "--wrong"), (5, "-1"), (5, "x"), (1, "")] {
            let mut bad = valid.clone();
            bad[index] = value.into();
            assert!(Request::parse(&bad).is_err());
        }
        assert!(Request::parse(&valid[..6]).is_err());
    }
}
