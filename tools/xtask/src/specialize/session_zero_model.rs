use crate::command::{DynResult, print_json};
use serde_json::json;
use std::{fs, path::Path};

const USAGE: &str = "usage: xtask specialize session-zero-model-check --artifact PATH --ptx PATH --device N --output NEW_FILE";

pub(super) fn run(args: &[String]) -> DynResult<()> {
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
    if device < 0 || [artifact, ptx, output].iter().any(|p| p.is_empty()) {
        return Err(USAGE.into());
    }
    let passed = super::native_mtp_report::retain(
        Path::new(output),
        json!({"artifact_path": artifact, "ptx_path": ptx, "device": device}),
        || {
            let text = fs::read_to_string(ptx)?;
            if !text.contains(".target sm_120a") || text.contains('\0') {
                return Err(
                    "session zero model check requires SM120a PTX without NUL bytes".into(),
                );
            }
            Ok(mesh_specialize::kernels::session_zero_check::model(
                Path::new(artifact),
                &text,
                device,
            )?)
        },
    )?;
    print_json(&json!({"output": output, "all_passed": passed}))?;
    if !passed {
        return Err("MTP session zero model check failed; inspect retained report".into());
    }
    Ok(())
}
