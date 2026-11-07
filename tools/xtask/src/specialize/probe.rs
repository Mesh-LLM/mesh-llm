use crate::command::{DynResult, print_json};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::Write,
};

pub(super) fn run(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::nvfp4_probe)
}

pub(super) fn instructions(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::instruction_probe)
}

pub(super) fn workloads(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::workload_probe)
}

pub(super) fn workload_check(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::workload_check)
}

pub(super) fn candidate_fp8_add(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::candidate_checks::fp8_add)
}

fn vector_io_options(args: &[String]) -> DynResult<(&[String], Option<&str>)> {
    match args {
        [_, _, _, _, _, _] => Ok((args, None)),
        [_, _, _, _, _, _, flag, path] if flag == "--control-ptx" && !path.is_empty() => {
            Ok((&args[..6], Some(path.as_str())))
        }
        _ => Err("expected --ptx PATH --device N --output NEW_FILE [--control-ptx PATH]".into()),
    }
}

pub(super) fn prefill_attn_vector_io(args: &[String]) -> DynResult<()> {
    let (args, control_path) = vector_io_options(args)?;
    let Some(control_path) = control_path else {
        return run_probe(
            args,
            mesh_specialize::kernels::prefill_attn_vector_io_check::run,
        );
    };
    let control = fs::read_to_string(control_path)?;
    run_probe(args, |ptx, device| {
        let mut report = mesh_specialize::kernels::prefill_attn_vector_io_check::run_with_control(
            ptx, &control, device,
        )
        .map_err(|error| error.to_string())?;
        report["control_ptx_path"] = json!(control_path);
        report["candidate_ptx_path"] = json!(&args[1]);
        Ok::<_, String>(report)
    })
}

fn prompt_shape(
    args: &[String],
) -> DynResult<mesh_specialize::kernels::candidate_checks::PromptVShape> {
    if args.len() < 6 {
        return Err(
            "expected --ptx PATH --device N --output NEW_FILE [--keys K] [--rows R]".into(),
        );
    }
    let mut keys = None;
    let mut rows = 2048;
    let (options, remainder) = args[6..].as_chunks::<2>();
    for pair in options {
        match pair[0].as_str() {
            "--keys" if keys.is_none() => keys = Some(pair[1].parse()?),
            "--rows" => rows = pair[1].parse()?,
            other => return Err(format!("unknown or repeated option {other}").into()),
        }
    }
    if !remainder.is_empty() {
        return Err("option requires a value".into());
    }
    Ok(mesh_specialize::kernels::candidate_checks::PromptVShape::new(rows, keys)?)
}

pub(super) fn candidate_prompt_v_fp16(args: &[String]) -> DynResult<()> {
    let shape = prompt_shape(args)?;
    run_probe(&args[..6], |ptx, device| {
        mesh_specialize::kernels::candidate_checks::prompt_v_fp16(ptx, device, shape)
    })
}

pub(super) fn attention_prompt_tiled(args: &[String]) -> DynResult<()> {
    let shape = prompt_shape(args)?;
    run_probe(&args[..6], |ptx, device| {
        mesh_specialize::kernels::attention_prompt_check::attention_prompt_tiled_trial(
            ptx, device, shape,
        )
    })
}

fn verify_mma_shape(
    args: &[String],
) -> DynResult<mesh_specialize::kernels::candidate_checks::PromptVShape> {
    if args.len() < 6 {
        return Err(
            "expected --ptx PATH --device N --output NEW_FILE [--keys K] [--rows R]".into(),
        );
    }
    let mut keys = None;
    let mut rows = 5;
    let (options, remainder) = args[6..].as_chunks::<2>();
    for pair in options {
        match pair[0].as_str() {
            "--keys" if keys.is_none() => keys = Some(pair[1].parse()?),
            "--rows" => rows = pair[1].parse()?,
            other => return Err(format!("unknown or repeated option {other}").into()),
        }
    }
    if !remainder.is_empty() {
        return Err("option requires a value".into());
    }
    Ok(mesh_specialize::kernels::candidate_checks::PromptVShape::new(rows, keys)?)
}

pub(super) fn verify_attention_mma(args: &[String]) -> DynResult<()> {
    let shape = verify_mma_shape(args)?;
    run_probe(&args[..6], |ptx, device| {
        mesh_specialize::kernels::verify_attention_mma_check::verify_attention_mma_trial(
            ptx, device, shape,
        )
    })
}

pub(super) fn kv_fp8_verify_mma(args: &[String]) -> DynResult<()> {
    let shape = verify_mma_shape(args)?;
    run_probe(&args[..6], |ptx, device| {
        mesh_specialize::kernels::kv_fp8_verify_mma_check::kv_fp8_verify_mma_trial(
            ptx, device, shape,
        )
    })
}

pub(super) fn run_probe<E: std::fmt::Display>(
    args: &[String],
    probe: impl FnOnce(&str, i32) -> Result<serde_json::Value, E>,
) -> DynResult<()> {
    let [ptx_flag, ptx_path, device_flag, device, output_flag, output] = args else {
        return Err(
            "usage: xtask specialize <nvfp4-probe|instruction-probe|workload-probe|workload-check|native-parameter-check|attention-warp-check|attention-staged-check|fp8-quantize-check|verify-small-t-check|nvfp4-prmt-check|nvfp4-a16-down-check|nvfp4-a16-swiglu-check|nvfp4-a16-swiglu-real-check> --ptx PATH --device ORDINAL --output NEW_FILE"
                .into(),
        );
    };
    if ptx_flag != "--ptx" || device_flag != "--device" || output_flag != "--output" {
        return Err("expected --ptx, --device, and --output in that order".into());
    }
    let ptx = fs::read_to_string(ptx_path)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let result = probe(&ptx, device.parse()?);
    let (mut report, error) = match result {
        Ok(report) => (report, None),
        Err(error) => (
            json!({"all_passed": false, "error": error.to_string()}),
            Some(error.to_string()),
        ),
    };
    report["ptx_sha256"] = json!(hex::encode(Sha256::digest(ptx.as_bytes())));
    report["ptx_path"] = json!(ptx_path);
    let passed = report["all_passed"] == true;
    add_run_envelope(&mut report, passed);
    file.write_all(&serde_json::to_vec_pretty(&report)?)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    print_json(&json!({"output": output, "all_passed": report["all_passed"]}))?;
    if report["all_passed"] != true {
        return Err(error
            .unwrap_or_else(|| "instruction qualification failed; inspect the saved report".into())
            .into());
    }
    Ok(())
}

/// Adds the raw-run keys `technique-runtime-report` reads (`completed`, `exit_code`,
/// `process_id`, and the observed counters when `cases` is an array). A key the report
/// already carries is never replaced, and no counter is invented without `cases`.
pub(super) fn add_run_envelope(report: &mut serde_json::Value, success: bool) {
    let Some(map) = report.as_object_mut() else {
        return;
    };
    let cases = map
        .get("cases")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len);
    map.entry("process_id")
        .or_insert_with(|| json!(std::process::id()));
    map.entry("exit_code")
        .or_insert_with(|| json!(i32::from(!success)));
    map.entry("completed").or_insert_with(|| json!(success));
    if let Some(count) = cases {
        map.entry("dispatch_count").or_insert_with(|| json!(count));
        map.entry("observed_cases").or_insert_with(|| json!(count));
    }
}

pub(super) fn feature_projection(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::feature_projection_trial)
}

pub(super) fn feature_attention(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::feature_attention_trial)
}

pub(super) fn feature_graph(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::feature_graph_trial)
}

pub(super) fn feature_gdn_ninfer(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::feature_gdn_ninfer_trial)
}

pub(super) fn verify_small_t(args: &[String]) -> DynResult<()> {
    run_probe(
        args,
        mesh_specialize::kernels::stream_verify_check::verify_small_t_trial,
    )
}

pub(super) fn feature_gdn_replay(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::feature_gdn_replay_trial)
}

pub(super) fn fp8_exact(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::fp8_exact_trial)
}

pub(super) fn fp8_quantize(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::fp8_quantize_trial)
}

pub(super) fn feature_fusion(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::feature_fusion_trial)
}

pub(super) fn greedy(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::greedy_trial)
}

pub(super) fn a16_head(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::a16_head_trial)
}

pub(super) fn nvfp4_pipeline(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::nvfp4_pipeline_trial)
}

pub(super) fn nvfp4_a16_swiglu(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::nvfp4_swiglu_a16_trial)
}

pub(super) fn native_mtp_q8_gemv(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::native_mtp_q8_gemv_trial)
}

pub(super) fn native_mtp_q8_fc(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::native_mtp_q8_fc_trial)
}

pub(super) fn native_mtp_q4_head(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::native_mtp_q4_head_trial)
}

pub(super) fn bf16_ab_decode(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::bf16_ab_decode_trial)
}

pub(super) fn attention_staged(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::attention_staged_trial)
}

pub(super) fn attention_unrolled(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::attention_unrolled_trial)
}

pub(super) fn exponential_unrolled(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::exponential_unrolled_trial)
}

pub(super) fn attention_warp(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::attention_warp_trial)
}

pub(super) fn nvfp4_a16_swiglu_real(args: &[String]) -> DynResult<()> {
    let [artifact_flag, artifact, rest @ ..] = args else {
        return Err("usage: xtask specialize nvfp4-a16-swiglu-real-check --artifact PATH --ptx PATH --device ORDINAL --output NEW_FILE".into());
    };
    if artifact_flag != "--artifact" {
        return Err(
            "nvfp4-a16-swiglu-real-check requires --artifact first, then --ptx, --device, --output"
                .into(),
        );
    }
    run_probe(rest, |ptx, device| {
        mesh_specialize::kernels::nvfp4_swiglu_a16_real_trial(
            std::path::Path::new(artifact),
            ptx,
            device,
        )
    })
}

pub(super) fn attention_v2(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::attention_v2_trial)
}

pub(super) fn attention_prompt(args: &[String]) -> DynResult<()> {
    run_probe(
        args,
        mesh_specialize::kernels::attention_prompt_check::attention_prompt_trial,
    )
}

pub(super) fn native_parameter(args: &[String]) -> DynResult<()> {
    run_probe(args, mesh_specialize::kernels::native_parameter_trial)
}

#[cfg(test)]
mod envelope_tests {
    use super::add_run_envelope;
    use serde_json::json;

    #[test]
    fn success_adds_envelope_and_case_counters() {
        let mut report = json!({"all_passed": true, "cases": [{}, {}, {}]});
        add_run_envelope(&mut report, true);
        assert_eq!(report["completed"], true);
        assert_eq!(report["exit_code"], 0);
        assert_eq!(report["process_id"], std::process::id());
        assert_eq!(report["dispatch_count"], 3);
        assert_eq!(report["observed_cases"], 3);
    }

    #[test]
    fn failure_marks_incomplete_and_keeps_existing_keys() {
        let mut report = json!({"all_passed": false, "error": "boom", "cases": [{}],
            "completed": true, "dispatch_count": 7});
        add_run_envelope(&mut report, false);
        assert_eq!(report["exit_code"], 1);
        assert_eq!(
            report["completed"], true,
            "existing key must not be replaced"
        );
        assert_eq!(report["dispatch_count"], 7);
        assert_eq!(report["observed_cases"], 1);
        assert_eq!(report["error"], "boom");
    }

    #[test]
    fn absent_cases_omit_counters() {
        let mut report = json!({"all_passed": false});
        add_run_envelope(&mut report, false);
        assert_eq!(report["completed"], false);
        assert_eq!(report["exit_code"], 1);
        assert!(report.get("dispatch_count").is_none());
        assert!(report.get("observed_cases").is_none());
    }
}

#[cfg(test)]
mod vector_io_tests {
    use super::vector_io_options;

    fn args(extra: &[&str]) -> Vec<String> {
        [
            "--ptx",
            "candidate.ptx",
            "--device",
            "0",
            "--output",
            "new.json",
        ]
        .into_iter()
        .chain(extra.iter().copied())
        .map(str::to_owned)
        .collect()
    }

    #[test]
    fn optional_control_preserves_default_and_rejects_malformed_options() {
        assert!(vector_io_options(&args(&[])).unwrap().1.is_none());
        let with_control = args(&["--control-ptx", "old.ptx"]);
        let (base, path) = vector_io_options(&with_control).unwrap();
        assert_eq!(base, &with_control[..6]);
        assert_eq!(path, Some("old.ptx"));
        for extra in [
            vec!["--control-ptx"],
            vec!["--control-ptx", ""],
            vec!["--unknown", "old.ptx"],
            vec!["--control-ptx", "old.ptx", "--control-ptx", "other.ptx"],
        ] {
            assert!(vector_io_options(&args(&extra)).is_err());
        }
    }
}
