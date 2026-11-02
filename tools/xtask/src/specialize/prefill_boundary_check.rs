use crate::command::{DynResult, print_json};
use mesh_specialize::{
    kernels::prefill_boundary_check::scenarios::Case,
    packages::qwen3_8_27b::prefill_boundary_check::Batch,
};
use serde_json::json;
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::Path,
};

const USAGE: &str = "qwen-prefill-boundary-check --artifact PATH --tokens @FILE --ptx PATH --device ORDINAL --cases CASES_JSON --output NEW_DIRECTORY | qwen-prefill-boundary-check replay --report PATH --output NEW_JSON";

pub(super) fn run(args: &[String]) -> DynResult<()> {
    if let [command, report_flag, report, output_flag, output] = args
        && command == "replay"
        && report_flag == "--report"
        && output_flag == "--output"
    {
        return replay_report(Path::new(report), Path::new(output));
    }
    if let [command, kv, graph, flag, output] = args
        && command == "cases"
        && flag == "--output"
    {
        return write_cases(kv, graph, Path::new(output));
    }
    let [
        a,
        artifact,
        t,
        tokens,
        p,
        ptx,
        d,
        device,
        c,
        cases,
        o,
        output,
    ] = args
    else {
        return Err(USAGE.into());
    };
    if [a.as_str(), t, p, d, c, o]
        != [
            "--artifact",
            "--tokens",
            "--ptx",
            "--device",
            "--cases",
            "--output",
        ]
    {
        return Err(USAGE.into());
    }
    let token_path = tokens
        .strip_prefix('@')
        .ok_or("tokens must name a frozen @FILE")?;
    let ids = parse_ids(&fs::read_to_string(token_path)?)?;
    let cases: Vec<Case> = serde_json::from_str(&fs::read_to_string(cases)?)?;
    if cases.is_empty() {
        return Err("cases file is empty".into());
    }
    let requests = cases
        .iter()
        .map(|case| case.bind(&ids))
        .collect::<Result<Vec<_>, _>>()?;
    let ptx = fs::read_to_string(ptx)?;
    let device: i32 = device.parse()?;
    if device < 0 || !ptx.contains(".target sm_120a") || ptx.contains('\0') {
        return Err("invalid device/PTX".into());
    }
    // Validate all process-fixed requirements before starting any case.
    if requests.iter().any(|r| {
        (r.kv, r.graph, r.chunk_rows) != (requests[0].kv, requests[0].graph, requests[0].chunk_rows)
    }) {
        return Err("cases must share KV, graph and chunk process configuration".into());
    }
    fs::create_dir(output)?;
    let sidecars = Path::new(output).join("state-bytes");
    fs::create_dir(&sidecars)?;
    let mut batch = Batch::open(Path::new(artifact));
    let mut all_passed = true;
    for (index, case) in requests.iter().enumerate() {
        let report = match &mut batch {
            Ok(batch) => match batch.run(&sidecars, &ptx, device, case) {
                Ok(report) => report,
                Err(error) => json!({"all_passed": false, "error": format!("{error:#}")}),
            },
            Err(error) => json!({"all_passed": false, "error": format!("{error:#}")}),
        };
        all_passed &= report["all_passed"] == true;
        write_new(
            &Path::new(output).join(format!("case-{index:04}.json")),
            &report,
        )?;
    }
    write_new(
        &Path::new(output).join("summary.json"),
        &json!({"all_passed": all_passed, "cases": requests.len()}),
    )?;
    print_json(&json!({"output": output, "all_passed": all_passed}))?;
    if !all_passed {
        return Err("prefill boundary qualification failed; retained case receipts".into());
    }
    Ok(())
}

fn replay_report(report: &Path, output: &Path) -> DynResult<()> {
    use mesh_specialize::kernels::prefill_boundary_check::replay;

    let mut input = Vec::new();
    fs::File::open(report)?
        .take(u64::try_from(replay::MAX_REPORT_BYTES)? + 1)
        .read_to_end(&mut input)?;
    if input.len() > replay::MAX_REPORT_BYTES {
        return Err("boundary report exceeds replay size limit".into());
    }
    let verdict = replay::revalidate(&input);
    let value = serde_json::to_value(&verdict)?;
    write_new(output, &value)?;
    print_json(&value)?;
    if !verdict.all_passed {
        return Err("boundary evidence replay failed; retained replay verdict".into());
    }
    Ok(())
}

fn write_cases(kv: &str, graph: &str, output: &Path) -> DynResult<()> {
    use mesh_specialize::kernels::prefill_boundary_check::{Graph, Kv, scenarios};
    let kv = match kv {
        "bf16" => Kv::Bf16,
        "fp8" => Kv::Fp8,
        _ => return Err("cases KV must be bf16 or fp8".into()),
    };
    let graph = match graph {
        "off" => Graph::Off,
        "auto" => Graph::Auto,
        _ => return Err("cases graph must be off or auto".into()),
    };
    write_new(
        output,
        &serde_json::to_value(scenarios::qualification(kv, graph))?,
    )
}

fn parse_ids(text: &str) -> DynResult<Vec<u32>> {
    let ids = text
        .trim()
        .split(',')
        .map(str::trim)
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    if ids.is_empty() {
        return Err("empty input IDs".into());
    }
    Ok(ids)
}

fn write_new(path: &Path, value: &serde_json::Value) -> DynResult<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(&serde_json::to_vec(value)?)?;
    file.write_all(b"\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn frozen_ids_preserve_repeated_tokens_and_reject_empty_fields() {
        // Given comma IDs, when parsed, then preserve identity and reject malformed input.
        assert_eq!(parse_ids(" 7, 7, 2\n").unwrap(), [7, 7, 2]);
        for text in ["", "1,,2", "-1", "4294967296"] {
            assert!(parse_ids(text).is_err());
        }
    }

    #[test]
    fn replay_retains_failed_verdict_and_refuses_overwrite_without_cuda() {
        let directory = std::env::temp_dir().join(format!(
            "boundary-replay-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let scratch = Scratch(directory);
        let report = scratch.0.join("report.json");
        let output = scratch.0.join("replay.json");
        fs::write(&report, b"{}").unwrap();
        let args = [
            "replay".to_owned(),
            "--report".to_owned(),
            report.display().to_string(),
            "--output".to_owned(),
            output.display().to_string(),
        ];
        assert!(run(&args).is_err());
        let first = fs::read(&output).unwrap();
        let verdict: serde_json::Value = serde_json::from_slice(&first).unwrap();
        let expected =
            mesh_specialize::kernels::prefill_boundary_check::replay::revalidate(b"{}".as_slice());
        assert_eq!(verdict, serde_json::to_value(expected).unwrap());
        assert_eq!(verdict["all_passed"], false);
        assert!(run(&args).is_err());
        assert_eq!(fs::read(&output).unwrap(), first);
        fs::remove_file(report).unwrap();
        assert!(run(&args).is_err());
        assert_eq!(fs::read(&output).unwrap(), first);
    }

    #[test]
    fn failed_batch_open_retains_every_case_without_cuda() {
        let directory = std::env::temp_dir().join(format!(
            "boundary-batch-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let scratch = Scratch(directory);
        let tokens = scratch.0.join("tokens.txt");
        let cases = scratch.0.join("cases.json");
        let ptx = scratch.0.join("probe.ptx");
        let artifact = scratch.0.join("missing-model");
        let output = scratch.0.join("reports");
        fs::write(&tokens, "7,8").unwrap();
        fs::write(&ptx, ".target sm_120a\n").unwrap();
        let case = json!({"prompt_tokens":1,"chunk_rows":2048,"capacity":40960,
            "output_tokens":16,"path":"fresh","depth":4,"graph":"off","kv":"bf16",
            "stop_tokens":[],"failure":"none"});
        fs::write(&cases, serde_json::to_vec(&json!([case, case])).unwrap()).unwrap();
        let args = [
            "--artifact".to_owned(),
            artifact.display().to_string(),
            "--tokens".to_owned(),
            format!("@{}", tokens.display()),
            "--ptx".to_owned(),
            ptx.display().to_string(),
            "--device".to_owned(),
            "0".to_owned(),
            "--cases".to_owned(),
            cases.display().to_string(),
            "--output".to_owned(),
            output.display().to_string(),
        ];
        assert!(run(&args).is_err());
        for index in 0..2 {
            let report: serde_json::Value = serde_json::from_slice(
                &fs::read(output.join(format!("case-{index:04}.json"))).unwrap(),
            )
            .unwrap();
            assert_eq!(report["all_passed"], false);
            assert!(
                report["error"]
                    .as_str()
                    .is_some_and(|error| !error.is_empty())
            );
        }
        let summary: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("summary.json")).unwrap()).unwrap();
        assert_eq!(summary["all_passed"], false);
        assert_eq!(summary["cases"], 2);
    }
}
