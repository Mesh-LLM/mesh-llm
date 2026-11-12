use crate::command::{DynResult, print_json};
use mesh_specialize::{
    kernels::prefill_boundary_check::{host_timing, scenarios::Case},
    packages::qwen3_8_27b::prefill_boundary_check::Batch,
};
use serde_json::json;
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::Path,
};

const USAGE: &str = "qwen-prefill-boundary-check --artifact PATH --tokens @FILE --ptx PATH --device ORDINAL --cases CASES_JSON --output NEW_DIRECTORY [--case-range A..B] | qwen-prefill-boundary-check replay --report PATH --output NEW_JSON | qwen-prefill-boundary-check replay-prefix --report PATH --output NEW_JSON";

pub(super) fn run(args: &[String]) -> DynResult<()> {
    if let [
        command,
        calibration_flag,
        calibration,
        confirmation_flag,
        confirmation,
        output_flag,
        output,
    ] = args
        && command == "quota-replay"
        && calibration_flag == "--calibration"
        && confirmation_flag == "--confirmation"
        && output_flag == "--output"
    {
        return replay_quota_reports(
            Path::new(calibration),
            Path::new(confirmation),
            Path::new(output),
        );
    }
    if let [command, report_flag, report, output_flag, output] = args
        && command == "replay-prefix"
        && report_flag == "--report"
        && output_flag == "--output"
    {
        return replay_prefix_report(Path::new(report), Path::new(output));
    }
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
    let (args, range) = match args {
        [head @ .., flag, range] if args.len() == 14 && flag == "--case-range" => {
            (head, Some(range))
        }
        _ => (args, None),
    };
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
    let range = range
        .map(|range| parse_case_range(range.as_str()))
        .transpose()?;
    // Reject an invalid timing selector before any output or CUDA work.
    host_timing::mode()?;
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
    let (first, last) = range.unwrap_or((0, requests.len()));
    if last > requests.len() {
        return Err("case range exceeds the cases file".into());
    }
    fs::create_dir(output)?;
    let sidecars = Path::new(output).join("state-bytes");
    fs::create_dir(&sidecars)?;
    let mut batch = Batch::open(Path::new(artifact));
    let mut all_passed = true;
    for (index, case) in requests.iter().enumerate().take(last).skip(first) {
        host_timing::begin_case()?;
        let report = match &mut batch {
            Ok(batch) => match batch.run(&sidecars, &ptx, device, case) {
                Ok(report) => report,
                Err(error) => json!({"all_passed": false, "error": format!("{error:#}")}),
            },
            Err(error) => json!({"all_passed": false, "error": format!("{error:#}")}),
        };
        all_passed &= report["all_passed"] == true;
        let path = Path::new(output).join(format!("case-{index:04}.json"));
        host_timing::span("report_write", || write_new(&path, &report))?;
        if let Some(mut line) = host_timing::take_case() {
            line["case"] = json!(index);
            eprintln!("{}", serde_json::to_string(&line)?);
        }
    }
    let mut summary = json!({"all_passed": all_passed, "cases": last - first});
    if range.is_some() {
        summary["case_range"] = json!([first, last]);
        summary["cases_total"] = json!(requests.len());
    }
    write_new(&Path::new(output).join("summary.json"), &summary)?;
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

fn replay_prefix_report(report: &Path, output: &Path) -> DynResult<()> {
    use mesh_specialize::kernels::prefill_boundary_check::{prefix_replay, replay};
    let mut input = Vec::new();
    fs::File::open(report)?
        .take(u64::try_from(replay::MAX_REPORT_BYTES)? + 1)
        .read_to_end(&mut input)?;
    if input.len() > replay::MAX_REPORT_BYTES {
        return Err("boundary report exceeds replay size limit".into());
    }
    let verdict = prefix_replay::revalidate(&input);
    let value = serde_json::to_value(&verdict)?;
    write_new(output, &value)?;
    print_json(&value)?;
    if !verdict.all_passed {
        return Err("prefix evidence replay failed; retained replay verdict".into());
    }
    Ok(())
}

fn read_quota_report(path: &Path) -> DynResult<Vec<u8>> {
    use mesh_specialize::kernels::prefill_boundary_check::quota_replay;

    let mut input = Vec::new();
    fs::File::open(path)?
        .take(u64::try_from(quota_replay::MAX_REPORT_BYTES)? + 1)
        .read_to_end(&mut input)?;
    if input.len() > quota_replay::MAX_REPORT_BYTES {
        return Err("quota report exceeds replay size limit".into());
    }
    Ok(input)
}

fn replay_quota_reports(calibration: &Path, confirmation: &Path, output: &Path) -> DynResult<()> {
    use mesh_specialize::kernels::prefill_boundary_check::quota_replay;

    if ![calibration, confirmation, output]
        .into_iter()
        .all(Path::is_absolute)
    {
        return Err("quota replay requires absolute report and output paths".into());
    }
    let calibration = read_quota_report(calibration)?;
    let confirmation = read_quota_report(confirmation)?;
    let verdict = quota_replay::revalidate(&calibration, &confirmation);
    write_new(output, &serde_json::to_value(&verdict)?)?;
    print_json(&verdict)?;
    if !verdict.all_passed {
        return Err("quota saved-state replay failed; retained replay verdict".into());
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

/// Parses a half-open `A..B` range of canonical decimal indices with `A < B`.
fn parse_case_range(text: &str) -> DynResult<(usize, usize)> {
    let invalid = || format!("case range must be A..B with decimal A < B, got {text:?}");
    let (first, last) = text.split_once("..").ok_or_else(invalid)?;
    let decimal = |part: &str| {
        let canonical = part == "0" || !part.starts_with('0');
        if part.is_empty() || !canonical || !part.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(invalid());
        }
        part.parse::<usize>().map_err(|_| invalid())
    };
    let (first, last) = (decimal(first)?, decimal(last)?);
    if first >= last {
        return Err(invalid().into());
    }
    Ok((first, last))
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
    fn case_range_accepts_only_canonical_half_open_decimal_ranges() {
        for (text, range) in [("0..28", (0, 28)), ("28..56", (28, 56)), ("0..1", (0, 1))] {
            assert_eq!(parse_case_range(text).unwrap(), range);
        }
        for text in [
            "",
            "..",
            "0..",
            "..2",
            "2..2",
            "3..2",
            "0..2..3",
            "0...2",
            " 0..2",
            "0..2 ",
            "0 ..2",
            "+0..2",
            "0..+2",
            "-1..2",
            "00..2",
            "0..02",
            "0x0..2",
            "0,2",
            "0-2",
            "1..=2",
            "0..99999999999999999999999",
        ] {
            assert!(parse_case_range(text).is_err(), "{text:?}");
        }
    }

    #[test]
    fn prefix_replay_command_retains_verdict_and_refuses_overwrite() {
        let directory = std::env::temp_dir().join(format!(
            "prefix-replay-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let scratch = Scratch(directory);
        let report = scratch.0.join("report.json");
        let output = scratch.0.join("verdict.json");
        fs::write(&report, b"{}").unwrap();
        let args = [
            "replay-prefix".to_owned(),
            "--report".to_owned(),
            report.display().to_string(),
            "--output".to_owned(),
            output.display().to_string(),
        ];
        assert!(run(&args).is_err());
        let original = fs::read(&output).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&original).unwrap();
        let expected =
            mesh_specialize::kernels::prefill_boundary_check::prefix_replay::revalidate(b"{}");
        assert_eq!(value, serde_json::to_value(expected).unwrap());
        assert_eq!(value["schema"], "prefill-prefix-replay-v1");
        assert_eq!(value["all_passed"], false);
        assert!(run(&args).is_err());
        assert_eq!(fs::read(&output).unwrap(), original);
        fs::remove_file(report).unwrap();
        assert!(run(&args).is_err());
        assert_eq!(fs::read(&output).unwrap(), original);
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
        // Without --case-range the summary bytes are exactly the pre-range format.
        assert_eq!(
            fs::read(output.join("summary.json")).unwrap(),
            b"{\"all_passed\":false,\"cases\":2}\n"
        );
    }

    fn ranged_args(scratch: &Path, cases: &[serde_json::Value], tail: &[&str]) -> Vec<String> {
        let cases_path = scratch.join("cases.json");
        fs::write(scratch.join("tokens.txt"), "7,8").unwrap();
        fs::write(scratch.join("probe.ptx"), ".target sm_120a\n").unwrap();
        fs::write(&cases_path, serde_json::to_vec(cases).unwrap()).unwrap();
        let path = |name: &str| scratch.join(name).display().to_string();
        let mut args = vec![
            "--artifact".to_owned(),
            path("missing-model"),
            "--tokens".to_owned(),
        ];
        args.extend([
            format!("@{}", path("tokens.txt")),
            "--ptx".to_owned(),
            path("probe.ptx"),
        ]);
        args.extend(["--device", "0", "--cases"].map(str::to_owned));
        args.extend([path("cases.json"), "--output".to_owned(), path("reports")]);
        args.extend(tail.iter().map(|arg| (*arg).to_owned()));
        args
    }

    #[test]
    fn case_range_runs_only_its_indices_after_validating_the_whole_file() {
        let directory = std::env::temp_dir().join(format!(
            "boundary-range-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let scratch = Scratch(directory);
        let output = scratch.0.join("reports");
        let case = json!({"prompt_tokens":1,"chunk_rows":2048,"capacity":40960,
            "output_tokens":16,"path":"fresh","depth":4,"graph":"off","kv":"bf16",
            "stop_tokens":[],"failure":"none"});
        let mut too_long = case.clone();
        too_long["prompt_tokens"] = json!(3);
        let mut other_kv = case.clone();
        other_kv["kv"] = json!("fp8");
        // Given a bad case outside the range, or a range past the file, nothing is written.
        for (cases, range) in [
            (
                vec![case.clone(), case.clone(), case.clone(), too_long],
                "0..1",
            ),
            (
                vec![case.clone(), case.clone(), case.clone(), other_kv],
                "0..1",
            ),
            (vec![case.clone(); 4], "2..5"),
            (vec![case.clone(); 4], "2..2"),
        ] {
            assert!(run(&ranged_args(&scratch.0, &cases, &["--case-range", range])).is_err());
            assert!(!output.exists(), "{range}");
        }
        let cases = vec![case; 4];
        for tail in [
            &["--case-range"][..],
            &["--range", "1..3"],
            &["1..3", "--case-range"],
        ] {
            let error = run(&ranged_args(&scratch.0, &cases, tail)).unwrap_err();
            assert_eq!(error.to_string(), USAGE);
            assert!(!output.exists());
        }
        // When a valid range runs, only its receipts exist, under original numbering.
        let args = ranged_args(&scratch.0, &cases, &["--case-range", "1..3"]);
        assert!(run(&args).is_err());
        for index in 0..4 {
            let report = output.join(format!("case-{index:04}.json"));
            assert_eq!(report.exists(), (1..3).contains(&index), "{index}");
        }
        assert_eq!(
            fs::read(output.join("summary.json")).unwrap(),
            b"{\"all_passed\":false,\"case_range\":[1,3],\"cases\":2,\"cases_total\":4}\n"
        );
        // Then the output directory must still be new.
        let summary = fs::read(output.join("summary.json")).unwrap();
        assert!(run(&args).is_err());
        assert_eq!(fs::read(output.join("summary.json")).unwrap(), summary);
    }
}
