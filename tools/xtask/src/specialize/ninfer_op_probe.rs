//! Runs one NInfer op bench as a child process and retains its `--csv-out` table as a
//! raw report carrying the keys `technique-runtime-report` reads.
use crate::command::{DynResult, print_json};
use serde_json::{Map, Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    process::Command,
};

const SCHEMA: &str = "ninfer-op-probe-v1";
const USAGE: &str = "usage: xtask specialize ninfer-op-probe --bench ABS_PATH --csv-out ABS_NEW_FILE --output ABS_NEW_JSON -- <bench args...>";

struct Csv {
    columns: Vec<String>,
    rows: Vec<Vec<String>>,
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let [bf, bench, cf, csv, of, output, separator, bench_args @ ..] = args else {
        return Err(USAGE.into());
    };
    if bf != "--bench" || cf != "--csv-out" || of != "--output" || separator != "--" {
        return Err(USAGE.into());
    }
    for path in [bench, csv, output] {
        if !Path::new(path).is_absolute() {
            return Err(format!("{path} must be an absolute path").into());
        }
    }
    for path in [csv, output] {
        if fs::symlink_metadata(path).is_ok() {
            return Err(format!("{path} already exists").into());
        }
    }
    let mut child = Command::new(bench)
        .args(bench_args)
        .arg("--csv-out")
        .arg(csv)
        .spawn()?;
    let pid = child.id();
    let status = child.wait()?;
    let parsed = fs::read_to_string(csv)
        .map_err(|error| format!("read {csv}: {error}").into())
        .and_then(|text| parse_csv(&text));
    let report = build_report(bench, bench_args, pid, status.code(), parsed);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    file.write_all(&serde_json::to_vec_pretty(&report)?)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    print_json(&json!({"output": output, "completed": report["completed"]}))?;
    if report["completed"] != true {
        return Err("ninfer op bench did not complete; inspect the saved report".into());
    }
    Ok(())
}

fn parse_csv(text: &str) -> DynResult<Csv> {
    if text.contains('"') {
        return Err("quoted CSV fields are not supported".into());
    }
    let mut lines = text.lines().filter(|line| !line.trim().is_empty());
    let header = lines.next().ok_or("CSV has no header row")?;
    let columns: Vec<String> = header.split(',').map(|c| c.trim().to_owned()).collect();
    if columns.iter().any(String::is_empty) {
        return Err("CSV header has an empty column name".into());
    }
    let mut unique = columns.clone();
    unique.sort();
    unique.dedup();
    if unique.len() != columns.len() {
        return Err("CSV header repeats a column name".into());
    }
    let mut rows = Vec::new();
    for (index, line) in lines.enumerate() {
        let row: Vec<String> = line.split(',').map(|f| f.trim().to_owned()).collect();
        if row.len() != columns.len() {
            return Err(format!(
                "CSV row {index} has {} fields, header has {}",
                row.len(),
                columns.len()
            )
            .into());
        }
        rows.push(row);
    }
    Ok(Csv { columns, rows })
}

fn finite(field: &str) -> Option<f64> {
    field.parse::<f64>().ok().filter(|value| value.is_finite())
}

fn dispatch_count(csv: &Csv) -> DynResult<u64> {
    let Some(column) = csv.columns.iter().position(|c| c == "repeat") else {
        return Ok(u64::try_from(csv.rows.len())?);
    };
    csv.rows.iter().try_fold(0_u64, |total, row| {
        let repeat = row[column]
            .parse::<u64>()
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| format!("repeat {:?} is not a positive integer", row[column]))?;
        total
            .checked_add(repeat)
            .ok_or_else(|| "dispatch count overflow".into())
    })
}

fn table(csv: &Csv) -> DynResult<(Vec<Value>, Vec<Value>, u64)> {
    let mut typed = Vec::with_capacity(csv.rows.len());
    let mut text = Vec::with_capacity(csv.rows.len());
    for row in &csv.rows {
        let mut values = Map::new();
        let mut strings = Map::new();
        for (column, field) in csv.columns.iter().zip(row) {
            values.insert(
                column.clone(),
                finite(field).map_or_else(|| json!(field), |v| json!(v)),
            );
            strings.insert(column.clone(), json!(field));
        }
        typed.push(Value::Object(values));
        text.push(Value::Object(strings));
    }
    Ok((typed, text, dispatch_count(csv)?))
}

fn build_report(
    bench: &str,
    args: &[String],
    pid: u32,
    exit_code: Option<i32>,
    parsed: DynResult<Csv>,
) -> Value {
    let mut report = json!({"schema": SCHEMA, "completed": false, "exit_code": exit_code,
        "process_id": pid.to_string(), "bench": bench, "args": args});
    match parsed.and_then(|csv| table(&csv).map(|t| (csv.columns, t))) {
        Ok((columns, (rows, rows_text, dispatches))) => {
            report["completed"] = json!(exit_code == Some(0) && !rows.is_empty());
            report["dispatch_count"] = json!(dispatches);
            report["observed_cases"] = json!(rows.len());
            report["columns"] = json!(columns);
            report["rows"] = json!(rows);
            report["rows_text"] = json!(rows_text);
        }
        Err(error) => report["csv_error"] = json!(error.to_string()),
    }
    report
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::command::unique_temp_dir;
    use std::path::PathBuf;

    const BENCH: &str = r#"out=
while [ $# -gt 0 ]; do
  if [ "$1" = --csv-out ]; then out=$2; fi
  shift
done
printf 'tokens,gpu_median_us,repeat,kernels\n64,1.5,30,a;b\n128,2.5,30,c\n' > "$out"
exit "${FAKE_EXIT:-0}"
"#;

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            let root = unique_temp_dir("ninfer-op-probe");
            fs::create_dir(&root).unwrap();
            fs::write(root.join("bench.sh"), BENCH).unwrap();
            Self(root)
        }

        fn args(&self) -> Vec<String> {
            let p = |name: &str| self.0.join(name).display().to_string();
            vec![
                "--bench".into(),
                "/bin/sh".into(),
                "--csv-out".into(),
                p("op.csv"),
                "--output".into(),
                p("op.json"),
                "--".into(),
                p("bench.sh"),
                "--tokens".into(),
                "64,128".into(),
            ]
        }

        fn saved(&self) -> Value {
            serde_json::from_slice(&fs::read(self.0.join("op.json")).unwrap()).unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn csv_parse_keeps_strings_and_finite_numbers() {
        let csv = parse_csv("a,b,repeat\r\n1,x,2\n3,nan,5\n\n").unwrap();
        let (rows, text, dispatches) = table(&csv).unwrap();
        assert_eq!(rows[0]["a"], 1.0);
        assert_eq!(rows[0]["b"], "x");
        assert_eq!(rows[1]["b"], "nan");
        assert_eq!(text[1]["a"], "3");
        assert_eq!(dispatches, 7);
        assert_eq!(dispatch_count(&parse_csv("a\n1\n2\n").unwrap()).unwrap(), 2);
    }

    #[test]
    fn csv_parse_rejects_ragged_quoted_or_bad_repeat() {
        assert!(parse_csv("a,b\n1\n").is_err());
        assert!(parse_csv("a,b\n\"1,2\",3\n").is_err());
        assert!(parse_csv("a,a\n1,2\n").is_err());
        assert!(parse_csv("").is_err());
        assert!(dispatch_count(&parse_csv("repeat\n0\n").unwrap()).is_err());
    }

    #[test]
    fn successful_bench_writes_reducer_shaped_report() {
        let fixture = Fixture::new();
        run(&fixture.args()).unwrap();
        let report = fixture.saved();
        assert_eq!(report["schema"], SCHEMA);
        assert_eq!(report["completed"], true);
        assert_eq!(report["exit_code"], 0);
        assert!(
            report["process_id"]
                .as_str()
                .is_some_and(|p| p.parse::<u32>().is_ok())
        );
        assert_eq!(report["bench"], "/bin/sh");
        assert_eq!(report["args"][2], "64,128");
        assert_eq!(report["observed_cases"], 2);
        assert_eq!(report["dispatch_count"], 60);
        assert_eq!(report["rows"][1]["gpu_median_us"], 2.5);
        assert_eq!(report["rows"][0]["kernels"], "a;b");
        assert_eq!(report["rows_text"][0]["tokens"], "64");
        assert!(
            run(&fixture.args()).is_err(),
            "existing outputs are refused"
        );
    }

    #[test]
    fn failing_bench_is_saved_incomplete_and_returns_error() {
        let fixture = Fixture::new();
        let args = fixture.args();
        let script = format!("FAKE_EXIT=3\n{BENCH}");
        fs::write(fixture.0.join("bench.sh"), script).unwrap();
        assert!(run(&args).is_err());
        let report = fixture.saved();
        assert_eq!(report["completed"], false);
        assert_eq!(report["exit_code"], 3);
        assert_eq!(report["observed_cases"], 2);
    }
}
