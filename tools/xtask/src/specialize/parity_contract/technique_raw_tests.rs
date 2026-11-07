use super::*;
use crate::command::unique_temp_dir;
use std::path::PathBuf;

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let root = unique_temp_dir("technique-raw");
        fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    fn write(&self, name: &str, value: &Value) -> String {
        let path = self.root.join(name);
        fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        path.display().to_string()
    }

    fn primary(&self) -> String {
        self.write(
            "primary.json",
            &json!({"process_id": 7, "completed": true, "exit_code": 0, "ids": [1, 2, 3],
                "flag": false, "name": "fc", "median_us": 4.5, "nested": {"k": [true]}}),
        )
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.root).unwrap();
    }
}

fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
    items
        .iter()
        .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
        .collect()
}

fn derive_one(expr: &str) -> DynResult<Value> {
    let fixture = Fixture::new();
    let side = fixture.write("side.json", &json!({"ids": [1, 9, 3], "on": true}));
    let document = assemble(
        Path::new(&fixture.primary()),
        &pairs(&[("adapter", side.as_str())]),
        &pairs(&[("x", expr)]),
    )?;
    Ok(document["derived"]["x"].clone())
}

fn error_of(expr: &str) -> String {
    derive_one(expr).unwrap_err().to_string()
}

#[test]
fn count_ne_counts_differing_positions_including_sidecars() {
    assert_eq!(
        derive_one("count_ne(/ids,/sidecars/adapter/ids)").unwrap(),
        1
    );
    assert_eq!(derive_one("count_ne(/ids, /ids)").unwrap(), 0);
    assert!(error_of("count_ne(/ids,/nested/k)").contains("differ in length"));
    assert!(error_of("count_ne(/ids,/name)").contains("must both be arrays"));
}

#[test]
fn bool_eq_len_num_produce_numbers() {
    assert_eq!(derive_one("bool(/completed)").unwrap(), 1);
    assert_eq!(derive_one("bool(/flag)").unwrap(), 0);
    assert_eq!(derive_one("bool(/sidecars/adapter/on)").unwrap(), 1);
    assert_eq!(derive_one("eq(/ids,/ids)").unwrap(), 1);
    assert_eq!(derive_one("eq(/ids,/sidecars/adapter/ids)").unwrap(), 0);
    assert_eq!(derive_one("len(/ids)").unwrap(), 3);
    assert_eq!(derive_one("len(/name)").unwrap(), 2);
    assert_eq!(derive_one("num(/median_us)").unwrap(), 4.5);
    assert_eq!(derive_one("num(/semantic_unit_cost)").unwrap(), 1);
}

#[test]
fn rejects_unknown_function_missing_pointer_and_type_mismatch() {
    assert!(error_of("max(/ids)").contains("unknown derive function"));
    assert!(error_of("num /ids").contains("not FUNCTION"));
    assert!(error_of("num(/ids,/ids)").contains("argument"));
    assert!(error_of("num(ids)").contains("not an RFC 6901 pointer"));
    assert!(error_of("num(/absent)").contains("/absent is missing"));
    assert!(error_of("num(/sidecars/other/x)").contains("missing"));
    assert!(error_of("num(/name)").contains("not a number"));
    assert!(error_of("bool(/exit_code)").contains("not a boolean"));
    assert!(error_of("len(/median_us)").contains("not an array"));
}

#[test]
fn rejects_duplicate_names_and_reserved_primary_keys() {
    let fixture = Fixture::new();
    let primary = fixture.primary();
    let side = fixture.write("side.json", &json!({}));
    let duplicate = assemble(
        Path::new(&primary),
        &pairs(&[("a", side.as_str()), ("a", side.as_str())]),
        &[],
    );
    assert!(
        duplicate
            .unwrap_err()
            .to_string()
            .contains("duplicate sidecar")
    );
    let twins = pairs(&[("t", "num(/exit_code)"), ("t", "bool(/flag)")]);
    let duplicate = assemble(Path::new(&primary), &[], &twins);
    assert!(
        duplicate
            .unwrap_err()
            .to_string()
            .contains("duplicate derive")
    );
    let nested = pairs(&[("t", "num(/exit_code)"), ("t/0", "num(/exit_code)")]);
    assert!(assemble(Path::new(&primary), &[], &nested).is_err());
    assert!(assemble(Path::new(&primary), &pairs(&[("a/b", side.as_str())]), &[]).is_err());
    let reserved = fixture.write("reserved.json", &json!({"derived": {}}));
    assert!(assemble(Path::new(&reserved), &[], &[]).is_err());
}

#[test]
fn rejects_existing_output_and_unknown_flags() {
    let fixture = Fixture::new();
    let primary = fixture.primary();
    let output = fixture.write("out.json", &json!({"keep": true}));
    let args = ["--primary", &primary, "--output", &output].map(String::from);
    assert!(run(&args).is_err());
    let kept: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(kept, json!({"keep": true}));
    let args = ["--primary", &primary, "--bogus", "x"].map(String::from);
    assert!(run(&args).is_err());
    let args = ["--primary", &primary, "--derive", "no-equals"].map(String::from);
    assert!(run(&args).is_err());
}

#[test]
fn preserves_primary_and_records_provenance() {
    let fixture = Fixture::new();
    let primary = fixture.primary();
    let side_value = json!({"errors": 0});
    let side = fixture.write("side.json", &side_value);
    let output = fixture.root.join("raw.json").display().to_string();
    let args = [
        "--primary",
        &primary,
        "--sidecar",
        &format!("sanitizer={side}"),
        "--derive",
        "rows/0=len(/ids)",
        "--output",
        &output,
    ]
    .map(String::from);
    run(&args).unwrap();
    let raw: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let original: Value = serde_json::from_slice(&fs::read(&primary).unwrap()).unwrap();
    for (key, value) in original.as_object().unwrap() {
        assert_eq!(&raw[key], value, "{key}");
    }
    assert_eq!(raw["semantic_unit_cost"], 1);
    assert_eq!(raw["sidecars"]["sanitizer"], side_value);
    assert_eq!(raw.pointer("/derived/rows/0"), Some(&json!(3)));
    let sha = |path: &str| digest(&fs::read(path).unwrap());
    assert_eq!(raw["assembly"]["primary_sha256"], sha(&primary));
    assert_eq!(raw["assembly"]["sidecars"]["sanitizer"], sha(&side));
    assert_eq!(raw["assembly"]["derive"]["rows/0"], "len(/ids)");

    let cost = fixture.write("cost.json", &json!({"semantic_unit_cost": 3}));
    let kept = assemble(Path::new(&cost), &[], &[]).unwrap();
    assert_eq!(kept["semantic_unit_cost"], 3);
}

fn plan_pointers(plan: &Value, side: &str) -> Vec<String> {
    let mut pointers: Vec<String> = plan["runs"][side]
        .as_object()
        .unwrap()
        .values()
        .map(|p| p.as_str().unwrap().to_owned())
        .collect();
    for check in plan["checks"].as_object().unwrap().values() {
        for case in check["cases"].as_array().unwrap() {
            for key in [side.to_owned(), format!("{side}_cost")] {
                if let Some(pointer) = case[key.as_str()].as_str() {
                    pointers.push(pointer.to_owned());
                }
            }
        }
    }
    pointers
}

/// Creates `pointer` in `document` with a numeric leaf, using objects for every level
/// (a decimal token resolves against an object key as well as an array index).
fn ensure(document: &mut Value, pointer: &str) {
    let mut node = document;
    for token in pointer[1..].split('/') {
        if !node.is_object() {
            *node = json!({});
        }
        node = node
            .as_object_mut()
            .unwrap()
            .entry(token)
            .or_insert(json!(0));
    }
}

fn round_trip_side(fixture: &Fixture, row: &str, plan: &Value, side: &str) {
    let pointers = plan_pointers(plan, side);
    let mut primary = json!({});
    let mut sidecars = Map::new();
    let mut derives = Vec::new();
    for pointer in &pointers {
        if let Some(rest) = pointer.strip_prefix("/sidecars/") {
            let (name, inner) = rest.split_once('/').unwrap_or((rest, ""));
            let sidecar = sidecars.entry(name).or_insert(json!({}));
            if !inner.is_empty() {
                ensure(sidecar, &format!("/{inner}"));
            }
        } else if let Some(name) = pointer.strip_prefix("/derived/") {
            if !derives.iter().any(|(n, _)| n == name) {
                derives.push((name.to_owned(), "num(/semantic_unit_cost)".to_owned()));
            }
        } else if pointer != "/semantic_unit_cost" {
            ensure(&mut primary, pointer);
        }
    }
    let primary = fixture.write(&format!("{row}-{side}-primary.json"), &primary);
    let sidecars: Vec<_> = sidecars
        .iter()
        .map(|(name, value)| {
            let file = fixture.write(&format!("{row}-{side}-{name}.json"), value);
            (name.clone(), file)
        })
        .collect();
    let document = assemble(Path::new(&primary), &sidecars, &derives).unwrap();
    let missing: Vec<_> = pointers
        .iter()
        .filter(|p| document.pointer(p).is_none())
        .collect();
    assert!(missing.is_empty(), "{row} {side} unresolved: {missing:?}");
}

#[test]
fn committed_plans_resolve_every_pointer_after_assembly() {
    let plans = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/technique-plans");
    let fixture = Fixture::new();
    let mut rows = 0;
    for entry in fs::read_dir(&plans).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
        if path.extension().is_none_or(|e| e != "json") || name == "blocked-on" {
            continue;
        }
        let plan: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        for side in ["ours", "ninfer"] {
            round_trip_side(&fixture, &name, &plan, side);
        }
        rows += 1;
    }
    assert_eq!(rows, 15);
}
