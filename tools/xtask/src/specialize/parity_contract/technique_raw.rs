//! CPU-only assembly of one side's technique raw report (`technique-raw-assemble`),
//! the step the C3 oracle plans run before `technique-oracle-gen`.
//!
//! The primary producer's JSON is kept unchanged at the top level. Secondary producer
//! outputs are copied under `/sidecars/<NAME>`, numeric twins computed by a closed
//! expression grammar go under `/derived/<NAME>`, `/semantic_unit_cost` defaults to 1,
//! and `/assembly` records the SHA-256 of every input file and every expression, so
//! the raw hash the oracle generator takes binds all of them.
use super::require;
use crate::command::{DynResult, print_json};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};

const USAGE: &str = "usage: technique-raw-assemble --primary JSON [--sidecar NAME=JSON]... [--derive NAME=EXPR]... --output NEW_JSON";
/// Top-level keys the assembler owns; a primary report that already has one is rejected
/// rather than silently changed.
const RESERVED: [&str; 3] = ["sidecars", "derived", "assembly"];

#[derive(Default)]
struct Request {
    primary: Option<String>,
    sidecars: Vec<(String, String)>,
    derives: Vec<(String, String)>,
    output: Option<String>,
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let request = parse_args(args)?;
    let primary = request.primary.as_deref().ok_or(USAGE)?;
    let output = request.output.as_deref().ok_or(USAGE)?;
    let document = assemble(Path::new(primary), &request.sidecars, &request.derives)?;
    let mut bytes = serde_json::to_vec_pretty(&document)?;
    bytes.push(b'\n');
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|error| format!("create {output}: {error}"))?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    print_json(&json!({"output": output, "sha256": digest(&bytes)}))
}

fn parse_args(args: &[String]) -> DynResult<Request> {
    let mut request = Request::default();
    let mut rest = args;
    while let [flag, value, tail @ ..] = rest {
        match flag.as_str() {
            "--primary" => set_once(&mut request.primary, value, flag)?,
            "--output" => set_once(&mut request.output, value, flag)?,
            "--sidecar" => request.sidecars.push(split_pair(value, flag)?),
            "--derive" => request.derives.push(split_pair(value, flag)?),
            _ => return Err(format!("unknown technique-raw-assemble flag {flag}; {USAGE}").into()),
        }
        rest = tail;
    }
    require(rest.is_empty(), USAGE)?;
    Ok(request)
}

fn set_once(slot: &mut Option<String>, value: &str, flag: &str) -> DynResult<()> {
    require(slot.is_none(), &format!("{flag} given more than once"))?;
    *slot = Some(value.to_owned());
    Ok(())
}

fn split_pair(value: &str, flag: &str) -> DynResult<(String, String)> {
    let (name, rest) = value
        .split_once('=')
        .ok_or_else(|| format!("{flag} expects NAME=VALUE, got {value:?}"))?;
    Ok((name.to_owned(), rest.to_owned()))
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn read_json(path: &Path) -> DynResult<(Value, Vec<u8>)> {
    let bytes = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    Ok((value, bytes))
}

fn plain_segment(segment: &str) -> bool {
    !segment.is_empty() && !segment.contains(['/', '~'])
}

fn assemble(
    primary: &Path,
    sidecars: &[(String, String)],
    derives: &[(String, String)],
) -> DynResult<Value> {
    let (mut document, primary_bytes) = read_json(primary)?;
    let root = document
        .as_object_mut()
        .ok_or("primary raw report must be a JSON object")?;
    if let Some(key) = RESERVED.iter().find(|key| root.contains_key(**key)) {
        return Err(format!("primary raw report already has /{key}").into());
    }
    root.entry("semantic_unit_cost").or_insert(json!(1));
    let sidecar_hashes = insert_sidecars(&mut document, sidecars)?;
    let derive_record = insert_derived(&mut document, derives)?;
    document["assembly"] = json!({"primary_sha256": digest(&primary_bytes),
        "sidecars": sidecar_hashes, "derive": derive_record});
    Ok(document)
}

fn insert_sidecars(
    document: &mut Value,
    sidecars: &[(String, String)],
) -> DynResult<Map<String, Value>> {
    let mut values = Map::new();
    let mut hashes = Map::new();
    for (name, path) in sidecars {
        require(
            plain_segment(name),
            &format!("sidecar name {name:?} must be one non-empty segment without '/' or '~'"),
        )?;
        require(
            !values.contains_key(name),
            &format!("duplicate sidecar name {name}"),
        )?;
        let (value, bytes) = read_json(Path::new(path))?;
        values.insert(name.clone(), value);
        hashes.insert(name.clone(), json!(digest(&bytes)));
    }
    document["sidecars"] = Value::Object(values);
    Ok(hashes)
}

fn insert_derived(
    document: &mut Value,
    derives: &[(String, String)],
) -> DynResult<Map<String, Value>> {
    document["derived"] = json!({});
    let mut record = Map::new();
    for (name, expr) in derives {
        require(
            name.split('/').all(plain_segment),
            &format!("derive name {name:?} must be non-empty '/'-separated segments without '~'"),
        )?;
        require(
            !record.contains_key(name),
            &format!("duplicate derive name {name}"),
        )?;
        let value = evaluate(document, expr).map_err(|error| format!("derive {name}: {error}"))?;
        place(&mut document["derived"], name, value)?;
        record.insert(name.clone(), json!(expr));
    }
    Ok(record)
}

/// Stores `value` at the `/`-separated `name` below `/derived`, creating objects for the
/// leading segments. A name that would overwrite or descend into an earlier twin fails.
fn place(derived: &mut Value, name: &str, value: Value) -> DynResult<()> {
    let segments: Vec<&str> = name.split('/').collect();
    let (last, parents) = segments.split_last().ok_or("empty derive name")?;
    let mut node = derived;
    for segment in parents {
        node = node
            .as_object_mut()
            .ok_or_else(|| format!("derive name {name} descends into a non-object"))?
            .entry(*segment)
            .or_insert_with(|| json!({}));
    }
    let map = node
        .as_object_mut()
        .ok_or_else(|| format!("derive name {name} descends into a non-object"))?;
    require(
        !map.contains_key(*last),
        &format!("derive name {name} collides with an earlier twin"),
    )?;
    map.insert((*last).to_owned(), value);
    Ok(())
}

/// Evaluates `FUNCTION(ARG[,ARG])` against the document as assembled so far. The
/// grammar is closed: `count_ne`, `eq`, `bool`, `len`, and `num`, all with RFC 6901
/// pointer arguments.
fn evaluate(document: &Value, expr: &str) -> DynResult<Value> {
    let (function, args) = expr
        .trim()
        .strip_suffix(')')
        .and_then(|call| call.split_once('('))
        .ok_or_else(|| format!("expression {expr:?} is not FUNCTION(POINTER[,POINTER])"))?;
    let args: Vec<&str> = args.split(',').map(str::trim).collect();
    let lookup = |pointer: &str| lookup(document, pointer);
    match (function.trim(), args.as_slice()) {
        ("count_ne", [a, b]) => count_ne(lookup(a)?, lookup(b)?),
        ("eq", [a, b]) => Ok(json!(u8::from(lookup(a)? == lookup(b)?))),
        ("bool", [pointer]) => match lookup(pointer)? {
            Value::Bool(flag) => Ok(json!(u8::from(*flag))),
            _ => Err(type_error(pointer, "a boolean")),
        },
        ("len", [pointer]) => match lookup(pointer)? {
            Value::Array(items) => Ok(json!(items.len())),
            Value::Object(map) => Ok(json!(map.len())),
            Value::String(text) => Ok(json!(text.chars().count())),
            _ => Err(type_error(pointer, "an array, object, or string")),
        },
        ("num", [pointer]) => match lookup(pointer)? {
            number @ Value::Number(_) => Ok(number.clone()),
            _ => Err(type_error(pointer, "a number")),
        },
        (name @ ("count_ne" | "eq" | "bool" | "len" | "num"), _) => {
            Err(format!("{name} given {} argument(s)", args.len()).into())
        }
        (name, _) => Err(format!("unknown derive function {name:?}").into()),
    }
}

fn lookup<'a>(document: &'a Value, pointer: &str) -> DynResult<&'a Value> {
    require(
        pointer.starts_with('/'),
        &format!("argument {pointer:?} is not an RFC 6901 pointer"),
    )?;
    document
        .pointer(pointer)
        .ok_or_else(|| format!("pointer {pointer} is missing").into())
}

fn type_error(pointer: &str, expected: &str) -> Box<dyn std::error::Error> {
    format!("{pointer} is not {expected}").into()
}

fn count_ne(a: &Value, b: &Value) -> DynResult<Value> {
    let (Value::Array(a), Value::Array(b)) = (a, b) else {
        return Err("count_ne arguments must both be arrays".into());
    };
    require(
        a.len() == b.len(),
        &format!(
            "count_ne arrays differ in length ({} vs {})",
            a.len(),
            b.len()
        ),
    )?;
    Ok(json!(a.iter().zip(b).filter(|(x, y)| x != y).count()))
}

#[cfg(test)]
#[path = "technique_raw_tests.rs"]
mod tests;
