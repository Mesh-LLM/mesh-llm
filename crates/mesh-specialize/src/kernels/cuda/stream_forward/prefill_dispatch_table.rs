//! One table of the thresholds that pick stream prefill kernels.
//!
//! `DEFAULT` lists the dispatch values; parity tests cover the kernels that
//! still use their own constants. The table is
//! read once per process. `MESH_SPECIALIZE_PREFILL_DISPATCH` overrides it with
//! either a `key=value` list (comma or newline separated) or a path to a file
//! holding such a list (`#` starts a comment). A key listed in `CONSUMED` is
//! read by its kernel through `current()`; overriding any other key is an
//! error, so a re-tuning run never reports a threshold it did not apply.

use super::max_rows;
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_PREFILL_DISPATCH";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrefillDispatch {
    /// Fewest rows on any prefill kernel (NVFP4/FP8 prefill GEMMs, fused
    /// SwiGLU, linear-add, prompt attention, conv, gated and fused norms).
    pub(super) prefill_min_rows: usize,
    /// Most rows any prefill kernel admits.
    pub(super) prefill_max_rows: usize,
    /// FP8 A8 MMA crossover for attention q/k/v (N 14336/12288/1024).
    pub(super) fp8_a8_attention_min_rows: usize,
    /// FP8 A8 MMA crossover for GDN qkv/z (N 16384/10240/6144).
    pub(super) fp8_a8_gdn_min_rows: usize,
    /// FP8 A8 MMA crossover for down projections (K 17408/6144).
    pub(super) fp8_a8_down_min_rows: usize,
    /// NVFP4 SwiGLU moves to the 256-token TMA kernel from this many rows.
    pub(super) nvfp4_tma_swiglu_min_rows: usize,
    /// NVFP4 linear-add uses the 256-token TMA kernel from this many rows and
    /// the 128-token one between the SwiGLU threshold and here.
    pub(super) nvfp4_tma_linear_add_min_rows: usize,
    /// NInfer chunked GDN replaces the recurrence from this many rows.
    pub(super) gdn_ninfer_min_rows: usize,
    /// FP8 prompt attention uses the split producer from this many visible keys.
    pub(super) fp8_prompt_split_loop_min_keys: usize,
}

pub(super) const DEFAULT: PrefillDispatch = PrefillDispatch {
    prefill_min_rows: 9,
    prefill_max_rows: 2048,
    fp8_a8_attention_min_rows: 12,
    fp8_a8_gdn_min_rows: 11,
    fp8_a8_down_min_rows: 25,
    nvfp4_tma_swiglu_min_rows: 256,
    nvfp4_tma_linear_add_min_rows: 1024,
    gdn_ninfer_min_rows: crate::kernels::gdn_prefill_schedule::NINFER_MIN_ROWS,
    fp8_prompt_split_loop_min_keys: 2048,
};

/// Keys whose kernels read `current()`; the rest still use their own constants.
const CONSUMED: &[&str] = &["fp8_prompt_split_loop_min_keys"];

/// Every key, in table order; `slot` maps each to its field.
const KEYS: [&str; 9] = [
    "prefill_min_rows",
    "prefill_max_rows",
    "fp8_a8_attention_min_rows",
    "fp8_a8_gdn_min_rows",
    "fp8_a8_down_min_rows",
    "nvfp4_tma_swiglu_min_rows",
    "nvfp4_tma_linear_add_min_rows",
    "gdn_ninfer_min_rows",
    "fp8_prompt_split_loop_min_keys",
];

/// Keys that must lie within `prefill_min_rows..=prefill_max_rows`.
const PREFILL_RANGE_KEYS: [&str; 5] = [
    "fp8_a8_attention_min_rows",
    "fp8_a8_gdn_min_rows",
    "fp8_a8_down_min_rows",
    "nvfp4_tma_swiglu_min_rows",
    "nvfp4_tma_linear_add_min_rows",
];

impl PrefillDispatch {
    fn slot(&mut self, key: &str) -> Option<&mut usize> {
        Some(match key {
            "prefill_min_rows" => &mut self.prefill_min_rows,
            "prefill_max_rows" => &mut self.prefill_max_rows,
            "fp8_a8_attention_min_rows" => &mut self.fp8_a8_attention_min_rows,
            "fp8_a8_gdn_min_rows" => &mut self.fp8_a8_gdn_min_rows,
            "fp8_a8_down_min_rows" => &mut self.fp8_a8_down_min_rows,
            "nvfp4_tma_swiglu_min_rows" => &mut self.nvfp4_tma_swiglu_min_rows,
            "nvfp4_tma_linear_add_min_rows" => &mut self.nvfp4_tma_linear_add_min_rows,
            "gdn_ninfer_min_rows" => &mut self.gdn_ninfer_min_rows,
            "fp8_prompt_split_loop_min_keys" => &mut self.fp8_prompt_split_loop_min_keys,
            _ => return None,
        })
    }

    fn get(mut self, key: &str) -> usize {
        self.slot(key).map_or(0, |value| *value)
    }

    fn entries(self) -> Vec<(&'static str, usize)> {
        KEYS.iter().map(|&key| (key, self.get(key))).collect()
    }

    fn validate(self) -> Result<Self> {
        let (min, max) = (self.prefill_min_rows, self.prefill_max_rows);
        ensure!(
            (1..=max).contains(&min) && max <= max_rows::LIMIT,
            "{ENV}: need 1 <= prefill_min_rows <= prefill_max_rows <= {}",
            max_rows::LIMIT
        );
        for key in PREFILL_RANGE_KEYS {
            let rows = self.get(key);
            ensure!(
                (min..=max).contains(&rows),
                "{ENV}: {key}={rows} must lie in prefill_min_rows..=prefill_max_rows"
            );
        }
        ensure!(
            self.nvfp4_tma_swiglu_min_rows <= self.nvfp4_tma_linear_add_min_rows,
            "{ENV}: nvfp4_tma_swiglu_min_rows must not exceed nvfp4_tma_linear_add_min_rows"
        );
        ensure!(
            (2..=max_rows::LIMIT).contains(&self.gdn_ninfer_min_rows),
            "{ENV}: gdn_ninfer_min_rows must be in 2..={} (one row is decode)",
            max_rows::LIMIT
        );
        ensure!(
            (1..=super::prompt_attention::MAX_CAPACITY)
                .contains(&self.fp8_prompt_split_loop_min_keys),
            "{ENV}: fp8_prompt_split_loop_min_keys must be in 1..={}",
            super::prompt_attention::MAX_CAPACITY
        );
        Ok(self)
    }

    fn unconsumed_overrides(self) -> Vec<&'static str> {
        self.entries()
            .into_iter()
            .zip(DEFAULT.entries())
            .filter(|((name, value), (_, default))| value != default && !CONSUMED.contains(name))
            .map(|((name, _), _)| name)
            .collect()
    }
}

/// Parse a `key=value` list over `DEFAULT`; unknown or repeated keys are errors.
fn parse_list(text: &str) -> Result<PrefillDispatch> {
    let mut table = DEFAULT;
    let mut seen = Vec::new();
    let items = text
        .lines()
        .map(|line| line.split('#').next().unwrap_or_default())
        .flat_map(|line| line.split(','))
        .map(str::trim)
        .filter(|item| !item.is_empty());
    for item in items {
        let (key, value) = item
            .split_once('=')
            .with_context(|| format!("{ENV}: expected key=value, found {item:?}"))?;
        let (key, value) = (key.trim(), value.trim());
        ensure!(!seen.contains(&key), "{ENV}: {key} given twice");
        seen.push(key);
        ensure!(
            !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()),
            "{ENV}: {key} must be a decimal count (found {value:?})"
        );
        let rows = value
            .parse()
            .map_err(|_| anyhow!("{ENV}: {key}={value} is out of range"))?;
        *table
            .slot(key)
            .with_context(|| format!("{ENV}: unknown key {key:?}"))? = rows;
    }
    table.validate()
}

fn parse(value: Option<&str>) -> Result<PrefillDispatch> {
    let table = match value {
        None => return Ok(DEFAULT),
        Some(list) if list.contains('=') => parse_list(list)?,
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("{ENV}: cannot read table file {path:?}"))?;
            parse_list(&text)?
        }
    };
    let unconsumed = table.unconsumed_overrides();
    if !unconsumed.is_empty() {
        bail!("{ENV}: {unconsumed:?} have no table consumer yet; their kernels use constants");
    }
    Ok(table)
}

/// The process table; absent means `DEFAULT`, anything invalid is an error.
pub(super) fn current() -> Result<PrefillDispatch> {
    static TABLE: OnceLock<Result<PrefillDispatch, String>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            let parsed = match std::env::var(ENV) {
                Ok(value) => parse(Some(&value)),
                Err(std::env::VarError::NotPresent) => parse(None),
                Err(error) => Err(anyhow!("{ENV} is not valid Unicode: {error}")),
            };
            parsed.map_err(|error| error.to_string())
        })
        .clone()
        .map_err(|message| anyhow!(message))
}

pub(super) fn report() -> Value {
    match current() {
        Ok(table) => json!({
            "env": ENV,
            "overridden": table != DEFAULT,
            "consumed_keys": CONSUMED,
            "thresholds": table
                .entries()
                .into_iter()
                .map(|(key, rows)| (key.to_owned(), json!(rows)))
                .collect::<serde_json::Map<_, _>>(),
        }),
        Err(error) => json!({"env": ENV, "error": error.to_string()}),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        conv_prefill, fp8_prefill_schedule, fp8_swiglu_prefill, nvfp4_linear_add_prefill,
        nvfp4_prefill_schedule, nvfp4_swiglu_prefill, prompt_attention_schedule,
    };
    use super::{DEFAULT, KEYS, PrefillDispatch, parse, parse_list};
    use crate::kernels::gdn_prefill_schedule::Schedule as Gdn;

    /// `admits` turns on exactly at `min` and stays on through `max`.
    fn assert_window(name: &str, admits: impl Fn(usize) -> bool, min: usize, max: usize) {
        assert!(!admits(min - 1), "{name} admits {} rows", min - 1);
        assert!(admits(min), "{name} rejects {min} rows");
        assert!(admits(max), "{name} rejects {max} rows");
        assert!(!admits(max + 1), "{name} admits {} rows", max + 1);
    }

    #[test]
    fn default_matches_every_consumer_admission() {
        let (min, max) = (DEFAULT.prefill_min_rows, DEFAULT.prefill_max_rows);
        let nvfp4 = nvfp4_prefill_schedule::Schedule::Ninfer;
        let fp8 = fp8_prefill_schedule::Schedule::Ninfer;
        let fp8_at = |n: usize, k: usize| move |m: usize| fp8.admits([m, n, k], [256; 3]);
        assert_window(
            "nvfp4 prefill",
            |m| nvfp4.admits([m, 17408, 5120]),
            min,
            max,
        );
        let swiglu = nvfp4_swiglu_prefill::Schedule::Ninfer;
        assert_window("nvfp4 swiglu", |m| swiglu.admits(m, 17408, 5120), min, max);
        let swiglu = fp8_swiglu_prefill::Schedule::Ninfer;
        assert_window("fp8 swiglu", |m| swiglu.admits(m, 17408, 5120), min, max);
        let add = nvfp4_linear_add_prefill::Schedule::Ninfer;
        assert_window("nvfp4 linear-add", |m| add.admits(m, 5120, 17408), min, max);
        assert_window("fp8 gate/up", fp8_at(17408, 5120), min, max);
        let attention = DEFAULT.fp8_a8_attention_min_rows;
        assert_window("fp8 attention", fp8_at(14336, 5120), attention, max);
        assert_window(
            "fp8 gdn",
            fp8_at(10240, 5120),
            DEFAULT.fp8_a8_gdn_min_rows,
            max,
        );
        assert_window(
            "fp8 down",
            fp8_at(5120, 17408),
            DEFAULT.fp8_a8_down_min_rows,
            max,
        );
        assert!(!prompt_attention_schedule::Schedule::Ninfer.uses_prompt(min - 1));
        assert!(prompt_attention_schedule::Schedule::Ninfer.uses_prompt(min));
        assert!(!conv_prefill::Schedule::Ninfer.admits(min - 1, 2));
        assert!(conv_prefill::Schedule::Ninfer.admits(min, 2));
        let gdn = DEFAULT.gdn_ninfer_min_rows;
        assert_eq!(Gdn::Ninfer.select(gdn - 1), Gdn::Recurrent);
        assert_eq!(Gdn::Ninfer.select(gdn), Gdn::Ninfer);
    }

    #[test]
    fn absent_and_default_valued_overrides_yield_the_default_table() {
        assert_eq!(parse(None).unwrap(), DEFAULT);
        let all: Vec<String> = DEFAULT
            .entries()
            .iter()
            .map(|(key, rows)| format!("{key}={rows}"))
            .collect();
        assert_eq!(parse(Some(&all.join(","))).unwrap(), DEFAULT);
        let file = format!("# tuned\n{}\n\n", all.join("\n"));
        assert_eq!(parse_list(&file).unwrap(), DEFAULT);
        assert_eq!(KEYS.len(), DEFAULT.entries().len());
    }

    #[test]
    fn list_overrides_only_the_named_keys() {
        let table = parse_list("nvfp4_tma_swiglu_min_rows=128, fp8_a8_down_min_rows = 32").unwrap();
        assert_eq!(
            table,
            PrefillDispatch {
                nvfp4_tma_swiglu_min_rows: 128,
                fp8_a8_down_min_rows: 32,
                ..DEFAULT
            }
        );
    }

    #[test]
    fn unconsumed_overrides_are_rejected_instead_of_silently_ignored() {
        assert!(parse(Some("nvfp4_tma_linear_add_min_rows=512")).is_err());
        assert_eq!(
            parse(Some("fp8_prompt_split_loop_min_keys=4096"))
                .unwrap()
                .fp8_prompt_split_loop_min_keys,
            4096
        );
    }

    #[test]
    fn malformed_and_inconsistent_tables_are_rejected() {
        for bad in [
            "bogus=3",
            "prefill_min_rows",
            "prefill_min_rows=",
            "prefill_min_rows=-1",
            "prefill_min_rows=0x9",
            "prefill_min_rows=9,prefill_min_rows=9",
            "prefill_min_rows=0",
            "prefill_max_rows=2049",
            "prefill_min_rows=300",
            "nvfp4_tma_swiglu_min_rows=2000",
            "fp8_a8_gdn_min_rows=4",
            "gdn_ninfer_min_rows=1",
            "fp8_prompt_split_loop_min_keys=0",
            "fp8_prompt_split_loop_min_keys=262145",
            "prefill_min_rows=99999999999999999999999",
        ] {
            assert!(parse_list(bad).is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn a_missing_table_file_is_an_error() {
        assert!(parse(Some("/nonexistent/prefill-dispatch.table")).is_err());
    }
}
