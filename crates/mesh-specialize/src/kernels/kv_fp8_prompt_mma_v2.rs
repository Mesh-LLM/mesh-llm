//! Default-off scheduling refinement of the rotated FP8 prompt MMA contract.
use anyhow::{Result, anyhow, bail, ensure};
use std::{borrow::Cow, ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2";
pub(crate) const KERNEL: &str = "attention_prompt_fp8_mma_v2_k_rotated";
pub(crate) const MERGE: &str = "attention_prompt_fp8_mma_v2_merge";
pub(crate) const SHARED: u32 = 99_072;
pub(crate) const MAX_REGISTERS: u32 = 249;

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(v) if v == "off" => Ok(false),
        Some(v) if v == "on" => Ok(true),
        Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
    }
}

pub(crate) fn from_env() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string())) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

pub(crate) fn ensure_prerequisites(v1: bool) -> Result<()> {
    ensure!(
        v1,
        "{ENV}=on requires {}=on and its prerequisites",
        super::kv_fp8_prompt_mma::ENV
    );
    Ok(())
}

/// Minimize waves per partition on 170 SMs, preferring fewer splits on ties.
/// Limit partial traffic to ceil(visible keys / 512), as NInfer 64d10fbf.
pub(crate) fn splits(rows: usize, keys: usize) -> usize {
    let ctas = rows.div_ceil(128) * 24;
    let (mut selected, mut waves) = (1, ctas.div_ceil(170));
    for count in 2..=8 {
        let next = (ctas * count).div_ceil(170);
        if next * selected < waves * count {
            selected = count;
            waves = next;
        }
    }
    selected.min(keys.div_ceil(512))
}

pub(crate) fn merge_grid(rows: usize) -> Result<[u32; 3]> {
    Ok([u32::try_from((rows * 24).div_ceil(8))?, 1, 1])
}

/// Entry-local compiler budget. Never cap registers for the v1/control kernels.
/// This prepares new entries even when the production flag is off, so the op
/// check can load both versions in one module without changing process settings.
pub(crate) fn launch_bounds(ptx: &str) -> Result<Cow<'_, str>> {
    let mut result = Cow::Borrowed(ptx);
    let entry = format!(".entry {KERNEL}(");
    let Some(start) = result.find(&entry) else {
        return Ok(result);
    };
    let end = start
        + result[start..]
            .find(')')
            .ok_or_else(|| anyhow!("unterminated {KERNEL} PTX entry"))?
        + 1;
    let body = end
        + result[end..]
            .find('{')
            .ok_or_else(|| anyhow!("missing {KERNEL} PTX body"))?;
    let directives = format!("\n.maxntid 256, 1, 1\n.maxnreg {MAX_REGISTERS}\n");
    let header = result[end..body]
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if header.contains(".maxntid") || header.contains(".maxnreg") {
        ensure!(
            header.trim() == directives.trim(),
            "unexpected launch bounds for {KERNEL}"
        );
    } else {
        result.to_mut().insert_str(end, &directives);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_is_default_off_and_requires_v1() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for value in ["", "true", "ON", "on "] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
        assert!(ensure_prerequisites(true).is_ok());
        assert!(ensure_prerequisites(false).is_err());
        assert_eq!(from_env().unwrap(), from_env().unwrap());
    }
    #[test]
    fn all_sixteen_prompt_chunks_match_partition_policy() {
        for chunk in 0..16 {
            assert_eq!(
                splits(2048, (chunk + 1) * 2048),
                if chunk == 0 { 4 } else { 7 }
            );
        }
        for rows in [9, 64, 2048] {
            for past in [0, 2047, 8191, 30719] {
                let count = splits(rows, past + rows);
                assert!((1..=8).contains(&count));
                assert!(count <= (past + rows).div_ceil(512));
            }
        }
        assert_eq!(merge_grid(2048).unwrap(), [6144, 1, 1]);
        assert_eq!(merge_grid(9).unwrap(), [27, 1, 1]);
        assert_eq!(SHARED, 98304 + 128 * 4 + 2 * 64 * 2);
        assert_ne!(KERNEL, MERGE);
    }
    #[test]
    fn register_budget_changes_only_v2_entry_and_is_idempotent() {
        let control = ".entry attention_prompt_fp8_mma_k_rotated() { ret; }\n";
        let source = format!("{control}.entry {KERNEL}() // entry\n{{ ret; }}");
        let bounded = launch_bounds(&source).unwrap();
        assert!(bounded.starts_with(control));
        assert!(bounded.contains(".maxnreg 249"));
        assert_eq!(launch_bounds(&bounded).unwrap(), bounded);
        assert!(matches!(launch_bounds(control).unwrap(), Cow::Borrowed(_)));
        assert!(launch_bounds(&format!(".entry {KERNEL}(")).is_err());
    }
}
