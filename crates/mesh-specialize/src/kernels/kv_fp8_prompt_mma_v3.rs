//! Default-on v3 policy when prompt MMA is enabled. V3 retains V2's launch/merge ABI.
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V3";
pub(crate) const KERNEL: &str = "attention_prompt_fp8_mma_v3_k_rotated";
pub(crate) const MERGE: &str = "attention_prompt_fp8_mma_v3_merge";
pub(crate) const SHARED: u32 = super::kv_fp8_prompt_mma_v2::SHARED;
/// At v2's 249 the v3 producer spills 24 B (ptxas sm_120a); 255 is spill-free. Occupancy is
/// one CTA per SM at both caps (256 threads x 249 already exceeds half the register file).
pub(crate) const MAX_REGISTERS: u32 = 255;

fn parse(value: Option<&OsStr>, default_on: bool) -> Result<bool> {
    match value {
        None => Ok(default_on),
        Some(v) if v == "off" => Ok(false),
        Some(v) if v == "on" => Ok(true),
        Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
    }
}

pub(crate) fn from_env() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        let selected = || {
            let default_on =
                super::kv_fp8_prompt_mma::from_env()? == super::kv_fp8_prompt_mma::Mode::On;
            parse(std::env::var_os(ENV).as_deref(), default_on)
        };
        selected().map_err(|e: anyhow::Error| e.to_string())
    }) {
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

/// Entry-local bounds with v3's own register budget.
/// Without them ptxas assumes a 1024-thread launch and caps registers. Idempotent.
pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let entry = format!(".entry {KERNEL}(");
    let Some(start) = ptx.find(&entry) else {
        return Ok(ptx.into());
    };
    let close = start
        + ptx[start..]
            .find(')')
            .ok_or_else(|| anyhow!("unterminated {KERNEL} PTX entry"))?
        + 1;
    let body = close
        + ptx[close..]
            .find('{')
            .ok_or_else(|| anyhow!("missing {KERNEL} PTX body"))?;
    if ptx[close..body].contains(".maxnreg") {
        return Ok(ptx.into());
    }
    let mut result = ptx.to_owned();
    result.insert_str(
        close,
        &format!("\n.maxntid 256, 1, 1\n.maxnreg {MAX_REGISTERS}\n"),
    );
    Ok(result.into())
}

/// V3 overrides only the selected entries; geometry and workspace remain v2.
pub(crate) fn entries(
    selected: bool,
    previous: (&'static str, &'static str, u32),
) -> (&'static str, &'static str, u32) {
    if selected {
        (KERNEL, MERGE, SHARED)
    } else {
        previous
    }
}

/// Correct the legacy MMA report only for the opt-in v3 branch.
pub(crate) fn report(selected: bool, mut report: serde_json::Value) -> serde_json::Value {
    if selected {
        let mma = &mut report["kv_fp8_prompt_mma"];
        mma["kernel"] = KERNEL.into();
        mma["merge"] = MERGE.into();
        mma["v2_selected"] = false.into();
        mma["v3_selected"] = true.into();
        mma["v3_env"] = ENV.into();
        mma["qualification"] = "stage3-20261024 qualified".into();
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_defaults_follow_parent_and_reject_invalid_values() {
        assert!(!parse(None, false).unwrap());
        for (input, expected) in [(None, true), (Some("off"), false), (Some("on"), true)] {
            assert_eq!(parse(input.map(OsStr::new), true).unwrap(), expected);
        }
        for input in ["", "ON", "true", "on "] {
            assert!(parse(Some(OsStr::new(input)), true).is_err());
        }
        assert!(ensure_prerequisites(true).is_ok());
        assert!(ensure_prerequisites(false).is_err());
        assert_eq!(from_env().unwrap(), from_env().unwrap());
    }

    #[test]
    fn launch_bounds_touch_only_v3_entry_and_are_idempotent() {
        let source =
            format!(".entry {KERNEL}(\n.param .u64 a\n)\n{{\n}}\n.entry other(\n)\n{{\n}}");
        let bounded = launch_bounds(&source).unwrap();
        assert_eq!(bounded.matches(".maxnreg").count(), 1);
        assert_eq!(launch_bounds(&bounded).unwrap(), bounded);
        assert!(matches!(
            launch_bounds(".entry other() {}").unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
        assert!(launch_bounds(&format!(".entry {KERNEL}(")).is_err());
    }

    #[test]
    fn v3_supersedes_v2_only_when_selected() {
        let previous = (
            super::super::kv_fp8_prompt_mma_v2::KERNEL,
            super::super::kv_fp8_prompt_mma_v2::MERGE,
            SHARED,
        );
        assert_eq!(entries(false, previous), previous);
        assert_eq!(entries(true, previous), (KERNEL, MERGE, SHARED));
        let original = serde_json::json!({"kv_fp8_prompt_mma":{"kernel":previous.0,"merge":previous.1,"v2_selected":true}});
        assert_eq!(report(false, original.clone()), original);
        let selected = report(true, original);
        assert_eq!(selected["kv_fp8_prompt_mma"]["kernel"], KERNEL);
        assert_eq!(selected["kv_fp8_prompt_mma"]["v2_selected"], false);
    }

    #[test]
    fn proportional_splits_cover_causal_prefix_without_overlap() {
        for rows in [9_usize, 64, 2048] {
            for past in [0, 2047, 8191, 30719] {
                let tiles = (past + rows).div_ceil(64);
                for splits in 1..=8 {
                    for q0 in (0..rows).step_by(128) {
                        let end = (past + rows.min(q0 + 128)).div_ceil(64);
                        let owned: Vec<_> = (0..splits)
                            .flat_map(|split| {
                                split * tiles / splits..((split + 1) * tiles / splits).min(end)
                            })
                            .collect();
                        assert_eq!(owned, (0..end).collect::<Vec<_>>());
                    }
                }
            }
        }
    }

    #[test]
    fn retained_split_policy_and_merge_layout_cover_every_output() {
        use super::super::kv_fp8_prompt_mma_v2 as v2;
        for chunk in 0..16 {
            assert_eq!(
                v2::splits(2048, (chunk + 1) * 2048),
                if chunk == 0 { 4 } else { 7 }
            );
        }
        for rows in [9_usize, 64, 2048] {
            let grid = usize::try_from(v2::merge_grid(rows).unwrap()[0]).unwrap();
            assert_eq!(grid * 8, rows * 24);
            let output: Vec<_> = (0..grid)
                .flat_map(|cta| (0..8).map(move |warp| cta * 8 + warp))
                .collect();
            assert_eq!(output, (0..rows * 24).collect::<Vec<_>>());
            let stride = rows * 24 * 258;
            assert_eq!(
                ((7 * rows + rows - 1) * 24 + 23) * 258 + 257,
                8 * stride - 1
            );
            assert_eq!(
                super::super::kv_fp8_prompt_mma::workspace_bytes(rows),
                8 * stride * 4
            );
        }
    }
}
