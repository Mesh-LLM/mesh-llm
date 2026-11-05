//! `MESH_SPECIALIZE_PREFILL_ATTN_SPLIT_LOOP=off|on`, default off, read once: the vio FP8 prompt
//! producer with its uniform full/fringe tile predicate hoisted into two key loops (NInfer
//! `causal/mxfp8_tiled_mma.cuh:440-444`). EXACT vs vio: same tiles, order and arithmetic.
//! Same ABI, grid, shared bytes and merge. `on` requires the resolved vio producer.
use anyhow::{Result, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_PREFILL_ATTN_SPLIT_LOOP";
pub(crate) use super::ptx_launch_bounds::prompt_v3::SPLIT_LOOP_KERNEL as KERNEL;

#[cfg(test)]
#[path = "../../kernels/nvptx/attention_prompt_fp8_mma_split_bounds.rs"]
mod bounds;

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(v) if v == "off" => Ok(false),
        Some(v) if v == "on" => Ok(true),
        Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
    }
}

fn fixed(
    cell: &OnceLock<Result<bool, String>>,
    read: impl FnOnce() -> Result<bool>,
) -> Result<bool> {
    cell.get_or_init(|| read().map_err(|error| error.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

pub(crate) fn current() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    fixed(&VALUE, || parse(std::env::var_os(ENV).as_deref()))
}

/// Strict opt-in: `on` fails unless the vio producer was resolved.
pub(crate) fn resolve(selected: bool, vio: bool) -> Result<bool> {
    ensure!(
        !selected || vio,
        "{ENV}=on requires the {} producer (FP8 prompt MMA v3 path)",
        super::prefill_attn_vector_io::KERNEL
    );
    Ok(selected)
}

/// Swap the producer entry only; merge and shared bytes stay v3's.
pub(crate) fn entries(
    selected: bool,
    previous: (&'static str, &'static str, u32),
) -> (&'static str, &'static str, u32) {
    if selected {
        (KERNEL, previous.1, previous.2)
    } else {
        previous
    }
}

pub(crate) fn report(applied: bool, mut report: serde_json::Value) -> serde_json::Value {
    let mma = &mut report["kv_fp8_prompt_mma"];
    mma["split_loop_env"] = ENV.into();
    mma["split_loop_applied"] = applied.into();
    if applied {
        mma["kernel"] = KERNEL.into();
        mma["split_loop_class"] = "EXACT vs vio".into();
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_off_and_rejects_invalid_values() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for value in ["", "ON", "auto", "1", "on "] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
        assert_eq!(current().unwrap(), current().unwrap());
        let cell = OnceLock::new();
        assert!(fixed(&cell, || Ok(true)).unwrap());
        assert!(fixed(&cell, || panic!("reread")).unwrap());
    }

    #[test]
    fn on_requires_vio_and_off_is_the_control() {
        assert!(resolve(true, true).unwrap());
        let error = resolve(true, false).unwrap_err().to_string();
        assert!(
            error.contains(ENV) && error.contains(super::super::prefill_attn_vector_io::KERNEL)
        );
        assert!(!resolve(false, true).unwrap());
        assert!(!resolve(false, false).unwrap());
    }

    #[test]
    fn selection_swaps_only_the_producer() {
        use super::super::{kv_fp8_prompt_mma_v3 as v3, prefill_attn_vector_io as vio};
        let previous = (vio::KERNEL, v3::MERGE, v3::SHARED);
        assert_eq!(entries(false, previous), previous);
        assert_eq!(entries(true, previous), (KERNEL, v3::MERGE, v3::SHARED));
        assert_ne!(KERNEL, vio::KERNEL);
        let original = serde_json::json!({"kv_fp8_prompt_mma":{"kernel":vio::KERNEL}});
        let off = report(false, original.clone());
        assert_eq!(off["kv_fp8_prompt_mma"]["kernel"], vio::KERNEL);
        assert_eq!(off["kv_fp8_prompt_mma"]["split_loop_applied"], false);
        let on = report(true, original);
        assert_eq!(on["kv_fp8_prompt_mma"]["kernel"], KERNEL);
        assert_eq!(on["kv_fp8_prompt_mma"]["split_loop_class"], "EXACT vs vio");
    }

    #[test]
    fn launch_bounds_touch_only_the_candidate_entry_and_are_idempotent() {
        use super::super::ptx_launch_bounds::prompt_v3 as b;
        let vio = format!(
            ".entry {}(\n.param .u64 a\n)\n{{\n}}\n",
            b::VECTOR_IO_KERNEL
        );
        let source = format!("{vio}.entry {KERNEL}(\n.param .u64 a\n)\n{{\n}}\n");
        let bounded = b::split_loop_launch_bounds(&source).unwrap();
        assert!(bounded.starts_with(&vio));
        assert_eq!(bounded.matches(".maxnreg 255").count(), 1);
        assert_eq!(b::split_loop_launch_bounds(&bounded).unwrap(), bounded);
        assert_eq!(
            b::vector_io_launch_bounds(&bounded)
                .unwrap()
                .matches(".maxnreg 255")
                .count(),
            2
        );
        assert!(b::split_loop_launch_bounds(&format!(".entry {KERNEL}(")).is_err());
    }

    type Tiles = Vec<(u32, bool)>;

    /// vio's per-tile predicate, `attention_prompt_fp8_mma_vio.rs:176`.
    fn vio_full(rows: u32, past: u32, q0: u32, kb: u32) -> bool {
        q0 + 128 <= rows && (kb + 1) * 64 <= past + q0 + 1
    }

    /// Tiles of every CTA partition at one shape, as (tile, FULL) in loop order, for both forms.
    fn partitions(rows: u32, past: u32, splits: u32) -> Vec<(Tiles, Tiles)> {
        let tiles = (past + rows).div_ceil(64);
        let mut result = Vec::new();
        for q0 in (0..rows).step_by(128) {
            let end = past + rows.min(q0 + 128);
            for split in 0..splits {
                let start = split * tiles / splits;
                let stop = ((split + 1) * tiles / splits).min(end.div_ceil(64));
                let full = bounds::full_end(rows, past, q0, start, stop);
                let visited = start..stop.max(start);
                let hoisted = visited.clone().map(|kb| (kb, kb < full)).collect();
                let per_tile = visited
                    .map(|kb| (kb, vio_full(rows, past, q0, kb)))
                    .collect();
                result.push((hoisted, per_tile));
            }
        }
        result
    }

    /// The split loops visit vio's tiles in vio's order with vio's FULL flag on each tile.
    #[test]
    fn hoisted_boundary_reproduces_the_per_tile_predicate() {
        let mut kinds = [0_usize; 2];
        for rows in [
            9_u32, 64, 127, 128, 129, 255, 256, 257, 513, 1920, 2047, 2048,
        ] {
            for past in [0_u32, 1, 63, 64, 65, 2047, 2048, 8191, 30719, 260_095] {
                for splits in 1..=8 {
                    for (hoisted, per_tile) in partitions(rows, past, splits) {
                        assert_eq!(hoisted, per_tile, "rows {rows} past {past} splits {splits}");
                        for (_, full) in per_tile {
                            kinds[usize::from(full)] += 1;
                        }
                    }
                }
            }
        }
        assert!(kinds[0] > 0 && kinds[1] > 0);
    }
}
