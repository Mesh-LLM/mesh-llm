//! H-1: plan the SwiGLU side planes (`act.silu`, `act.activated`, `act.raw`) only for
//! the rows the unfused `mlp_silu_product` can still reach.
//!
//! The template plans all four `mlp_silu_product` outputs at `max_rows`. Every fused
//! gate/up route writes only `act.values` (`activation[0]`): the NVFP4 and FP8 prefill
//! SwiGLU (9..=2048 rows), the A16/verify/canonical SwiGLU (1..=5 rows). When both
//! prefill schedules are `ninfer` and every bound MLP passes the same admission the
//! enqueue applies, the unfused product runs only at `FUSED_MIN_ROWS - 1` rows or
//! fewer, so the three side planes are sized for that. Layout only (EXACT): no kernel
//! or launch changes. `layers::mlp` re-checks the planned extent before the product.
use super::{
    fp8_swiglu_prefill, nvfp4_swiglu_prefill,
    plan::BufferSpec,
    program::Shapes,
    weights::{Arithmetic, MlpWeights},
};
use anyhow::{Context as _, Result};

/// Smallest row count both prefill SwiGLU schedules admit.
const FUSED_MIN_ROWS: usize = 9;
/// Side planes and their bytes per `(row, channel)`.
const PLANES: [(&str, usize); 3] = [("silu", 4), ("activated", 2), ("raw", 4)];

/// Whether the fused prefill SwiGLU takes this MLP at every row count in
/// `FUSED_MIN_ROWS..=rows`. Mirrors `nvfp4_swiglu_prefill`/`fp8_swiglu_prefill`.
fn fused_above_small_rows(
    w: &MlpWeights,
    schedules: (nvfp4_swiglu_prefill::Schedule, fp8_swiglu_prefill::Schedule),
    rows: usize,
) -> bool {
    if rows < FUSED_MIN_ROWS {
        return true;
    }
    let geometry = w.gate.width == w.up.width && w.gate.channels == w.up.channels;
    let admitted = |admits: &dyn Fn(usize) -> bool| (FUSED_MIN_ROWS..=rows).all(admits);
    match (w.nvfp4, w.gate.arithmetic, w.up.arithmetic) {
        (
            true,
            Arithmetic::Nvfp4 {
                input_scale: a,
                factor: af,
                ..
            },
            Arithmetic::Nvfp4 {
                input_scale: b,
                factor: bf,
                ..
            },
        ) => {
            geometry
                && a.to_bits() == b.to_bits()
                && af.to_bits() == bf.to_bits()
                && admitted(&|r| schedules.0.admits(r, w.gate.channels, w.gate.width))
        }
        (false, Arithmetic::Fp8, Arithmetic::Fp8) => {
            geometry && admitted(&|r| schedules.1.admits(r, w.gate.channels, w.gate.width))
        }
        _ => false,
    }
}

/// Rows the side planes must cover for `max_rows` and the bound MLPs.
pub(super) fn planned_rows<'a>(
    max_rows: usize,
    mlps: impl IntoIterator<Item = &'a MlpWeights>,
    schedules: (nvfp4_swiglu_prefill::Schedule, fp8_swiglu_prefill::Schedule),
) -> usize {
    let small = max_rows.min(FUSED_MIN_ROWS - 1);
    if mlps
        .into_iter()
        .all(|w| fused_above_small_rows(w, schedules, max_rows))
    {
        small
    } else {
        max_rows
    }
}

/// Resize the six side planes (both MLP sections) to `rows` rows.
pub(super) fn shrink(specs: &mut [BufferSpec], shapes: &Shapes, rows: usize) -> Result<()> {
    for section in ["mlp8", "mlp4"] {
        for (plane, width) in PLANES {
            let name = format!("{section}.act.{plane}");
            let spec = specs
                .iter_mut()
                .find(|spec| spec.name == name)
                .with_context(|| format!("activation plan is missing {name}"))?;
            spec.bytes = spec.bytes.min(rows * shapes.intermediate * width);
        }
    }
    Ok(())
}

/// Process-selected hook: shrink only when the fused routes cover every larger forward.
pub(super) fn prepare_selected<'a>(
    specs: &mut [BufferSpec],
    shapes: &Shapes,
    max_rows: usize,
    mlps: impl IntoIterator<Item = &'a MlpWeights>,
) -> Result<usize> {
    let schedules = (
        nvfp4_swiglu_prefill::current()?,
        fp8_swiglu_prefill::current()?,
    );
    let rows = planned_rows(max_rows, mlps, schedules);
    shrink(specs, shapes, rows)?;
    Ok(rows)
}

#[cfg(test)]
#[path = "activation_planes_tests.rs"]
mod tests;
