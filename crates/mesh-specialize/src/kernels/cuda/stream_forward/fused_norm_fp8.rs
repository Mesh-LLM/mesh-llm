//! Fused embedding RMSNorm and FP8 activation quantization for prefill.
//!
//! `MESH_SPECIALIZE_FUSED_NORM_FP8=on` replaces the `embedding_norm_bf16` launch
//! and the shared `fp8_quantize_bf16` launch that feed the GDN QKV/Z and attention
//! Q/K/V projections with one `embedding_norm_fp8_bf16` launch. The fused kernel
//! writes the same normalized BF16 rows and quantizes them in the same order, so
//! the codes and row scales match the two-launch path. Default `off`.

use super::{
    ops::{Args, EPSILON, Enqueue, to_u32},
    plan::BufferSpec,
    program::{NormSlots, ProjectionSlots},
    weights::{Arithmetic, ProjectionWeights},
};
use anyhow::{Context as _, Result, anyhow, bail};
use std::sync::OnceLock;

const ENV: &str = "MESH_SPECIALIZE_FUSED_NORM_FP8";
const KERNEL: &str = "embedding_norm_fp8_bf16";
/// Smallest forward admitted by the FP8 A8 prefill kernels that consume the codes.
const PREFILL_MIN_ROWS: usize = 9;

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be on or off (found {other:?})"),
    }
}

fn enabled() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let value = std::env::var(ENV).ok();
            parse(value.as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

/// The fused kernel when the switch is on.
pub(super) fn resolve<T>(get: impl Fn(&str) -> Result<T>) -> Result<Option<T>> {
    enabled()?.then(|| get(KERNEL)).transpose()
}

/// The fused kernel writes projection codes and scales at the norm op, before
/// the plan's quantize op; start their lifetimes there so nothing else shares them.
pub(super) fn prepare_selected(specs: &mut [BufferSpec]) -> Result<()> {
    if !enabled()? {
        return Ok(());
    }
    for (norm, projection) in [("gdn.norm", "gdn.qkv"), ("attn.norm", "attn.q")] {
        let first = specs[find(specs, &format!("{norm}.out"))?].first;
        for suffix in ["codes", "scales"] {
            let index = find(specs, &format!("{projection}.{suffix}"))?;
            specs[index].first = specs[index].first.min(first);
        }
    }
    Ok(())
}

fn find(specs: &[BufferSpec], name: &str) -> Result<usize> {
    specs
        .iter()
        .position(|spec| spec.name == name)
        .with_context(|| format!("fused norm plan is missing {name}"))
}

impl Enqueue<'_, '_, '_, '_> {
    /// Normalizes `ids` rows of `table` into `out` and, when the fused kernel is
    /// resolved and the projection reuses one FP8 input, quantizes them into the
    /// projection's code and scale slots. Returns the shared FP8 input in that case.
    pub(super) fn norm_projection_input(
        &self,
        [table, ids, weight]: [u64; 3],
        out: &NormSlots,
        [rows, width]: [usize; 2],
        projection: (&ProjectionWeights, &ProjectionSlots),
        keep_bf16: bool,
    ) -> Result<Option<[u64; 2]>> {
        let (weights, slots) = projection;
        // E-2: a deferred residual add either folds into this launch or is flushed here.
        if let Some(first) = self.fold_residual_input_norm(
            [table, ids, weight],
            out,
            [rows, width],
            projection,
            keep_bf16,
        )? {
            return Ok(Some(first));
        }
        if matches!(weights.arithmetic, Arithmetic::Fp8)
            && self.fused_quant_norm_input(
                [table, ids, weight],
                out,
                [rows, width],
                slots,
                keep_bf16,
            )?
        {
            return Ok(Some([slots.codes, slots.scales]));
        }
        let fused = self.kernels.fused_norm_fp8.as_ref().filter(|_| {
            matches!(weights.arithmetic, Arithmetic::Fp8)
                && rows >= PREFILL_MIN_ROWS
                && weights.width == width
        });
        let Some(function) = fused else {
            self.embedding_norm([table, ids, weight], out, rows, width)?;
            return self.prepare_projection_input(weights, out.out, slots, rows);
        };
        let args = Args::new()
            .ptrs(&[table, ids, weight, out.copy, out.out, out.raw])
            .u32(to_u32(width)?)
            .f32(EPSILON)
            .ptrs(&[slots.codes, slots.scales]);
        self.launch(function, [to_u32(rows)?, 1, 1], [256, 1, 1], args)?;
        Ok(Some([slots.codes, slots.scales]))
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn defaults_off_and_rejects_junk() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some("off")).unwrap());
        assert!(parse(Some("on")).unwrap());
        assert!(parse(Some("1")).is_err());
    }
}
