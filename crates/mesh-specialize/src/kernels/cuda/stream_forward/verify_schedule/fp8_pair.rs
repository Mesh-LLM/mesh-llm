//! Two FP8 small-token projections that share one input in a single launch
//! (`MESH_SPECIALIZE_VERIFY_FP8_PAIR`): GDN `qkv`+`z` and attention `k`+`v`.
//!
//! NInfer joins these matrices in one parent and runs one sliced-K launch per layer
//! input; this repository keeps them as separate byte ranges, so the pair entry
//! `fp8_a16_small_t_w16s1_pair` walks both ranges in one grid. Each CTA runs the same
//! per-row arithmetic as `fp8_a16_small_t_w16s1`, so outputs are bit-identical.
//! Default `on` since w21 (2026-10-12): identical MTP4 tokens, +0.5% MTP4.

use super::super::super::driver::{Function, Module};
use super::{
    super::{
        ops::{Args, Enqueue, to_u32},
        program::ProjectionSlots,
        weights::{Arithmetic, ProjectionWeights},
    },
    Kernel, Pointers,
};
use anyhow::{Context as _, Result, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_VERIFY_FP8_PAIR";
pub(super) const KERNEL: &str = "fp8_a16_small_t_w16s1_pair";

fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be on or off, got {other:?}"),
    }
}

pub(super) fn enabled() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse(std::env::var(ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Resolve the pair entry only when the switch is on.
pub(super) fn resolve<'m, 'ctx>(module: &'m Module<'ctx>) -> Result<Option<Function<'m, 'ctx>>> {
    if !enabled()? {
        return Ok(None);
    }
    module
        .function(KERNEL)
        .with_context(|| format!("resolve verify kernel {KERNEL}"))
        .map(Some)
}

type Projection<'a> = (&'a ProjectionWeights, &'a ProjectionSlots);

impl Enqueue<'_, '_, '_, '_> {
    /// Launch both projections in one grid when each would take the K=5120 sliced-K
    /// kernel, and report whether it did. Grid `(n0 + n1) / 16`, block 512.
    pub(in crate::kernels::cuda::stream_forward) fn verify_fp8_pair(
        &self,
        [(w0, s0), (w1, s1)]: [Projection<'_>; 2],
        input: u64,
        rows: usize,
    ) -> Result<bool> {
        if self.canonical {
            return Ok(false);
        }
        let verify = &self.kernels.verify;
        if verify.gdn_projection.selected(verify.schedule, rows, w0)
            || verify.gdn_projection.selected(verify.schedule, rows, w1)
        {
            return Ok(false);
        }
        let Some(function) = verify.pair.as_ref() else {
            return Ok(false);
        };
        let admitted = |w: &ProjectionWeights, s: &ProjectionSlots| {
            matches!(w.arithmetic, Arithmetic::Fp8)
                && verify.schedule.admit_fp8(
                    rows,
                    [w.width, w.channels],
                    &Pointers {
                        input,
                        weight: w.weight,
                        scale: w.scale,
                        values: s.values,
                        raw: s.raw,
                    },
                ) == Some(Kernel::Fp8W16S1)
        };
        if w0.width != w1.width || !admitted(w0, s0) || !admitted(w1, s1) {
            return Ok(false);
        }
        verify.paired.set(verify.paired.get().saturating_add(1));
        let args = Args::new()
            .ptrs(&[input, w0.weight, w0.scale, s0.values, s0.raw])
            .u32(to_u32(w0.channels)?)
            .ptrs(&[w1.weight, w1.scale, s1.values, s1.raw])
            .u32(to_u32(w1.channels)?)
            .u32(to_u32(w0.width)?)
            .u32(to_u32(rows)?);
        let rows_per_cta = Kernel::Fp8W16S1.rows_per_cta();
        let grid = [to_u32((w0.channels + w1.channels) / rows_per_cta)?, 1, 1];
        self.launch(function, grid, [Kernel::Fp8W16S1.threads(), 1, 1], args)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn pair_defaults_on_and_rejects_junk() {
        assert!(parse(None).unwrap());
        assert!(!parse(Some("off")).unwrap());
        assert!(parse(Some("on")).unwrap());
        assert!(parse(Some("yes")).is_err());
    }
}
