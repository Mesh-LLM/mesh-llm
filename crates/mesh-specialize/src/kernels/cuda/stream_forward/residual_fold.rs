//! E-2: fold the FP8-MLP down residual add into the next layer's fused input norm.
//!
//! `MESH_SPECIALIZE_PREFILL_RESIDUAL_FOLD=off|on` (unset = off). In explicit prefill the
//! FP8 MLP's `residual_add_bf16(post.sum, mlp8.down.values -> hidden)` is deferred. The
//! next `norm_projection_input` that would take `prefill_fused_quant` instead launches
//! it with `input = post.sum`, `branch = mlp8.down.values`, `sum = hidden` and null ids
//! (the identity row table it replaces): the kernel's `add.rn.f32` + BF16 RNE writes the
//! same `hidden` bits and normalizes the same words. Any other consumer flushes the
//! deferred add first, as the same `residual_add_bf16` launch; so does the end of the
//! body (the final layer keeps its explicit add). The planner keeps `post.sum` and
//! `mlp8.down.values` live through the next layer's input norm.
use super::{
    ops::Enqueue,
    plan::BufferSpec,
    program::{NormSlots, ProjectionSlots, Slots},
    weights::{Arithmetic, ProjectionWeights},
};
use anyhow::{Context as _, Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(super) const ENV: &str = "MESH_SPECIALIZE_PREFILL_RESIDUAL_FOLD";
/// Buffers read by a deferred add, kept live through the next input norm.
const CARRIED: [&str; 2] = ["post.sum", "mlp8.down.values"];
/// The earliest input norm of either block section.
const NORMS: [&str; 2] = ["gdn.norm.out", "attn.norm.out"];

/// A deferred `residual_add_bf16(left, right -> out)` over `rows * width` values;
/// `ids` is the identity row table the next input norm would gather through.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pending {
    left: u64,
    right: u64,
    out: u64,
    ids: u64,
    rows: usize,
    width: usize,
}

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value.map(OsStr::to_str) {
        None | Some(Some("off")) => Ok(false),
        Some(Some("on")) => Ok(true),
        Some(other) => bail!("{ENV} must be off or on, got {other:?}"),
    }
}

pub(super) fn enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    MODE.get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| anyhow!(e))
}

pub(super) fn prepare_selected(specs: &mut [BufferSpec]) -> Result<()> {
    if enabled()? {
        extend_lifetimes(specs)?;
    }
    Ok(())
}

/// The template runs the block sections before the MLPs, so a buffer carried from an
/// MLP into the next layer's input norm must be live from the first input norm on.
pub(super) fn extend_lifetimes(specs: &mut [BufferSpec]) -> Result<()> {
    let first = |name: &str| {
        specs
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.first)
            .with_context(|| format!("residual fold plan is missing {name}"))
    };
    let start = first(NORMS[0])?.min(first(NORMS[1])?);
    for name in CARRIED {
        let spec = specs
            .iter_mut()
            .find(|s| s.name == name)
            .with_context(|| format!("residual fold plan is missing {name}"))?;
        spec.first = spec.first.min(start);
    }
    Ok(())
}

pub(super) fn report() -> serde_json::Value {
    serde_json::json!({"env": ENV, "enabled": enabled().unwrap_or(false), "class": "EXACT (E-2)",
        "scope": "explicit prefill FP8-MLP residual add folded into the next fused input norm; otherwise flushed unchanged"})
}

impl Enqueue<'_, '_, '_, '_> {
    /// `residual_add_bf16(post.sum, down -> hidden)`, deferred when E-2 may fold it.
    pub(super) fn residual_add_or_defer(
        &self,
        s: &Slots,
        down: u64,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let pending = Pending {
            left: s.post_sum,
            right: down,
            out: s.hidden,
            ids: s.row_ids,
            rows,
            width,
        };
        if enabled()? && !self.canonical && self.fused_quant_admits(rows, width)? {
            self.flush_residual_add()?;
            self.pending_add.set(Some(pending));
            return Ok(());
        }
        self.residual_add(s.post_sum, down, s.hidden, rows * width)
    }

    /// Launch the deferred add, if any, exactly as it would have run.
    pub(super) fn flush_residual_add(&self) -> Result<()> {
        match self.pending_add.take() {
            Some(p) => self.residual_add(p.left, p.right, p.out, p.rows * p.width),
            None => Ok(()),
        }
    }

    /// Fold the deferred add into this input norm when the fused norm/quantize takes
    /// it; otherwise flush. Returns the shared FP8 input on a fold.
    pub(super) fn fold_residual_input_norm(
        &self,
        [table, ids, weight]: [u64; 3],
        out: &NormSlots,
        [rows, width]: [usize; 2],
        (weights, slots): (&ProjectionWeights, &ProjectionSlots),
        keep: bool,
    ) -> Result<Option<[u64; 2]>> {
        let Some(p) = self.pending_add.get() else {
            return Ok(None);
        };
        let normalized = self.fused_normalized_output(out.out, keep);
        let folds = table == p.out
            && ids == p.ids
            && [rows, width] == [p.rows, p.width]
            && matches!(weights.arithmetic, Arithmetic::Fp8)
            && self.fused_quant_admits(rows, width)?
            && super::prefill_fused_quant::aligned(
                &[p.left, p.right, p.out, weight, normalized],
                slots.codes,
                false,
            );
        if !folds {
            self.flush_residual_add()?;
            return Ok(None);
        }
        self.pending_add.set(None);
        self.fused_quant_launch(
            [p.left, 0, p.right, weight],
            [p.out, normalized],
            slots,
            rows,
            None,
        )?;
        Ok(Some([slots.codes, slots.scales]))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        fp8_swiglu_prefill, nvfp4_swiglu_prefill,
        plan::ArenaPlan,
        prefill_fused_quant,
        program::{Shapes, forward_program},
    };
    use super::*;

    fn qwen() -> Shapes {
        Shapes {
            hidden: 5120,
            intermediate: 17408,
            vocabulary: 248_320,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_head_width: 128,
            query_heads: 24,
            kv_heads: 4,
            attention_width: 256,
            rotary_dim: 64,
        }
    }

    #[test]
    fn defaults_off_and_rejects_junk() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for junk in ["", "ON", "1", "fold"] {
            assert!(parse(Some(OsStr::new(junk))).is_err(), "{junk:?}");
        }
    }

    /// Every buffer the folded input norm writes or reads must be disjoint from the
    /// carried `post.sum` and `mlp8.down.values`, and both stay disjoint from every
    /// buffer of the MLP that produced them.
    #[test]
    fn carried_buffers_are_disjoint_from_the_next_input_norm() {
        for rows in [9, 16, 512, 2048] {
            let mut specs = forward_program(&qwen(), rows, false).unwrap();
            nvfp4_swiglu_prefill::extend_lifetimes(&mut specs).unwrap();
            fp8_swiglu_prefill::extend_lifetimes(&mut specs).unwrap();
            prefill_fused_quant::extend_lifetimes(&mut specs).unwrap();
            extend_lifetimes(&mut specs).unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            let get = |n: &str| specs.iter().find(|s| s.name == n).unwrap();
            for carried in CARRIED {
                let c = get(carried);
                assert!(c.first <= get("gdn.norm.out").first, "{carried}");
                for live in [
                    "gdn.norm.out",
                    "gdn.qkv.codes",
                    "gdn.qkv.scales",
                    "attn.norm.out",
                    "attn.q.codes",
                    "attn.q.scales",
                    "mlp8.act.values",
                    "mlp8.gate.codes",
                    "hidden",
                    "row_ids",
                ] {
                    let (a, b) = (plan.get(carried).unwrap(), plan.get(live).unwrap());
                    let disjoint = a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset;
                    assert!(disjoint, "{carried}/{live} rows={rows}");
                }
            }
            let (a, b) = (plan.get(CARRIED[0]).unwrap(), plan.get(CARRIED[1]).unwrap());
            assert!(a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset);
        }
    }

    #[test]
    fn missing_buffers_are_rejected() {
        let mut specs = forward_program(&qwen(), 16, false).unwrap();
        specs.retain(|s| s.name != "mlp8.down.values");
        assert!(extend_lifetimes(&mut specs).is_err());
    }
}
