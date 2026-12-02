//! Exact residual-add + RMSNorm + activation-quantize fusion for explicit prefill
//! (`MESH_SPECIALIZE_PREFILL_FUSED_QUANT=off|on`, default on; `off` keeps separate launches).
//!
//! `prefill_fused_quant` replaces a v2 norm launch and the quantize launch that reads
//! its output, writing bitwise the same codes and scales. Three edges take it:
//! GDN input norm -> FP8 QKV/Z (normalized BF16 kept for A/B and gating), attention
//! input norm -> FP8 Q/K/V (BF16 omitted only without a BF16 consumer), and post-block
//! residual norm -> admitted FP8/NVFP4 fused SwiGLU (`post.x` omitted). Every other
//! schedule, row count or width keeps the separate launches.
//!
//! `MESH_SPECIALIZE_PREFILL_FUSED_QUANT_PACKED=off|on` (unset = off) swaps in the
//! `prefill_fused_quant_packed` export for NVFP4 launches of 65..=255 rows only; same
//! arguments, grid, block and output bytes. Off leaves every launch unchanged.
use super::super::driver::Function;
use super::{
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::{NormSlots, ProjectionSlots},
    weights::{Arithmetic, MlpWeights},
};
use anyhow::{Context as _, Result, anyhow, bail};
use std::{cell::Cell, ffi::OsStr, sync::OnceLock};

const ENV: &str = "MESH_SPECIALIZE_PREFILL_FUSED_QUANT";
const KERNEL: &str = "prefill_fused_quant";
const PACKED_ENV: &str = "MESH_SPECIALIZE_PREFILL_FUSED_QUANT_PACKED";
const PACKED_KERNEL: &str = "prefill_fused_quant_packed";
const PACKED_ROWS: std::ops::RangeInclusive<usize> = 65..=255;
const WIDTH: usize = 5120;
const ROWS: std::ops::RangeInclusive<usize> = 9..=2048;
/// `(norm output, quantized projection, last consumer output)` per fused edge.
const EDGES: [(&str, &str, &str); 4] = [
    ("gdn.norm.out", "gdn.qkv", "gdn.z.values"),
    ("attn.norm.out", "attn.q", "attn.v.values"),
    ("post.x", "mlp8.gate", "mlp8.act.values"),
    ("post.x", "mlp4.gate", "mlp4.act.values"),
];

fn parse(value: Option<&std::ffi::OsStr>) -> Result<bool> {
    match value {
        None => Ok(true),
        Some(v) if v == "off" => Ok(false),
        Some(v) if v == "on" => Ok(true),
        Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
    }
}

fn enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string())) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_packed(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) => match value.to_str() {
            Some("off") => Ok(false),
            Some("on") => Ok(true),
            Some(other) => bail!("{PACKED_ENV} must be off or on, got {other:?}"),
            None => bail!("{PACKED_ENV} must be valid Unicode, got {value:?}"),
        },
    }
}

/// Process-fixed packed-epilogue selection, including malformed input.
fn packed_enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        parse_packed(std::env::var_os(PACKED_ENV).as_deref()).map_err(|e| e.to_string())
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// The packed export replaces only NVFP4 launches of `PACKED_ROWS` rows.
fn packed_admits(nvfp4: bool, rows: usize) -> bool {
    nvfp4 && PACKED_ROWS.contains(&rows)
}

/// Launch-shape admission independent of resolved handles and other selectors.
const fn shape_admits(prefill: bool, canonical: bool, rows: usize, width: usize) -> bool {
    prefill && !canonical && rows >= *ROWS.start() && rows <= *ROWS.end() && width == WIDTH
}

/// The kernel's bf16x2 loads/stores need four-byte BF16 pointers; FP8 codes are
/// written as pairs and NVFP4 codes as eight-byte groups. Null pointers are skipped.
pub(super) fn aligned(bf16: &[u64], codes: u64, nvfp4: bool) -> bool {
    bf16.iter().all(|p| p.is_multiple_of(4)) && codes.is_multiple_of(if nvfp4 { 8 } else { 2 })
}

pub(super) struct Kernels<'m, 'ctx> {
    function: Function<'m, 'ctx>,
    /// `Some` with `PACKED_ENV=on` or E-1's `NVFP4_QUANTIZE_PACKED=on`.
    packed: Option<Function<'m, 'ctx>>,
    /// E-1: the packed export at every NVFP4 row count, without the effective plane.
    packed_all_rows: bool,
    fp8: Cell<usize>,
    nvfp4: Cell<usize>,
    packed_nvfp4: Cell<usize>,
    kept: Cell<usize>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(
        get: impl Fn(&str) -> Result<Function<'m, 'ctx>>,
    ) -> Result<Option<Self>> {
        // Validated before the parent selector so a malformed value always fails startup.
        let packed_all_rows = super::nvfp4_quantize_schedule::packed()?;
        let packed = packed_enabled()? || packed_all_rows;
        enabled()?
            .then(|| {
                Ok(Self {
                    function: get(KERNEL)?,
                    packed: packed.then(|| get(PACKED_KERNEL)).transpose()?,
                    packed_all_rows,
                    fp8: Cell::new(0),
                    nvfp4: Cell::new(0),
                    packed_nvfp4: Cell::new(0),
                    kept: Cell::new(0),
                })
            })
            .transpose()
    }

    /// The packed handle when resolved and admitted, else the original export.
    /// Under E-1 (`nvfp4_quantize_schedule::PACKED_ENV`) every NVFP4 row count is admitted.
    fn function_for(&self, nvfp4: bool, rows: usize) -> (&Function<'m, 'ctx>, bool) {
        let admitted = packed_admits(nvfp4, rows) || (nvfp4 && self.packed_all_rows);
        match &self.packed {
            Some(packed) if admitted => (packed, true),
            _ => (&self.function, false),
        }
    }
}

pub(super) fn report(k: Option<&Kernels<'_, '_>>) -> serde_json::Value {
    serde_json::json!({"env": ENV, "enabled": k.is_some(), "classification": "EXACT",
        "kernel": KERNEL, "selected_fp8": k.map_or(0, |k| k.fp8.get()),
        "selected_nvfp4": k.map_or(0, |k| k.nvfp4.get()),
        "kept_bf16": k.map_or(0, |k| k.kept.get()),
        "packed": {"env": PACKED_ENV, "enabled": k.is_some_and(|k| k.packed.is_some()),
            "kernel": PACKED_KERNEL, "classification": "EXACT, UNQUALIFIED",
            "selected_nvfp4": k.map_or(0, |k| k.packed_nvfp4.get()),
            "scope": "NVFP4 fused launches with 65..=255 rows; FP8 and other rows use the original kernel",
            "all_rows_without_effective": k.is_some_and(|k| k.packed_all_rows)},
        "counts_are": "host enqueue decisions, not GPU timings",
        "scope": "explicit prefill, 9..=2048 rows, width 5120, v2 exact norm, exact quantizers; GDN keeps BF16; attention omits BF16 only without BF16 consumers; admitted fused SwiGLU omits BF16"})
}

pub(super) fn prepare_selected(specs: &mut [BufferSpec]) -> Result<()> {
    if enabled()? {
        extend_lifetimes(specs)?;
    }
    Ok(())
}

/// The fused launch writes the quantized slots at the norm op and the shared codes
/// are read by every projection of the edge, so they live from the norm output's
/// first write through the last consumer's output.
pub(super) fn extend_lifetimes(specs: &mut [BufferSpec]) -> Result<()> {
    let first_step = |specs: &[BufferSpec], name: &str| {
        specs
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.first)
            .with_context(|| format!("fused quant plan is missing {name}"))
    };
    for (norm, projection, consumer) in EDGES {
        let (first, last) = (first_step(specs, norm)?, first_step(specs, consumer)?);
        for suffix in ["codes", "scales", "effective"] {
            let name = format!("{projection}.{suffix}");
            if let Some(s) = specs.iter_mut().find(|s| s.name == name) {
                s.first = s.first.min(first);
                s.last = s.last.max(last);
            }
        }
    }
    Ok(())
}

impl Enqueue<'_, '_, '_, '_> {
    pub(super) fn fused_quant_admits(&self, rows: usize, width: usize) -> Result<bool> {
        use crate::kernels::prefill_residual_norm::{self as norm, Arithmetic as NormArithmetic};
        Ok(self.kernels.fused_quant.is_some()
            && shape_admits(self.prefill, self.canonical, rows, width)
            && self.kernels.norm_kernel_schedule.admits(width, &[])
            && (!norm::enabled()? || norm::arithmetic()? == NormArithmetic::Exact)
            && super::prefill_small::fp8_quantize_exact()?
            && self.kernels.fused_norm_fp8.is_none())
    }

    pub(super) fn fused_quant_launch(
        &self,
        inputs: [u64; 4],
        outputs: [u64; 2],
        slots: &ProjectionSlots,
        rows: usize,
        scale: Option<f32>,
    ) -> Result<()> {
        self.fused_quant_layout(inputs, outputs, slots, rows, scale, None)
    }

    fn fused_quant_layout(
        &self,
        inputs: [u64; 4],
        outputs: [u64; 2],
        slots: &ProjectionSlots,
        rows: usize,
        scale: Option<f32>,
        tiled: Option<&Function<'_, '_>>,
    ) -> Result<()> {
        if let Some(k) = self
            .kernels
            .ninfer_quant
            .as_ref()
            .and_then(|k| k.full.as_ref())
        {
            return self.ninfer_norm_quantize(k, inputs, outputs, slots, rows, scale);
        }
        let k = self
            .kernels
            .fused_quant
            .as_ref()
            .context("fused quant kernel not resolved")?;
        let (function, packed) =
            tiled.map_or_else(|| k.function_for(scale.is_some(), rows), |fun| (fun, true));
        // E-1: the fused SwiGLU reads only codes and scales; the packed entry skips a null plane.
        let effective = if packed && k.packed_all_rows {
            0
        } else {
            slots.effective
        };
        let args = Args::new()
            .ptrs(&inputs)
            .ptrs(&outputs)
            .ptrs(&[slots.codes, slots.scales, effective])
            .f32(scale.unwrap_or(1.0))
            .u32(u32::from(scale.is_some()));
        self.launch(function, [to_u32(rows)?, 1, 1], [256, 1, 1], args)?;
        let count = if scale.is_some() { &k.nvfp4 } else { &k.fp8 };
        count.set(count.get() + 1);
        if packed {
            k.packed_nvfp4.set(k.packed_nvfp4.get() + 1);
        }
        k.kept.set(k.kept.get() + usize::from(outputs[1] != 0));
        Ok(())
    }

    /// Input-norm edge (`table` gathered through `ids`), FP8 projection codes/scales.
    pub(super) fn fused_quant_norm_input(
        &self,
        [table, ids, weight]: [u64; 3],
        out: &NormSlots,
        [rows, width]: [usize; 2],
        slots: &ProjectionSlots,
        keep: bool,
    ) -> Result<bool> {
        let normalized = self.fused_normalized_output(out.out, keep);
        if !self.fused_quant_admits(rows, width)?
            || !aligned(&[table, weight, normalized], slots.codes, false)
        {
            return Ok(false);
        }
        self.fused_quant_launch([table, ids, 0, weight], [0, normalized], slots, rows, None)?;
        Ok(true)
    }

    /// Post-block residual-norm edge feeding an admitted fused SwiGLU prefill. On
    /// success `post.x` is not written and the SwiGLU must skip its own quantize.
    pub(super) fn fused_quant_mlp(
        &self,
        [residual, branch, weight]: [u64; 3],
        outputs: [u64; 3],
        rows: usize,
        width: usize,
    ) -> Result<bool> {
        let Some((w, s)) = self.fquant_mlp else {
            return Ok(false);
        };
        if !self.fused_quant_admits(rows, width)? || !self.fquant_swiglu_admits(w, rows) {
            return Ok(false);
        }
        let (m, scale) = match w.gate.arithmetic {
            Arithmetic::Fp8 => (&s.mlp_fp8, None),
            Arithmetic::Nvfp4 { input_scale, .. } => (&s.mlp_nvfp4, Some(input_scale)),
        };
        let normalized = self.fused_normalized_output(outputs[1], false);
        let bf16 = [residual, branch, weight, outputs[0], normalized];
        if !aligned(&bf16, m.gate.codes, scale.is_some()) {
            return Ok(false);
        }
        let tiled = if scale.is_some() {
            self.tiled_gate(w.gate.weight, rows)?
                .and_then(|(tiled, _)| tiled.fused_quantize.as_ref())
        } else {
            None
        };
        self.fused_quant_layout(
            [residual, 0, branch, weight],
            [outputs[0], normalized],
            &m.gate,
            rows,
            scale,
            tiled,
        )?;
        self.fquant_ready.set(true);
        Ok(true)
    }

    /// Mirrors the admission of `fp8_swiglu_prefill` / `nvfp4_swiglu_prefill`; the
    /// A16 and verify SwiGLU routes that precede them only admit rows 1..=5.
    fn fquant_swiglu_admits(&self, w: &MlpWeights, rows: usize) -> bool {
        if w.gate.width != w.up.width || w.gate.channels != w.up.channels {
            return false;
        }
        let k = self.kernels;
        match (w.gate.arithmetic, w.up.arithmetic) {
            (Arithmetic::Fp8, Arithmetic::Fp8) => {
                !w.nvfp4
                    && k.fp8_swiglu_prefill.is_some()
                    && k.fp8_swiglu_prefill_schedule
                        .admits(rows, w.gate.channels, w.gate.width)
            }
            (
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
                w.nvfp4
                    && a.to_bits() == b.to_bits()
                    && af.to_bits() == bf.to_bits()
                    && k.nvfp4_swiglu_prefill.is_some()
                    && k.nvfp4_swiglu_prefill_schedule
                        .admits(rows, w.gate.channels, w.gate.width)
            }
            _ => false,
        }
    }
}

#[cfg(test)]
#[path = "prefill_fused_quant_e2m1_tests.rs"]
mod e2m1_tests;

#[cfg(test)]
mod tests {
    use super::super::{
        fp8_swiglu_prefill, nvfp4_swiglu_prefill,
        plan::ArenaPlan,
        program::{Shapes, forward_program},
    };
    use super::*;

    #[test]
    fn defaults_on_and_rejects_unknown() {
        assert!(parse(None).unwrap());
        assert!(!parse(Some("off".as_ref())).unwrap());
        assert!(parse(Some("on".as_ref())).unwrap());
        for value in ["", "true", "ON", "1"] {
            assert!(parse(Some(value.as_ref())).is_err());
        }
    }

    #[test]
    fn packed_defaults_off_and_accepts_only_off_or_on() {
        assert!(!parse_packed(None).unwrap());
        assert!(!parse_packed(Some(OsStr::new("off"))).unwrap());
        assert!(parse_packed(Some(OsStr::new("on"))).unwrap());
        for junk in ["", "ON", "Off", "on ", " on", "1", "true", "packed"] {
            assert!(parse_packed(Some(OsStr::new(junk))).is_err(), "{junk:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn packed_rejects_non_unicode_values() {
        use std::os::unix::ffi::OsStrExt;
        let error = parse_packed(Some(OsStr::from_bytes(b"o\xffn")))
            .unwrap_err()
            .to_string();
        assert!(error.contains("valid Unicode"), "{error}");
    }

    #[test]
    fn packed_admits_only_nvfp4_rows_65_through_255() {
        for rows in [65, 106, 255] {
            assert!(packed_admits(true, rows));
            assert!(!packed_admits(false, rows));
        }
        for rows in [9, 64, 256, 2048] {
            assert!(!packed_admits(true, rows));
        }
    }

    #[test]
    fn admits_only_explicit_prefill_rows_at_width_5120() {
        for rows in [9, 10, 2047, 2048] {
            assert!(shape_admits(true, false, rows, 5120));
            assert!(!shape_admits(false, false, rows, 5120));
            assert!(!shape_admits(true, true, rows, 5120));
            assert!(!shape_admits(true, false, rows, 6144));
        }
        for rows in [0, 1, 2, 5, 8, 2049, 4096] {
            assert!(!shape_admits(true, false, rows, 5120));
        }
    }

    #[test]
    fn misaligned_pointers_fall_back() {
        assert!(aligned(&[256, 0, 4], 2, false));
        assert!(!aligned(&[258], 256, false));
        assert!(!aligned(&[256], 257, false));
        assert!(aligned(&[256], 8, true));
        assert!(!aligned(&[256], 4, true));
    }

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

    fn disjoint(plan: &ArenaPlan, a: &str, b: &str) -> bool {
        let (a, b) = (plan.get(a).unwrap(), plan.get(b).unwrap());
        a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset
    }

    #[test]
    fn extended_plans_keep_shared_codes_apart_from_live_buffers() {
        for rows in [9, 10, 11, 12, 16, 512, 2048] {
            for reuse in [false, true] {
                let mut specs = forward_program(&qwen(), rows, reuse).unwrap();
                nvfp4_swiglu_prefill::extend_lifetimes(&mut specs).unwrap();
                fp8_swiglu_prefill::extend_lifetimes(&mut specs).unwrap();
                extend_lifetimes(&mut specs).unwrap();
                let plan = ArenaPlan::place(&specs).unwrap();
                plan.validate(&specs).unwrap();
                for (codes, live) in [
                    ("gdn.qkv.codes", "gdn.norm.out"),
                    ("gdn.qkv.codes", "gdn.qkv.values"),
                    ("gdn.qkv.codes", "gdn.z.values"),
                    ("gdn.qkv.scales", "gdn.z.values"),
                    ("attn.q.codes", "attn.norm.out"),
                    ("attn.q.scales", "attn.norm.out"),
                    ("attn.q.codes", "attn.q.values"),
                    ("attn.q.codes", "attn.k.values"),
                    ("attn.q.codes", "attn.v.values"),
                    ("attn.q.scales", "attn.v.values"),
                    ("mlp8.gate.codes", "post.sum"),
                    ("mlp8.gate.codes", "mlp8.act.values"),
                    ("mlp8.gate.scales", "mlp8.act.values"),
                    ("mlp4.gate.codes", "post.sum"),
                    ("mlp4.gate.codes", "mlp4.act.values"),
                    ("mlp4.gate.effective", "mlp4.act.values"),
                    ("mlp4.gate.scales", "post.sum"),
                ] {
                    assert!(disjoint(&plan, codes, live), "{codes}/{live} rows={rows}");
                }
                let norm = specs.iter().find(|s| s.name == "attn.norm.out").unwrap();
                for projection in ["attn.q", "attn.k", "attn.v"] {
                    for suffix in ["values", "raw"] {
                        let name = format!("{projection}.{suffix}");
                        let output = specs.iter().find(|s| s.name == name).unwrap();
                        assert!(norm.last >= output.first, "{name} rows={rows}");
                        assert!(
                            disjoint(&plan, "attn.norm.out", &name),
                            "{name} rows={rows}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn extension_starts_codes_at_the_norm_and_ends_at_the_consumer() {
        let mut specs = forward_program(&qwen(), 2048, false).unwrap();
        extend_lifetimes(&mut specs).unwrap();
        let get = |name: &str| specs.iter().find(|s| s.name == name).unwrap();
        for (norm, projection, consumer) in EDGES {
            let codes = get(&format!("{projection}.codes"));
            assert!(codes.first <= get(norm).first, "{projection}");
            assert!(codes.last >= get(consumer).first, "{projection}");
        }
    }
}
