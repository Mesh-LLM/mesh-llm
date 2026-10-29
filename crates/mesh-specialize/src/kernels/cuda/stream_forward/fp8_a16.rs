//! Opt-in A16 FP8 decode projection: the BF16 activation feeds the existing
//! `fp8_a16_decode` kernel directly, with no activation quantize launch.
//!
//! Under `MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE=fused`, single-row FP8 output and
//! down projections instead run `fp8_a16_linear_add_decode`, NInfer's decode
//! linear-add (e31bc99, `src/ops/linear_add/fp8/fp8_linear_add_decode.cu`): the
//! residual add moves into the GEMV epilogue. NInfer runs RMSNorm as a separate op
//! on the updated residual, so the post-block norm stays a separate launch here.

use super::{
    fp8_residual_schedule, head_schedule,
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::{NormSlots, ProjectionSlots, Slots},
    weights::{Arithmetic, ProjectionWeights},
};
use anyhow::{Context as _, Result, bail};
use std::sync::OnceLock;

/// Ninfer GEMV schedule: eight warps, two output rows per warp.
const ROWS_PER_BLOCK: usize = 16;
const THREADS: u32 = 256;

/// `MESH_SPECIALIZE_DECODE_FP8_PAIR=on|off` (default `on` since w28: bit-identical, +0.9% decode): run shared-input
/// single-row FP8 projections (attention K and V) as one `fp8_a16_decode_pair`
/// launch. Each matrix keeps `fp8_a16_decode`'s per-row arithmetic.
const PAIR_ENV: &str = "MESH_SPECIALIZE_DECODE_FP8_PAIR";
pub(super) const PAIR_KERNEL: &str = "fp8_a16_decode_pair";

fn parse_pair(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{PAIR_ENV} must be on or off, got {other:?}"),
    }
}

pub(super) fn pair_enabled() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_pair(std::env::var(PAIR_ENV).ok().as_deref()).map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// `MESH_SPECIALIZE_FP8_ADD_DECODE=dynamic|static` (default `static`): under the fused
/// residual schedule, `static` launches a compile-time-K `fp8_a16_linear_add_decode`
/// entry (rolled two-phase loop, all loads issued before the FMAs; bit-identical) when
/// K has an entry and `n % 16 == 0`. Every other shape keeps the dynamic kernel.
pub(super) const ADD_DECODE_ENV: &str = "MESH_SPECIALIZE_FP8_ADD_DECODE";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AddDecode {
    Dynamic,
    Static,
}

impl AddDecode {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Dynamic => "dynamic",
            Self::Static => "static",
        }
    }
}

/// K values one static iteration consumes (two 256-value phases).
const STATIC_ADD_ITERATION: usize = 512;
/// `(K, entry)` for each compile-time-K linear-add entry. Qwen decode: GDN out
/// (48 x 128) and attention out (24 x 256) are K = 6144; MLP down is K = 17408.
pub(super) const STATIC_ADD_KERNELS: [(usize, &str); 2] = [
    (6144, "fp8_a16_linear_add_decode_k6144"),
    (17408, "fp8_a16_linear_add_decode_k17408"),
];
const _: () = {
    let mut index = 0;
    while index < STATIC_ADD_KERNELS.len() {
        let k = STATIC_ADD_KERNELS[index].0;
        assert!(k > 0 && k.is_multiple_of(STATIC_ADD_ITERATION));
        index += 1;
    }
};

fn parse_add_decode(value: Option<&str>) -> Result<AddDecode> {
    match value {
        Some("dynamic") => Ok(AddDecode::Dynamic),
        None | Some("static") => Ok(AddDecode::Static),
        Some(other) => bail!("{ADD_DECODE_ENV} must be dynamic or static, got {other:?}"),
    }
}

pub(super) fn add_decode() -> Result<AddDecode> {
    static VALUE: OnceLock<Result<AddDecode, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_add_decode(std::env::var(ADD_DECODE_ENV).ok().as_deref())
                .map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Index into `STATIC_ADD_KERNELS` for a `(K, N)` linear-add, or `None` for the dynamic
/// kernel. The static entries have no tail-row clamp, so N must fill whole CTAs.
pub(super) fn static_add_index(width: usize, channels: usize) -> Option<usize> {
    if channels == 0 || !channels.is_multiple_of(ROWS_PER_BLOCK) {
        return None;
    }
    STATIC_ADD_KERNELS.iter().position(|&(k, _)| k == width)
}

impl Enqueue<'_, '_, '_, '_> {
    /// Launch `fp8_a16_decode` when the A16 schedule admits this projection and
    /// report whether it did. Mirrors the resident A16 launch: arguments
    /// `(input, weight, weight_scale, out, unrounded, n, k)`, two output
    /// channels per warp, eight warps per block. The kernel loads activations in
    /// 16-byte and codes in 8-byte vectors; misaligned bases take the fallback.
    pub(super) fn fp8_a16_projection(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<bool> {
        if !input.is_multiple_of(16) || !w.weight.is_multiple_of(8) {
            return Ok(false);
        }
        let Some(function) = self.kernels.fp8_a16(rows, w.width, w.channels)? else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, s.values, s.raw])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?);
        let grid = [to_u32(w.channels.div_ceil(ROWS_PER_BLOCK))?, 1, 1];
        self.launch(function, grid, [THREADS, 1, 1], args)?;
        Ok(true)
    }

    /// Launch two A16-admitted FP8 projections sharing `input` as one
    /// `fp8_a16_decode_pair` grid; `false` leaves both to the single path.
    pub(super) fn fp8_a16_pair(
        &self,
        [(w0, s0), (w1, s1)]: [(&ProjectionWeights, &ProjectionSlots); 2],
        input: u64,
        rows: usize,
    ) -> Result<bool> {
        let Some(function) = self.kernels.fp8_a16_decode_pair.as_ref() else {
            return Ok(false);
        };
        let admitted = |w: &ProjectionWeights| {
            matches!(w.arithmetic, Arithmetic::Fp8)
                && w.weight.is_multiple_of(8)
                && self
                    .kernels
                    .fp8_a16(rows, w.width, w.channels)
                    .is_ok_and(|f| f.is_some())
        };
        if !input.is_multiple_of(16) || w0.width != w1.width || !admitted(w0) || !admitted(w1) {
            return Ok(false);
        }
        let blocks = w0.channels.div_ceil(ROWS_PER_BLOCK) + w1.channels.div_ceil(ROWS_PER_BLOCK);
        let args = Args::new()
            .ptrs(&[input, w0.weight, w0.scale, s0.values, s0.raw])
            .u32(to_u32(w0.channels)?)
            .ptrs(&[w1.weight, w1.scale, s1.values, s1.raw])
            .u32(to_u32(w1.channels)?)
            .u32(to_u32(w0.width)?);
        self.launch(function, [to_u32(blocks)?, 1, 1], [THREADS, 1, 1], args)?;
        Ok(true)
    }

    /// Launch `fp8_a16_linear_add_decode` (`out = bf16(input x W^T * scale +
    /// residual)`) when the fused residual schedule admits this FP8 projection, and
    /// report whether it did. Arguments: `(input, weight, weight_scale, residual,
    /// out, n, k)`; geometry and alignment match `fp8_a16_projection`. On `false`
    /// nothing was enqueued and the caller runs the separate projection and add.
    pub(super) fn fp8_linear_add(
        &self,
        w: &ProjectionWeights,
        input: u64,
        [residual, out]: [u64; 2],
        rows: usize,
    ) -> Result<bool> {
        if matches!(w.arithmetic, Arithmetic::Fp8)
            && self.canonical_add(w, input, [residual, out], rows)?
        {
            return Ok(true);
        }
        if !matches!(w.arithmetic, Arithmetic::Fp8)
            || !input.is_multiple_of(16)
            || !w.weight.is_multiple_of(8)
        {
            return Ok(false);
        }
        let Some(function) = self.kernels.fp8_linear_add(rows, w.width, w.channels)? else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, residual, out])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?);
        let grid = [to_u32(w.channels.div_ceil(ROWS_PER_BLOCK))?, 1, 1];
        self.launch(function, grid, [THREADS, 1, 1], args)?;
        Ok(true)
    }

    /// Output-head projection of `rows` normed rows. Under the `mma` and `batched`
    /// head schedules an admitted single-row FP8 head runs `fp8_a16_head_mma` with
    /// arguments `(input, weight, weight_scale, out, unrounded)`; under `batched` an
    /// admitted 2..=8-row head runs `fp8_a16_head_mma_rows` with the same arguments
    /// plus a trailing `tokens` count. Both use grid `N / 16`, block 512 and static
    /// shared memory only. The kernels reduce split-K inside each CTA, so they need
    /// no scratch; they read `input` while writing `head.values`/`head.raw`, which
    /// the planner's projection op already lists as a read. Everything else takes
    /// the ordinary projection path.
    pub(super) fn head_projection(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<()> {
        let pointers = head_schedule::Pointers {
            input,
            weight: w.weight,
            scale: w.scale,
            values: s.values,
            raw: s.raw,
        };
        let function = match w.arithmetic {
            Arithmetic::Fp8 => self.kernels.head_mma([rows, w.width, w.channels], pointers),
            Arithmetic::Nvfp4 { .. } => None,
        };
        let Some(function) = function else {
            return self.projection(w, input, s, rows);
        };
        let mut args = Args::new().ptrs(&[input, w.weight, w.scale, s.values, s.raw]);
        if rows > 1 {
            args = args.u32(to_u32(rows)?);
        }
        let grid = [to_u32(w.channels / head_schedule::ROWS_PER_BLOCK)?, 1, 1];
        self.launch(function, grid, [head_schedule::THREADS, 1, 1], args)
    }

    /// Post-block norm after a fused linear-add already wrote `post.sum`. Same
    /// zero-centered RMSNorm arithmetic as `residual_norm_bf16`'s second pass,
    /// through `embedding_norm_bf16` with identity row IDs; `copy == table` is that
    /// kernel's documented identical-bits alias. Outputs `post.x` and `raw`.
    pub(super) fn post_norm(
        &self,
        s: &Slots,
        [weight, raw]: [u64; 2],
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let outputs = NormSlots {
            copy: s.post_sum,
            out: s.post_x,
            raw,
        };
        self.embedding_norm([s.post_sum, s.row_ids, weight], &outputs, rows, width)
    }
}

/// `(projection, input, residual, output)` for each fused site in the template.
const FUSED: [[&str; 4]; 3] = [
    ["gdn.out", "gdn.gated.values", "hidden", "post.sum"],
    ["attn.out", "attn.gated.values", "hidden", "post.sum"],
    ["mlp8.down", "mlp8.act.values", "post.sum", "hidden"],
];

/// Extend lifetimes only when the fused schedule is selected; `separate` plans are untouched.
pub(super) fn prepare_selected(specs: &mut [BufferSpec]) -> Result<()> {
    if fp8_residual_schedule::current()?.is_fused() {
        extend_lifetimes(specs)?;
    }
    Ok(())
}

/// The fused kernel reads its input and residual and writes its output at the
/// projection's template step, one step before the template's add/norm wrote the
/// output. Without this, `post.sum` (first written by the GDN residual norm) could
/// alias `gdn.gated.values` or the projection buffers live at that step. Input,
/// residual and output intervals are widened to cover the projection step.
/// Lifetimes only grow. Validates every name before mutating.
fn extend_lifetimes(specs: &mut [BufferSpec]) -> Result<()> {
    let find = |name: &str| {
        specs
            .iter()
            .position(|spec| spec.name == name)
            .with_context(|| format!("FP8 fused residual plan is missing {name}"))
    };
    let mut sites = [(0_usize, [0_usize; 3]); FUSED.len()];
    for (site, [projection, input, residual, output]) in sites.iter_mut().zip(FUSED) {
        *site = (
            specs[find(&format!("{projection}.values"))?].first,
            [find(input)?, find(residual)?, find(output)?],
        );
    }
    for (step, buffers) in sites {
        for index in buffers {
            let spec = &mut specs[index];
            spec.first = spec.first.min(step);
            spec.last = spec.last.max(step);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn decode_pair_defaults_on_and_rejects_junk() {
        assert!(super::parse_pair(None).unwrap());
        assert!(!super::parse_pair(Some("off")).unwrap());
        assert!(super::parse_pair(Some("1")).is_err());
    }

    #[test]
    fn add_decode_defaults_static_and_rejects_junk() {
        use super::{AddDecode, parse_add_decode};
        assert_eq!(parse_add_decode(None).unwrap(), AddDecode::Static);
        for mode in [AddDecode::Dynamic, AddDecode::Static] {
            assert_eq!(parse_add_decode(Some(mode.name())).unwrap(), mode);
        }
        for junk in ["", "Static", "static ", "on", "1", "v2"] {
            assert!(parse_add_decode(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn static_add_entry_matches_k_and_whole_ctas_only() {
        use super::{STATIC_ADD_KERNELS, static_add_index};
        let name = |k, n| static_add_index(k, n).map(|index| STATIC_ADD_KERNELS[index].1);
        assert_eq!(name(6144, 5120), Some("fp8_a16_linear_add_decode_k6144"));
        assert_eq!(name(17408, 5120), Some("fp8_a16_linear_add_decode_k17408"));
        assert_eq!(name(6144, 16), Some("fp8_a16_linear_add_decode_k6144"));
        // Tail rows (N % 16 != 0) and empty N fall back to the dynamic kernel.
        assert_eq!(name(6144, 5128), None);
        assert_eq!(name(17408, 5121), None);
        assert_eq!(name(6144, 0), None);
        // K without an entry falls back, including other multiples of 256 and 512.
        for k in [256, 512, 5120, 6400, 17152, 17920] {
            assert_eq!(name(k, 5120), None, "{k}");
        }
        for (k, _) in STATIC_ADD_KERNELS {
            assert!(k.is_multiple_of(512) && k.is_multiple_of(256));
        }
    }

    use super::super::{
        plan::ArenaPlan,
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

    fn disjoint(plan: &ArenaPlan, left: &str, right: &str) -> bool {
        let (a, b) = (plan.get(left).unwrap(), plan.get(right).unwrap());
        a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset
    }

    #[test]
    fn unextended_template_lets_post_sum_start_after_the_gdn_projection() {
        let specs = forward_program(&qwen(), 1, false).unwrap();
        let find = |name: &str| specs.iter().find(|spec| spec.name == name).unwrap();
        assert!(find("post.sum").first > find("gdn.out.values").first);
    }

    #[test]
    fn fused_sites_keep_input_residual_and_output_disjoint() {
        for rows in [1, 16, 512] {
            let original = forward_program(&qwen(), rows, false).unwrap();
            let mut specs = original.clone();
            extend_lifetimes(&mut specs).unwrap();
            let touched: Vec<&str> = FUSED.iter().flat_map(|site| site[1..].to_vec()).collect();
            for (before, after) in original.iter().zip(&specs) {
                assert!(after.first <= before.first && after.last >= before.last);
                if !touched.contains(&after.name.as_str()) {
                    assert_eq!(before, after, "{}", after.name);
                }
            }
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            for [projection, input, residual, output] in FUSED {
                let step = specs
                    .iter()
                    .find(|spec| spec.name == format!("{projection}.values"))
                    .unwrap()
                    .first;
                for name in [input, residual, output] {
                    let spec = specs.iter().find(|spec| spec.name == name).unwrap();
                    assert!(
                        spec.first <= step && step <= spec.last,
                        "{name} at {projection}"
                    );
                }
                for (left, right) in [(input, residual), (input, output), (residual, output)] {
                    assert!(
                        disjoint(&plan, left, right),
                        "{left}/{right} at {rows} rows"
                    );
                }
            }
        }
    }

    #[test]
    fn missing_buffer_is_rejected_before_any_mutation() {
        let mut specs = forward_program(&qwen(), 1, false).unwrap();
        specs.retain(|spec| spec.name != "mlp8.act.values");
        let before = specs.clone();
        assert!(extend_lifetimes(&mut specs).is_err());
        assert_eq!(specs, before);
    }
}
