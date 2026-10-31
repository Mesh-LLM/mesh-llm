//! Process-fixed selector for the small-token (verify) projection kernels.
//!
//! `MESH_SPECIALIZE_VERIFY_SCHEDULE=baseline` keeps the earlier 2..=5-row path
//! (activation quantize plus `fp8_linear_exact4`/`fp8_verify_exact`, `nvfp4_linear`).
//! `ninfer` (default, as in NInfer) runs NInfer's A16 sliced-K Tensor Core projections (e31bc99,
//! `src/ops/linear/{fp8,nvfp4}/*_a16_sliced_k_mma.cuh`, see
//! `kernels/nvptx/a16_verify.rs`) on the BF16 activation directly, with no quantize launch,
//! for pinned K values, aligned operands and 2..=5 rows. FP8 projections at 2..=4 rows use
//! NInfer's exact-token CUDA-core kernels instead (`fp8_a16_simt.cuh`, see
//! `kernels/nvptx/a16_verify/simt.rs` and `simt_fp8`), as NInfer dispatches them; 5 rows
//! stay on sliced-K. Everything else falls back to the
//! current path. The kernels sum in a different order than the baseline (BF16 MMA
//! fragments, an in-CTA split-K reduction) and read BF16 activations, so verify logits are
//! not bit-identical to `baseline`.

mod attention_w4;
mod epilogues;
mod fiverow;
mod fp8_pair;
mod gdn_projection;
mod round_control;

use super::super::{
    driver::{Function, Module},
    resident_speculation::device_round,
};
use super::{
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::{MlpSlots, ProjectionSlots},
    weights::{Arithmetic, MlpWeights, ProjectionWeights},
};
use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    sync::OnceLock,
};

pub(super) const ENV: &str = "MESH_SPECIALIZE_VERIFY_SCHEDULE";
/// Rows admitted: the verify forward's range. The kernels themselves serve 1..=8.
pub(super) const MIN_ROWS: usize = 2;
pub(super) const MAX_ROWS: usize = 5;
/// FP8 rows served by NInfer's exact-token SIMT kernels; sliced-K serves the rest.
const SIMT_MAX_ROWS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Baseline,
    Ninfer,
}

/// The entries of `kernels/nvptx/a16_verify`: four sliced-K Tensor Core kernels and the
/// eight exact-token FP8 SIMT instances (`a16_verify/simt.rs`, named
/// `r<rows per warp>v<values per lane><s shared | p packed>_t<tokens>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kernel {
    Fp8W16S1,
    Fp8W8S2,
    Nvfp4Down,
    Nvfp4Swiglu,
    SimtR2V16ST2,
    SimtR2V16ST3,
    SimtR2V16ST4,
    SimtR2V16PT2,
    SimtR2V8PT4,
    SimtR1V16PT2,
    SimtR1V16PT3,
    SimtR1V16PT4,
}

const KERNELS: [Kernel; 12] = [
    Kernel::Fp8W16S1,
    Kernel::Fp8W8S2,
    Kernel::Nvfp4Down,
    Kernel::Nvfp4Swiglu,
    Kernel::SimtR2V16ST2,
    Kernel::SimtR2V16ST3,
    Kernel::SimtR2V16ST4,
    Kernel::SimtR2V16PT2,
    Kernel::SimtR2V8PT4,
    Kernel::SimtR1V16PT2,
    Kernel::SimtR1V16PT3,
    Kernel::SimtR1V16PT4,
];

impl Kernel {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Fp8W16S1 => "fp8_a16_small_t_w16s1",
            Self::Fp8W8S2 => "fp8_a16_small_t_w8s2",
            Self::Nvfp4Down => "nvfp4_a16_small_t_w4s2",
            Self::Nvfp4Swiglu => "nvfp4_swiglu_small_t_w8s2",
            Self::SimtR2V16ST2 => "fp8_a16_simt_r2v16s_t2",
            Self::SimtR2V16ST3 => "fp8_a16_simt_r2v16s_t3",
            Self::SimtR2V16ST4 => "fp8_a16_simt_r2v16s_t4",
            Self::SimtR2V16PT2 => "fp8_a16_simt_r2v16p_t2",
            Self::SimtR2V8PT4 => "fp8_a16_simt_r2v8p_t4",
            Self::SimtR1V16PT2 => "fp8_a16_simt_r1v16p_t2",
            Self::SimtR1V16PT3 => "fp8_a16_simt_r1v16p_t3",
            Self::SimtR1V16PT4 => "fp8_a16_simt_r1v16p_t4",
        }
    }
    fn index(self) -> usize {
        match self {
            Self::Fp8W16S1 => 0,
            Self::Fp8W8S2 => 1,
            Self::Nvfp4Down => 2,
            Self::Nvfp4Swiglu => 3,
            Self::SimtR2V16ST2 => 4,
            Self::SimtR2V16ST3 => 5,
            Self::SimtR2V16ST4 => 6,
            Self::SimtR2V16PT2 => 7,
            Self::SimtR2V8PT4 => 8,
            Self::SimtR1V16PT2 => 9,
            Self::SimtR1V16PT3 => 10,
            Self::SimtR1V16PT4 => 11,
        }
    }
    /// Threads per CTA (K warps x 32 for sliced-K; eight row warps for SIMT).
    pub(super) fn threads(self) -> u32 {
        match self {
            Self::Fp8W16S1 => 512,
            Self::Nvfp4Down => 128,
            Self::Fp8W8S2
            | Self::Nvfp4Swiglu
            | Self::SimtR2V16ST2
            | Self::SimtR2V16ST3
            | Self::SimtR2V16ST4
            | Self::SimtR2V16PT2
            | Self::SimtR2V8PT4
            | Self::SimtR1V16PT2
            | Self::SimtR1V16PT3
            | Self::SimtR1V16PT4 => 256,
        }
    }
    /// Output rows (channels for SwiGLU) one CTA owns.
    pub(super) fn rows_per_cta(self) -> usize {
        match self {
            Self::Nvfp4Swiglu | Self::SimtR1V16PT2 | Self::SimtR1V16PT3 | Self::SimtR1V16PT4 => 8,
            Self::Fp8W16S1
            | Self::Fp8W8S2
            | Self::Nvfp4Down
            | Self::SimtR2V16ST2
            | Self::SimtR2V16ST3
            | Self::SimtR2V16ST4
            | Self::SimtR2V16PT2
            | Self::SimtR2V8PT4 => 16,
        }
    }
}

/// NInfer's A16 2..=4-token FP8 schedule for one stream projection, by `(K, N, T)`. The
/// stream splits NInfer's joined parents, so the parent is recognized by the split
/// matrix's channel count (Qwen3.8-27B): GDN qkv 10240 / z 6144 and attention q+gate
/// 12288 / k, v 1024 (parents [16384,5120] / [14336,5120]), FP8 MLP gate/up 17408
/// (parent [34816,5120]), and K=6144/17408 for the linear-add sites (attention/GDN out,
/// FP8 MLP down). Sources (e31bc99): `gdn_input_proj/fp8/fp8_gdn_input_matrix.cu:17-28`
/// and `fp8_gdn_conv_fused.cu:39-47` (shared-phase V16 for 2..=4),
/// `attn_input_proj/fp8/fp8_attn_input_small_t.cu:21-29` (T=2 token-packed, 3..=4
/// shared), `linear_swiglu/fp8/fp8_linear_swiglu_a16.cu:23-29` (V16 shared for 2..=3,
/// V8 token-packed for 4; NInfer's AllowA8 policy uses A8 at 3..=4, which the stream
/// lacks) and `linear_add/fp8/fp8_linear_add_a16.cu:20-29` (one row per warp,
/// token-packed). The output head stays on sliced-K (`n248320_k5120.cu:22-27`).
fn simt_fp8(rows: usize, [width, channels]: [usize; 2]) -> Option<Kernel> {
    if rows > SIMT_MAX_ROWS {
        return None;
    }
    let kernel = match (width, channels, rows) {
        (6144 | 17_408, _, 2) => Kernel::SimtR1V16PT2,
        (6144 | 17_408, _, 3) => Kernel::SimtR1V16PT3,
        (6144 | 17_408, _, 4) => Kernel::SimtR1V16PT4,
        (5120, 10_240 | 6144 | 17_408, 2) => Kernel::SimtR2V16ST2,
        (5120, 12_288 | 1024, 2) => Kernel::SimtR2V16PT2,
        (5120, 10_240 | 6144 | 12_288 | 1024 | 17_408, 3) => Kernel::SimtR2V16ST3,
        (5120, 10_240 | 6144 | 12_288 | 1024, 4) => Kernel::SimtR2V16ST4,
        (5120, 17_408, 4) => Kernel::SimtR2V8PT4,
        _ => return None,
    };
    channels
        .is_multiple_of(kernel.rows_per_cta())
        .then_some(kernel)
}

/// Device addresses whose alignment the kernels' vector copies and stores depend on.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pointers {
    pub(super) input: u64,
    pub(super) weight: u64,
    pub(super) scale: u64,
    pub(super) values: u64,
    pub(super) raw: u64,
}

impl Pointers {
    /// `cp.async` 16-byte copies need 16-byte activation and code bases; `scale_align` is
    /// the element alignment of the scale plane (2 for BF16 rows, 4 for the NVFP4
    /// four-byte group copies); BF16 outputs need 2 and FP32 raw outputs 4.
    fn aligned(&self, scale_align: u64) -> bool {
        self.input.is_multiple_of(16)
            && self.weight.is_multiple_of(16)
            && self.scale.is_multiple_of(scale_align)
            && self.values.is_multiple_of(2)
            && self.raw.is_multiple_of(4)
    }
}

impl Schedule {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Ninfer => "ninfer",
        }
    }

    pub(super) fn is_ninfer(self) -> bool {
        self == Self::Ninfer
    }

    fn rows_admitted(self, rows: usize) -> bool {
        self.is_ninfer() && (MIN_ROWS..=MAX_ROWS).contains(&rows)
    }

    /// FP8 projection: NInfer's K=5120 schedule is 16 K warps / 1 stage (GDN input and
    /// head, `fp8_gdn_input_matrix.cu`, `n248320_k5120.cu`); K=6144 and K=17408 use 8 K
    /// warps / 2 stages (`shapes/n5120_k6144.cu`, `n5120_k17408.cu`). N must be a multiple
    /// of the 16-row CTA tile; N is otherwise free (the matrices here split NInfer's joined
    /// parents).
    pub(super) fn admit_fp8(
        self,
        rows: usize,
        [width, channels]: [usize; 2],
        p: &Pointers,
    ) -> Option<Kernel> {
        if !self.rows_admitted(rows) || channels == 0 {
            return None;
        }
        if let Some(kernel) = simt_fp8(rows, [width, channels]) {
            return p.aligned(2).then_some(kernel);
        }
        if !channels.is_multiple_of(16) {
            return None;
        }
        let kernel = match width {
            5120 => Kernel::Fp8W16S1,
            6144 | 17_408 => Kernel::Fp8W8S2,
            _ => return None,
        };
        p.aligned(2).then_some(kernel)
    }

    /// NVFP4 down projection (`n5120_k17408` sliced instance `<8, 4, 2>`), K=17408.
    pub(super) fn admit_nvfp4_down(
        self,
        rows: usize,
        [width, channels]: [usize; 2],
        p: &Pointers,
    ) -> Option<Kernel> {
        (self.rows_admitted(rows)
            && width == 17_408
            && channels != 0
            && channels.is_multiple_of(16)
            && p.aligned(4))
        .then_some(Kernel::Nvfp4Down)
    }

    /// NVFP4 gate/up with SwiGLU (`nvfp4_linear_swiglu_small_t.cu`, sliced `<8, 8, 2>`),
    /// K=5120; `pointers` carries the gate matrix, `up` the up matrix's `(weight, scale)`.
    pub(super) fn admit_nvfp4_swiglu(
        self,
        rows: usize,
        [width, channels]: [usize; 2],
        p: &Pointers,
        up: [u64; 2],
    ) -> Option<Kernel> {
        (self.rows_admitted(rows)
            && width == 5120
            && channels != 0
            && channels.is_multiple_of(8)
            && p.aligned(4)
            && up[0].is_multiple_of(16)
            && up[1].is_multiple_of(4))
        .then_some(Kernel::Nvfp4Swiglu)
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("baseline") => Ok(Schedule::Baseline),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        Some(other) => bail!("{ENV} must be baseline or ninfer (found {other:?})"),
    }
}

/// Parsed once per process; an unknown value is an error on every call.
pub(super) fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    match SCHEDULE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(schedule) => Ok(*schedule),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Handles resolved only under `ninfer`.
struct Handles<'m, 'ctx>([Function<'m, 'ctx>; KERNELS.len()]);

/// Selector state and dispatch counters held by `Functions`.
pub(super) struct Verify<'m, 'ctx> {
    attention_w4: attention_w4::AttentionW4<'m, 'ctx>,
    gdn_projection: gdn_projection::GdnProjection<'m, 'ctx>,
    epilogues: epilogues::Epilogues<'m, 'ctx>,
    fiverow: fiverow::Fiverow<'m, 'ctx>,
    schedule: Schedule,
    handles: Option<Handles<'m, 'ctx>>,
    selected: [Cell<usize>; KERNELS.len()],
    /// In-range (2..=5 row) launches the admission refused.
    fallback: Cell<usize>,
    /// Device-side round decision (`MESH_SPECIALIZE_MTP_DEVICE_ROUND`), created on demand.
    round: RefCell<Option<round_control::RoundControl<'m, 'ctx>>>,
    /// Paired two-matrix FP8 entry (`MESH_SPECIALIZE_VERIFY_FP8_PAIR=on`, ninfer only).
    pair: Option<Function<'m, 'ctx>>,
    paired: Cell<usize>,
}

impl<'m, 'ctx> Verify<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>) -> Result<Self> {
        let schedule = current()?;
        let handles = if schedule.is_ninfer() {
            let functions = KERNELS
                .iter()
                .map(|kernel| {
                    let symbol = crate::kernels::decode_codegen::selected_symbol(kernel.name())?;
                    module
                        .function(symbol)
                        .with_context(|| format!("resolve verify kernel {symbol}"))
                })
                .collect::<Result<Vec<_>>>()?;
            let resolved = functions
                .try_into()
                .map_err(|_| anyhow!("verify kernel handle count differs from KERNELS"))?;
            Some(Handles(resolved))
        } else {
            None
        };
        let pair = if schedule.is_ninfer() {
            fp8_pair::resolve(module)?
        } else {
            None
        };
        Ok(Self {
            attention_w4: attention_w4::AttentionW4::new(module, schedule)?,
            gdn_projection: gdn_projection::GdnProjection::new(module, schedule)?,
            epilogues: epilogues::Epilogues::new(module, schedule.is_ninfer())?,
            fiverow: fiverow::Fiverow::new(module, schedule)?,
            schedule,
            handles,
            selected: Default::default(),
            fallback: Cell::new(0),
            round: RefCell::new(None),
            pair,
            paired: Cell::new(0),
        })
    }

    pub(super) fn schedule(&self) -> Schedule {
        self.schedule
    }

    /// Record the admission outcome and return the handle for an admitted kernel. Counts
    /// only launches inside the schedule's row range; `baseline` never counts.
    fn pick(
        &self,
        rows: usize,
        admitted: Option<Kernel>,
    ) -> Result<Option<(Kernel, &Function<'m, 'ctx>)>> {
        if !self.schedule.rows_admitted(rows) {
            return Ok(None);
        }
        let Some(kernel) = admitted else {
            self.fallback.set(self.fallback.get().saturating_add(1));
            return Ok(None);
        };
        let counter = &self.selected[kernel.index()];
        counter.set(counter.get().saturating_add(1));
        let handles = self
            .handles
            .as_ref()
            .context("verify kernel handles were not resolved")?;
        Ok(Some((kernel, &handles.0[kernel.index()])))
    }

    pub(super) fn report(&self) -> Value {
        json!({
            "requested": self.schedule.name(),
            "attention_w4": self.attention_w4.report(),
            "gdn_projection": self.gdn_projection.report().unwrap_or_else(|error| json!({"error": error.to_string()})),
            "epilogues": self.epilogues.report(),
            "fiverow_projection": self.fiverow.report().unwrap_or_else(|error| json!({"error": error.to_string()})),
            "env": ENV,
            "kernels": KERNELS.map(Kernel::name),
            "scope": "stream forwards of 2..=5 rows: FP8 projections at 2..=4 rows on NInfer's exact-token SIMT kernels for the shapes NInfer runs SIMT on, at 5 rows (and other 2..=4 shapes with K 5120/6144/17408, N % 16 == 0) on sliced-K; NVFP4 gate/up SwiGLU (K 5120, N % 8 == 0) and NVFP4 down (K 17408) on sliced-K; BF16 activations, no quantize launch; everything else uses the baseline path",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_fp8_w16s1": self.selected[0].get(),
            "selected_fp8_w8s2": self.selected[1].get(),
            "selected_nvfp4_down": self.selected[2].get(),
            "selected_nvfp4_swiglu": self.selected[3].get(),
            "selected_fp8_simt": KERNELS[4..]
                .iter()
                .map(|kernel| {
                    let count = self.selected[kernel.index()].get();
                    (kernel.name().to_owned(), json!(count))
                })
                .collect::<serde_json::Map<_, _>>(),
            "fallback_in_range": self.fallback.get(),
            "fp8_pair": {
                "env": fp8_pair::ENV,
                "kernel": fp8_pair::KERNEL,
                "resolved": self.pair.is_some(),
                "launches": self.paired.get(),
            },
            "device_round": {
                "env": device_round::ENV,
                "mode": device_round::current().map_or("invalid", device_round::Mode::name),
                "kernel_resolved": self.round.try_borrow().is_ok_and(|slot| slot.is_some()),
            },
            "handles_resolved": self.handles.is_some(),
        })
    }
}

impl Enqueue<'_, '_, '_, '_> {
    /// Launch an FP8 small-token A16 projection when the `ninfer` verify schedule admits
    /// it, and report whether it did. Arguments `(input, weight, weight_scale, out,
    /// unrounded, n, k, tokens)`, grid `n / rows_per_cta` (16, or 8 for the one-row-per-warp
    /// SIMT entries), block 512 (sliced-K K=5120) or 256, static shared memory only. The kernel reads `input` while writing `values`/`raw`; the planner's
    /// FP8 projection op lists `input` as a read, so they never alias.
    pub(super) fn verify_fp8(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<bool> {
        if !matches!(w.arithmetic, Arithmetic::Fp8) {
            return Ok(false);
        }
        if self.verify_gdn_projection(w, input, s, rows)? {
            return Ok(true);
        }
        let verify = &self.kernels.verify;
        let p = Pointers {
            input,
            weight: w.weight,
            scale: w.scale,
            values: s.values,
            raw: s.raw,
        };
        let admitted = verify.schedule().admit_fp8(rows, [w.width, w.channels], &p);
        let Some((kernel, function)) = verify.pick(rows, admitted)? else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, s.values, s.raw])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .u32(to_u32(rows)?);
        let grid = [to_u32(w.channels / kernel.rows_per_cta())?, 1, 1];
        self.launch(function, grid, [kernel.threads(), 1, 1], args)?;
        Ok(true)
    }

    /// NVFP4 down projection: `(input, codes, scales, out, unrounded, n, k, tokens,
    /// alpha)` with `alpha` the reciprocal weight divisor; grid `n / 16`, block 128. The
    /// kernel reads `input` during the second projection op, which the planner models
    /// only for FP8; `prepare_selected` extends the input's lifetime to cover it.
    pub(super) fn verify_nvfp4(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<bool> {
        let Arithmetic::Nvfp4 {
            inverse_weight_divisor: alpha,
            ..
        } = w.arithmetic
        else {
            return Ok(false);
        };
        let verify = &self.kernels.verify;
        let p = Pointers {
            input,
            weight: w.weight,
            scale: w.scale,
            values: s.values,
            raw: s.raw,
        };
        let admitted = verify
            .schedule()
            .admit_nvfp4_down(rows, [w.width, w.channels], &p);
        let Some((kernel, function)) = verify.pick(rows, admitted)? else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, s.values, s.raw])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .u32(to_u32(rows)?)
            .f32(alpha);
        let grid = [to_u32(w.channels / kernel.rows_per_cta())?, 1, 1];
        self.launch(function, grid, [kernel.threads(), 1, 1], args)?;
        Ok(true)
    }

    /// Fused NVFP4 gate/up SwiGLU for 2..=5 rows: `(input, gate codes, gate scales, up
    /// codes, up scales, activation, channels, width, tokens, gate alpha, up alpha)`, grid
    /// `channels / 8`, block 256. Writes only `s.activation[0]`, like `nvfp4_swiglu_a16`.
    pub(super) fn nvfp4_swiglu_verify(
        &self,
        w: &MlpWeights,
        input: u64,
        s: &MlpSlots,
        rows: usize,
    ) -> Result<bool> {
        let (
            Arithmetic::Nvfp4 {
                inverse_weight_divisor: gate_alpha,
                ..
            },
            Arithmetic::Nvfp4 {
                inverse_weight_divisor: up_alpha,
                ..
            },
        ) = (w.gate.arithmetic, w.up.arithmetic)
        else {
            return Ok(false);
        };
        if w.gate.width != w.up.width || w.gate.channels != w.up.channels {
            return Ok(false);
        }
        let verify = &self.kernels.verify;
        let p = Pointers {
            input,
            weight: w.gate.weight,
            scale: w.gate.scale,
            values: s.activation[0],
            raw: 0,
        };
        let admitted = verify.schedule().admit_nvfp4_swiglu(
            rows,
            [w.gate.width, w.gate.channels],
            &p,
            [w.up.weight, w.up.scale],
        );
        let Some((kernel, function)) = verify.pick(rows, admitted)? else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[
                input,
                w.gate.weight,
                w.gate.scale,
                w.up.weight,
                w.up.scale,
                s.activation[0],
            ])
            .u32(to_u32(w.gate.channels)?)
            .u32(to_u32(w.gate.width)?)
            .u32(to_u32(rows)?)
            .f32(gate_alpha)
            .f32(up_alpha);
        let grid = [to_u32(w.gate.channels / kernel.rows_per_cta())?, 1, 1];
        self.launch(function, grid, [kernel.threads(), 1, 1], args)?;
        Ok(true)
    }
}

const DOWN_INPUT: &str = "mlp4.act.values";
const DOWN_OUTPUT: &str = "mlp4.down.values";

/// Extend lifetimes only when `ninfer` is selected; `baseline` plans are untouched.
pub(super) fn prepare_selected(specs: &mut [BufferSpec]) -> Result<()> {
    if current()?.is_ninfer() {
        super::nvfp4_swiglu_a16::extend_lifetimes(specs)?;
        extend_down_input(specs)?;
        epilogues::prepare_selected(specs)?;
        fiverow::prepare_selected(specs)?;
    }
    Ok(())
}

/// The NVFP4 down kernel reads its BF16 input in the projection's second op, but the
/// template models that input as read only by the quantize op. Keep it live through the
/// first write of the projection output. Lifetimes only grow; both names are validated
/// before mutating.
fn extend_down_input(specs: &mut [BufferSpec]) -> Result<()> {
    let find = |name: &str| {
        specs
            .iter()
            .position(|spec| spec.name == name)
            .with_context(|| format!("verify schedule plan is missing {name}"))
    };
    let (input, output) = (find(DOWN_INPUT)?, find(DOWN_OUTPUT)?);
    let step = specs[output].first;
    specs[input].last = specs[input].last.max(step);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{
        plan::ArenaPlan,
        program::{Shapes, forward_program},
    };
    use super::*;

    const ALIGNED: Pointers = Pointers {
        input: 0x1000,
        weight: 0x2000,
        scale: 0x3004,
        values: 0x4002,
        raw: 0x5004,
    };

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
    fn defaults_to_ninfer_and_rejects_unknown_values() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("baseline")).unwrap(), Schedule::Baseline);
        assert_eq!(parse(Some("ninfer")).unwrap(), Schedule::Ninfer);
        for schedule in [Schedule::Baseline, Schedule::Ninfer] {
            assert_eq!(parse(Some(schedule.name())).unwrap(), schedule);
        }
        for junk in ["", "NINFER", "ninfer ", "a16", "sliced-k", "1", "on"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn baseline_admits_nothing() {
        let b = Schedule::Baseline;
        assert!(b.admit_fp8(5, [5120, 12_288], &ALIGNED).is_none());
        assert!(b.admit_nvfp4_down(5, [17_408, 5120], &ALIGNED).is_none());
        assert!(
            b.admit_nvfp4_swiglu(5, [5120, 17_408], &ALIGNED, [0x6000, 0x7004])
                .is_none()
        );
    }

    #[test]
    fn fp8_five_rows_stay_on_sliced_k() {
        let n = Schedule::Ninfer;
        assert_eq!(
            n.admit_fp8(5, [5120, 12_288], &ALIGNED),
            Some(Kernel::Fp8W16S1)
        );
        assert_eq!(
            n.admit_fp8(5, [5120, 17_408], &ALIGNED),
            Some(Kernel::Fp8W16S1)
        );
        assert_eq!(
            n.admit_fp8(5, [6144, 5120], &ALIGNED),
            Some(Kernel::Fp8W8S2)
        );
        assert_eq!(
            n.admit_fp8(5, [17_408, 5120], &ALIGNED),
            Some(Kernel::Fp8W8S2)
        );
        for rows in [0, 1, 6, 8, 16, 512] {
            assert!(
                n.admit_fp8(rows, [5120, 12_288], &ALIGNED).is_none(),
                "{rows}"
            );
        }
    }

    #[test]
    fn fp8_two_to_four_rows_follow_ninfer_simt_instances() {
        type K = Kernel;
        let n = Schedule::Ninfer;
        let cases = [
            // GDN qkv / z: shared-phase V16 at every T.
            (
                [5120, 10_240],
                [K::SimtR2V16ST2, K::SimtR2V16ST3, K::SimtR2V16ST4],
            ),
            (
                [5120, 6144],
                [K::SimtR2V16ST2, K::SimtR2V16ST3, K::SimtR2V16ST4],
            ),
            // Attention q+gate / k / v: token-packed at T=2, shared at 3..=4.
            (
                [5120, 12_288],
                [K::SimtR2V16PT2, K::SimtR2V16ST3, K::SimtR2V16ST4],
            ),
            (
                [5120, 1024],
                [K::SimtR2V16PT2, K::SimtR2V16ST3, K::SimtR2V16ST4],
            ),
            // FP8 SwiGLU gate/up: shared V16 at 2..=3, token-packed V8 at 4.
            (
                [5120, 17_408],
                [K::SimtR2V16ST2, K::SimtR2V16ST3, K::SimtR2V8PT4],
            ),
            // Linear-add shapes: one row per warp, token-packed.
            (
                [6144, 5120],
                [K::SimtR1V16PT2, K::SimtR1V16PT3, K::SimtR1V16PT4],
            ),
            (
                [17_408, 5120],
                [K::SimtR1V16PT2, K::SimtR1V16PT3, K::SimtR1V16PT4],
            ),
        ];
        for (shape, expected) in cases {
            for (rows, kernel) in (2..=4).zip(expected) {
                assert_eq!(
                    n.admit_fp8(rows, shape, &ALIGNED),
                    Some(kernel),
                    "{shape:?} {rows}"
                );
            }
        }
        assert!(
            Schedule::Baseline
                .admit_fp8(3, [5120, 10_240], &ALIGNED)
                .is_none()
        );
        let values = Pointers {
            values: 0x4001,
            ..ALIGNED
        };
        assert!(n.admit_fp8(3, [5120, 10_240], &values).is_none());
    }

    #[test]
    fn fp8_shapes_outside_the_simt_table_keep_sliced_k_admission() {
        let n = Schedule::Ninfer;
        for rows in 2..=4 {
            assert_eq!(
                n.admit_fp8(rows, [5120, 4096], &ALIGNED),
                Some(Kernel::Fp8W16S1)
            );
            assert_eq!(
                n.admit_fp8(rows, [5120, 248_320], &ALIGNED),
                Some(Kernel::Fp8W16S1)
            );
            assert!(n.admit_fp8(rows, [4096, 5120], &ALIGNED).is_none());
            assert!(n.admit_fp8(rows, [5120, 1000], &ALIGNED).is_none());
            assert!(n.admit_fp8(rows, [6144, 5124], &ALIGNED).is_none());
        }
    }

    #[test]
    fn fp8_rejects_other_shapes_and_misaligned_operands() {
        let n = Schedule::Ninfer;
        for shape in [
            [4096, 5120],
            [5120 + 16, 5120],
            [5120, 0],
            [5120, 1000],
            [5120, 1031],
        ] {
            assert!(n.admit_fp8(5, shape, &ALIGNED).is_none(), "{shape:?}");
        }
        let input = Pointers {
            input: 0x1008,
            ..ALIGNED
        };
        let weight = Pointers {
            weight: 0x2008,
            ..ALIGNED
        };
        let scale = Pointers {
            scale: 0x3001,
            ..ALIGNED
        };
        let values = Pointers {
            values: 0x4001,
            ..ALIGNED
        };
        let raw = Pointers {
            raw: 0x5002,
            ..ALIGNED
        };
        for p in [input, weight, scale, values, raw] {
            assert!(n.admit_fp8(5, [5120, 12_288], &p).is_none());
        }
    }

    #[test]
    fn nvfp4_admission_is_pinned_to_the_mlp_shapes() {
        let n = Schedule::Ninfer;
        let up = [0x6000, 0x7004];
        for rows in 2..=5 {
            assert_eq!(
                n.admit_nvfp4_down(rows, [17_408, 5120], &ALIGNED),
                Some(Kernel::Nvfp4Down)
            );
            assert_eq!(
                n.admit_nvfp4_swiglu(rows, [5120, 17_408], &ALIGNED, up),
                Some(Kernel::Nvfp4Swiglu)
            );
        }
        assert!(n.admit_nvfp4_down(1, [17_408, 5120], &ALIGNED).is_none());
        assert!(n.admit_nvfp4_down(6, [17_408, 5120], &ALIGNED).is_none());
        assert!(n.admit_nvfp4_down(5, [6144, 5120], &ALIGNED).is_none());
        assert!(n.admit_nvfp4_down(5, [17_408, 5128], &ALIGNED).is_none());
        assert!(
            n.admit_nvfp4_swiglu(5, [5120, 17_412], &ALIGNED, up)
                .is_none()
        );
        assert!(
            n.admit_nvfp4_swiglu(5, [6144, 17_408], &ALIGNED, up)
                .is_none()
        );
        assert!(
            n.admit_nvfp4_swiglu(5, [5120, 17_408], &ALIGNED, [0x6008, 0x7004])
                .is_none()
        );
        assert!(
            n.admit_nvfp4_swiglu(5, [5120, 17_408], &ALIGNED, [0x6000, 0x7002])
                .is_none()
        );
        let scale = Pointers {
            scale: 0x3002,
            ..ALIGNED
        };
        assert!(n.admit_nvfp4_down(5, [17_408, 5120], &scale).is_none());
    }

    #[test]
    fn kernel_launch_geometry_matches_the_pinned_schedules() {
        assert_eq!(Kernel::Fp8W16S1.threads(), 16 * 32);
        assert_eq!(Kernel::Fp8W8S2.threads(), 8 * 32);
        assert_eq!(Kernel::Nvfp4Down.threads(), 4 * 32);
        assert_eq!(Kernel::Nvfp4Swiglu.threads(), 8 * 32);
        assert_eq!(Kernel::Nvfp4Swiglu.rows_per_cta(), 8);
        assert_eq!(Kernel::SimtR2V16ST3.threads(), 8 * 32);
        assert_eq!(Kernel::SimtR2V16ST3.rows_per_cta(), 8 * 2);
        assert_eq!(Kernel::SimtR1V16PT2.rows_per_cta(), 8);
        let mut names: Vec<_> = KERNELS.iter().map(|kernel| kernel.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), KERNELS.len());
        for (index, kernel) in KERNELS.iter().enumerate() {
            assert_eq!(kernel.index(), index);
        }
    }

    #[test]
    fn down_input_stays_live_and_disjoint_from_the_down_output() {
        for rows in [2, 5, 16, 512] {
            let original = forward_program(&qwen(), rows, false).unwrap();
            let mut specs = original.clone();
            extend_down_input(&mut specs).unwrap();
            for (before, after) in original.iter().zip(&specs) {
                assert!(after.first <= before.first && after.last >= before.last);
                if after.name != DOWN_INPUT {
                    assert_eq!(before, after, "{}", after.name);
                }
            }
            let output_first = specs.iter().find(|s| s.name == DOWN_OUTPUT).unwrap().first;
            let input = specs.iter().find(|s| s.name == DOWN_INPUT).unwrap();
            assert!(input.last >= output_first);
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            let (a, b) = (
                plan.get(DOWN_INPUT).unwrap(),
                plan.get(DOWN_OUTPUT).unwrap(),
            );
            assert!(a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset);
        }
    }

    #[test]
    fn missing_down_buffer_is_rejected_before_any_mutation() {
        for name in [DOWN_INPUT, DOWN_OUTPUT] {
            let mut specs = forward_program(&qwen(), 5, false).unwrap();
            specs.retain(|spec| spec.name != name);
            let before = specs.clone();
            assert!(extend_down_input(&mut specs).is_err());
            assert_eq!(specs, before);
        }
    }
}
