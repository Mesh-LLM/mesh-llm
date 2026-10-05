//! Process-fixed selector for the small-token (verify) projection kernels.
//!
//! `MESH_SPECIALIZE_VERIFY_SCHEDULE=baseline` keeps the earlier 2..=5-row path
//! (activation quantize plus `fp8_linear_exact4`/`fp8_verify_exact`, `nvfp4_linear`).
//! `ninfer` (default, as in NInfer) runs NInfer's A16 sliced-K Tensor Core projections (e31bc99,
//! `src/ops/linear/{fp8,nvfp4}/*_a16_sliced_k_mma.cuh`, see
//! `kernels/nvptx/a16_verify.rs`) on the BF16 activation directly, with no quantize launch,
//! for pinned K values, aligned operands and 2..=5 rows. Everything else falls back to the
//! current path. The kernels sum in a different order than the baseline (BF16 MMA
//! fragments, an in-CTA split-K reduction) and read BF16 activations, so verify logits are
//! not bit-identical to `baseline`.

use super::{
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::{MlpSlots, ProjectionSlots},
    weights::{Arithmetic, MlpWeights, ProjectionWeights},
};
use super::super::driver::{Function, Module};
use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::{Value, json};
use std::{cell::Cell, sync::OnceLock};

pub(super) const ENV: &str = "MESH_SPECIALIZE_VERIFY_SCHEDULE";
/// Rows admitted: the verify forward's range. The kernels themselves serve 1..=8.
pub(super) const MIN_ROWS: usize = 2;
pub(super) const MAX_ROWS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Baseline,
    Ninfer,
}

/// The four entries of `kernels/nvptx/a16_verify`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kernel {
    Fp8W16S1,
    Fp8W8S2,
    Nvfp4Down,
    Nvfp4Swiglu,
}

const KERNELS: [Kernel; 4] = [
    Kernel::Fp8W16S1,
    Kernel::Fp8W8S2,
    Kernel::Nvfp4Down,
    Kernel::Nvfp4Swiglu,
];

impl Kernel {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Fp8W16S1 => "fp8_a16_small_t_w16s1",
            Self::Fp8W8S2 => "fp8_a16_small_t_w8s2",
            Self::Nvfp4Down => "nvfp4_a16_small_t_w4s2",
            Self::Nvfp4Swiglu => "nvfp4_swiglu_small_t_w8s2",
        }
    }
    fn index(self) -> usize {
        match self {
            Self::Fp8W16S1 => 0,
            Self::Fp8W8S2 => 1,
            Self::Nvfp4Down => 2,
            Self::Nvfp4Swiglu => 3,
        }
    }
    /// Threads per CTA (K warps x 32).
    pub(super) fn threads(self) -> u32 {
        match self {
            Self::Fp8W16S1 => 512,
            Self::Fp8W8S2 | Self::Nvfp4Swiglu => 256,
            Self::Nvfp4Down => 128,
        }
    }
    /// Output rows (channels for SwiGLU) one CTA owns.
    pub(super) fn rows_per_cta(self) -> usize {
        match self {
            Self::Nvfp4Swiglu => 8,
            _ => 16,
        }
    }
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
        if !self.rows_admitted(rows) || channels == 0 || !channels.is_multiple_of(16) {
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
struct Handles<'m, 'ctx>([Function<'m, 'ctx>; 4]);

/// Selector state and dispatch counters held by `Functions`.
pub(super) struct Verify<'m, 'ctx> {
    schedule: Schedule,
    handles: Option<Handles<'m, 'ctx>>,
    selected: [Cell<usize>; 4],
    /// In-range (2..=5 row) launches the admission refused.
    fallback: Cell<usize>,
}

impl<'m, 'ctx> Verify<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>) -> Result<Self> {
        let schedule = current()?;
        let handles = if schedule.is_ninfer() {
            let get = |kernel: Kernel| {
                module
                    .function(kernel.name())
                    .with_context(|| format!("resolve verify kernel {}", kernel.name()))
            };
            Some(Handles([
                get(KERNELS[0])?,
                get(KERNELS[1])?,
                get(KERNELS[2])?,
                get(KERNELS[3])?,
            ]))
        } else {
            None
        };
        Ok(Self {
            schedule,
            handles,
            selected: Default::default(),
            fallback: Cell::new(0),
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
            "env": ENV,
            "kernels": KERNELS.map(Kernel::name),
            "scope": "stream forwards of 2..=5 rows: FP8 projections with K 5120/6144/17408 (N % 16 == 0), NVFP4 gate/up SwiGLU (K 5120, N % 8 == 0) and NVFP4 down (K 17408); BF16 activations, no quantize launch; everything else uses the baseline path",
            "counts_are": "host selection decisions, including capture, excluding graph replays; not GPU launch counts",
            "selected_fp8_w16s1": self.selected[0].get(),
            "selected_fp8_w8s2": self.selected[1].get(),
            "selected_nvfp4_down": self.selected[2].get(),
            "selected_nvfp4_swiglu": self.selected[3].get(),
            "fallback_in_range": self.fallback.get(),
            "handles_resolved": self.handles.is_some(),
        })
    }
}

impl Enqueue<'_, '_, '_, '_> {
    /// Launch an FP8 small-token A16 projection when the `ninfer` verify schedule admits
    /// it, and report whether it did. Arguments `(input, weight, weight_scale, out,
    /// unrounded, n, k, tokens)`, grid `n / 16`, block 512 (K=5120) or 256, static shared
    /// memory only. The kernel reads `input` while writing `values`/`raw`; the planner's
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
        assert!(b.admit_nvfp4_swiglu(5, [5120, 17_408], &ALIGNED, [0x6000, 0x7004]).is_none());
    }

    #[test]
    fn fp8_selects_ninfer_schedule_by_k_for_two_to_five_rows() {
        let n = Schedule::Ninfer;
        for rows in 2..=5 {
            assert_eq!(n.admit_fp8(rows, [5120, 12_288], &ALIGNED), Some(Kernel::Fp8W16S1));
            assert_eq!(n.admit_fp8(rows, [5120, 17_408], &ALIGNED), Some(Kernel::Fp8W16S1));
            assert_eq!(n.admit_fp8(rows, [6144, 5120], &ALIGNED), Some(Kernel::Fp8W8S2));
            assert_eq!(n.admit_fp8(rows, [17_408, 5120], &ALIGNED), Some(Kernel::Fp8W8S2));
        }
        for rows in [0, 1, 6, 8, 16, 512] {
            assert!(n.admit_fp8(rows, [5120, 12_288], &ALIGNED).is_none(), "{rows}");
        }
    }

    #[test]
    fn fp8_rejects_other_shapes_and_misaligned_operands() {
        let n = Schedule::Ninfer;
        for shape in [[4096, 5120], [5120 + 16, 5120], [5120, 0], [5120, 1000], [5120, 1031]] {
            assert!(n.admit_fp8(5, shape, &ALIGNED).is_none(), "{shape:?}");
        }
        let input = Pointers { input: 0x1008, ..ALIGNED };
        let weight = Pointers { weight: 0x2008, ..ALIGNED };
        let scale = Pointers { scale: 0x3001, ..ALIGNED };
        let values = Pointers { values: 0x4001, ..ALIGNED };
        let raw = Pointers { raw: 0x5002, ..ALIGNED };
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
        assert!(n.admit_nvfp4_swiglu(5, [5120, 17_412], &ALIGNED, up).is_none());
        assert!(n.admit_nvfp4_swiglu(5, [6144, 17_408], &ALIGNED, up).is_none());
        assert!(n.admit_nvfp4_swiglu(5, [5120, 17_408], &ALIGNED, [0x6008, 0x7004]).is_none());
        assert!(n.admit_nvfp4_swiglu(5, [5120, 17_408], &ALIGNED, [0x6000, 0x7002]).is_none());
        let scale = Pointers { scale: 0x3002, ..ALIGNED };
        assert!(n.admit_nvfp4_down(5, [17_408, 5120], &scale).is_none());
    }

    #[test]
    fn kernel_launch_geometry_matches_the_pinned_schedules() {
        assert_eq!(Kernel::Fp8W16S1.threads(), 16 * 32);
        assert_eq!(Kernel::Fp8W8S2.threads(), 8 * 32);
        assert_eq!(Kernel::Nvfp4Down.threads(), 4 * 32);
        assert_eq!(Kernel::Nvfp4Swiglu.threads(), 8 * 32);
        assert_eq!(Kernel::Nvfp4Swiglu.rows_per_cta(), 8);
        let names: Vec<_> = KERNELS.iter().map(|kernel| kernel.name()).collect();
        assert_eq!(names.len(), 4);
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
            let (a, b) = (plan.get(DOWN_INPUT).unwrap(), plan.get(DOWN_OUTPUT).unwrap());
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
