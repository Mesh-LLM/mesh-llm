//! C-1/D-1/C-2 (`prefill-wave2-20261114`): the 384-thread warp-specialized NVFP4 TMA prefill
//! entries (`_ws`, `_ws_hint`) against the default 256-thread `_ldm` entries and the original
//! `ld.shared` `_tma` entries, at both model shapes (SwiGLU N=17,408 K=5,120; down N=5,120
//! K=17,408). Zero tolerance: every BF16 output word of every candidate must equal `_ldm`, and
//! `_tma` (an independent operand path) must equal `_ldm` too. Maps, grids, block sizes and
//! shared bytes are those of `stream_forward/nvfp4_swiglu_tma.rs`; activation maps describe a
//! 2,048-row plan as in production, so partial last tiles exercise the masked rows.
//! Timing (`timing`) is kernel-only CUDA-event time on the same operands, not model prefill.
use super::driver::{
    Buffer, Context, Event, Function, Module,
    graph::tensor_map::{Promotion, Swizzle, Tiled2d},
};
use crate::kernels::ptx_launch_bounds::nvfp4_tma_ws::{MAX_REGISTERS, THREADS as WS_THREADS};
use crate::nvfp4_linear_reference::swizzle_weight_scales;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 17_408;
const PLAN_ROWS: usize = 2048;
const SHARED: u32 = 91_200;
const FACTOR: f32 = 0.012_345_678;
const GUARD: usize = 256;
const POISON: u8 = 0xa5;
/// Second reference poison: a word counts as unwritten only if it holds the poison in both
/// reference runs (0xa5a5 is itself a valid BF16 output, about -2.9e-16).
const POISON_ALT: u8 = 0x5a;
/// SwiGLU takes the TMA route from 256 rows, the down projection from 1,024.
const SWIGLU_ROWS: [usize; 7] = [256, 257, 511, 1023, 1024, 2047, 2048];
const DOWN_ROWS: [usize; 4] = [1024, 1025, 2047, 2048];
/// Down rows also run with `residual == out` (the production in-place contract).
const IN_PLACE_ROWS: [usize; 2] = [1025, 2048];
const WARMUPS: usize = 5;
const TIMED: usize = 50;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Swiglu,
    Down,
}

impl Kind {
    const fn prefix(self) -> &'static str {
        match self {
            Self::Swiglu => "nvfp4_a4_swiglu_prefill_tma",
            Self::Down => "nvfp4_a4_linear_add_prefill_tma",
        }
    }

    /// `[N, K]` of the launch.
    const fn shape(self) -> [usize; 2] {
        match self {
            Self::Swiglu => [INTERMEDIATE, HIDDEN],
            Self::Down => [HIDDEN, INTERMEDIATE],
        }
    }

    const fn grid(self, m: usize) -> [usize; 2] {
        match self {
            Self::Swiglu => [INTERMEDIATE / 64, m.div_ceil(256)],
            Self::Down => [HIDDEN / 128, m.div_ceil(256)],
        }
    }
}

/// `(suffix, block threads)`; the first is the reference.
const ARMS: [(&str, u32); 4] = [
    ("_ldm", 256),
    ("", 256),
    ("_ws", WS_THREADS),
    ("_ws_hint", WS_THREADS),
];

/// SplitMix64.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn bytes(&mut self, count: usize) -> Vec<u8> {
        (0..count).map(|_| self.next() as u8).collect()
    }

    /// Positive finite UE4M3 group scales in [0.5, 1.875].
    fn scales(&mut self, count: usize) -> Vec<u8> {
        (0..count)
            .map(|_| 0x30 + (self.next() % 0x10) as u8)
            .collect()
    }

    /// Finite BF16 residuals in [-8, 8].
    fn residual(&mut self, count: usize) -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                let value = (self.next() % 2049) as f32 / 128.0 - 8.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }
}

fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

/// A device buffer with `GUARD` poisoned bytes on both sides of its payload.
struct Guarded<'a> {
    buffer: Buffer<'a>,
    bytes: usize,
    poison: u8,
}

impl<'a> Guarded<'a> {
    fn new(ctx: &'a Context, payload: Option<&[u8]>, bytes: usize, poison: u8) -> Result<Self> {
        let buffer = Buffer::new(ctx, bytes + 2 * GUARD)?;
        buffer.upload(&vec![poison; bytes + 2 * GUARD])?;
        if let Some(payload) = payload {
            buffer.upload_at(GUARD, payload)?;
        }
        Ok(Self {
            buffer,
            bytes,
            poison,
        })
    }

    fn pointer(&self) -> u64 {
        self.buffer.pointer() + GUARD as u64
    }

    fn read(&self) -> Result<(Vec<u8>, bool)> {
        let mut bytes = vec![0; self.bytes + 2 * GUARD];
        self.buffer.download(&mut bytes)?;
        let guards = bytes[..GUARD]
            .iter()
            .chain(&bytes[GUARD + self.bytes..])
            .all(|&b| b == self.poison);
        Ok((bytes[GUARD..GUARD + self.bytes].to_vec(), guards))
    }
}

fn encode<'a>(ctx: &'a Context, map: Tiled2d) -> Result<Buffer<'a>> {
    upload(ctx, &map.encode(ctx)?.0)
}

/// As `nvfp4_swiglu_tma::codes` / `scales` / `swizzled_scales`.
fn code_map(
    address: u64,
    rows: usize,
    width: usize,
    box_rows: u32,
    promotion: Promotion,
) -> Tiled2d {
    let row_bytes = (width / 2) as u64;
    Tiled2d {
        address,
        rows: rows as u64,
        columns: row_bytes,
        row_bytes,
        box_rows,
        box_columns: 64,
        swizzle: Swizzle::Bytes64,
        promotion,
    }
}

fn scale_map(address: u64, rows: usize, width: usize) -> Tiled2d {
    let row_bytes = (width / 16) as u64;
    Tiled2d {
        address,
        rows: rows as u64,
        columns: row_bytes,
        row_bytes,
        box_rows: 256,
        box_columns: 16,
        swizzle: Swizzle::None,
        promotion: Promotion::None,
    }
}

fn swizzled_map(address: u64, channels: usize, width: usize) -> Tiled2d {
    Tiled2d {
        address,
        rows: (2 * channels.div_ceil(128) * (width / 64)) as u64,
        columns: 256,
        row_bytes: 256,
        box_rows: 8,
        box_columns: 256,
        swizzle: Swizzle::None,
        promotion: Promotion::None,
    }
}

/// Operands of one shape: activation codes/scales for the 2,048-row plan, one (down) or two
/// (gate, up) weight matrices, residual words, and the encoded maps in launch order.
struct Operands<'a> {
    a: Buffer<'a>,
    sa: Buffer<'a>,
    w: Vec<(Buffer<'a>, Buffer<'a>)>,
    residual: Vec<u8>,
    maps: Vec<Buffer<'a>>,
}

impl<'a> Operands<'a> {
    fn new(ctx: &'a Context, kind: Kind) -> Result<Self> {
        let [n, k] = kind.shape();
        let mut stream = Stream(0x5eed_0002_0384 ^ n as u64);
        let a = upload(ctx, &stream.bytes(PLAN_ROWS * k / 2))?;
        let sa = upload(ctx, &stream.scales(PLAN_ROWS * k / 16))?;
        let matrices = if kind == Kind::Swiglu { 2 } else { 1 };
        let mut w = Vec::with_capacity(matrices);
        for _ in 0..matrices {
            let codes = upload(ctx, &stream.bytes(n * k / 2))?;
            let scales = upload(
                ctx,
                &swizzle_weight_scales(n, k, &stream.scales(n * k / 16))?,
            )?;
            w.push((codes, scales));
        }
        let mut maps = vec![
            encode(
                ctx,
                code_map(a.pointer(), PLAN_ROWS, k, 256, Promotion::None),
            )?,
            encode(ctx, scale_map(sa.pointer(), PLAN_ROWS, k))?,
        ];
        let (box_rows, promotion) = match kind {
            Kind::Swiglu => (64, Promotion::Bytes128),
            Kind::Down => (128, Promotion::None),
        };
        for (codes, scales) in &w {
            maps.push(encode(
                ctx,
                code_map(codes.pointer(), n, k, box_rows, promotion),
            )?);
            maps.push(encode(ctx, swizzled_map(scales.pointer(), n, k))?);
        }
        Ok(Self {
            a,
            sa,
            w,
            residual: stream.residual(PLAN_ROWS * HIDDEN),
            maps,
        })
    }

    /// The entry ABI as 64-bit slots (u32/f32 in the low bytes).
    fn slots(&self, kind: Kind, m: usize, [residual, out]: [u64; 2]) -> Result<Vec<u64>> {
        let [n, k] = kind.shape();
        let mut slots = vec![self.a.pointer()];
        match kind {
            Kind::Swiglu => slots.extend([
                self.sa.pointer(),
                self.w[0].0.pointer(),
                self.w[0].1.pointer(),
                self.w[1].0.pointer(),
                self.w[1].1.pointer(),
                out,
            ]),
            Kind::Down => slots.extend([
                self.w[0].0.pointer(),
                self.sa.pointer(),
                self.w[0].1.pointer(),
                residual,
                out,
            ]),
        }
        slots.extend([
            u64::try_from(m)?,
            u64::try_from(n)?,
            u64::try_from(k)?,
            u64::from(FACTOR.to_bits()),
        ]);
        slots.extend(self.maps.iter().map(Buffer::pointer));
        Ok(slots)
    }
}

fn launch(
    function: &Function<'_, '_>,
    kind: Kind,
    m: usize,
    threads: u32,
    slots: &mut [u64],
) -> Result<()> {
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let [x, y] = kind.grid(m);
    // SAFETY: `slots` packs the entry ABI; the activation buffers and maps cover the 2,048-row
    // plan, weights cover N x K, outputs cover m x N; all outlive the caller's synchronize.
    unsafe {
        function.launch(
            [u32::try_from(x)?, u32::try_from(y)?, 1],
            [threads, 1, 1],
            SHARED,
            &mut args,
        )
    }
}

struct Run {
    out: Vec<u8>,
    guards: bool,
    residual_intact: bool,
}

/// `(kind, m, in_place)` of one case.
#[derive(Clone, Copy)]
struct Shape {
    kind: Kind,
    m: usize,
    in_place: bool,
}

fn run_arm(
    ctx: &Context,
    (function, threads): (&Function<'_, '_>, u32),
    Shape { kind, m, in_place }: Shape,
    poison: u8,
    operands: &Operands<'_>,
) -> Result<Run> {
    let bytes = m * kind.shape()[0] * 2;
    let source = (kind == Kind::Down).then(|| &operands.residual[..bytes]);
    let residual = Guarded::new(ctx, source, bytes, poison)?;
    let distinct = Guarded::new(ctx, None, bytes, poison)?;
    let out = if in_place { &residual } else { &distinct };
    let mut slots = operands.slots(kind, m, [residual.pointer(), out.pointer()])?;
    launch(function, kind, m, threads, &mut slots)?;
    ctx.synchronize()?;
    let (words, out_guards) = out.read()?;
    let (after, residual_guards) = residual.read()?;
    let residual_intact = in_place || source.is_none_or(|s| after == s);
    Ok(Run {
        out: words,
        guards: out_guards && residual_guards,
        residual_intact,
    })
}

fn case(
    ctx: &Context,
    functions: &[Function<'_, '_>],
    kind: Kind,
    m: usize,
    in_place: bool,
    operands: &Operands<'_>,
) -> Result<Value> {
    let shape = Shape { kind, m, in_place };
    let mut runs = Vec::with_capacity(ARMS.len());
    for (function, (_, threads)) in functions.iter().zip(ARMS) {
        runs.push(run_arm(ctx, (function, threads), shape, POISON, operands)?);
    }
    let reference = &runs[0].out;
    // The reference again over the alternate poison: unwritten only if poison in both runs.
    let again = run_arm(ctx, (&functions[0], ARMS[0].1), shape, POISON_ALT, operands)?;
    let unwritten = unwritten_in_both(reference, &again.out);
    let rerun_mismatches = reference
        .as_chunks::<2>()
        .0
        .iter()
        .zip(again.out.as_chunks::<2>().0)
        .filter(|(a, b)| a != b && (**a, **b) != ([POISON; 2], [POISON_ALT; 2]))
        .count();
    let finite = reference
        .as_chunks::<2>()
        .0
        .iter()
        .all(|w| u16::from_le_bytes(*w) & 0x7f80 != 0x7f80);
    let arms: Vec<_> = runs
        .iter()
        .zip(ARMS)
        .map(|(run, (suffix, _))| {
            let mismatches = run
                .out
                .as_chunks::<2>()
                .0
                .iter()
                .zip(reference.as_chunks::<2>().0)
                .filter(|(a, b)| a != b)
                .count();
            json!({"entry":format!("{}{suffix}", kind.prefix()),"bit_mismatch_count":mismatches,
            "guards":run.guards,"residual_intact":run.residual_intact,
            "passed":mismatches == 0 && run.guards && run.residual_intact})
        })
        .collect();
    let passed = unwritten == 0
        && rerun_mismatches == 0
        && again.guards
        && finite
        && arms.iter().all(|a| a["passed"] == true);
    Ok(
        json!({"rows":m,"in_place":in_place,"grid":kind.grid(m),"compared_words":reference.len()/2,
        "reference_unwritten_words":unwritten,"reference_rerun_mismatches":rerun_mismatches,
        "poison_bytes":[POISON, POISON_ALT],"finite":finite,"arms":arms,"all_passed":passed}),
    )
}

/// Words holding `POISON` in `first` and `POISON_ALT` in `second` (the same reference run
/// over two differently poisoned outputs): only these were never written.
fn unwritten_in_both(first: &[u8], second: &[u8]) -> usize {
    first
        .as_chunks::<2>()
        .0
        .iter()
        .zip(second.as_chunks::<2>().0)
        .filter(|(a, b)| **a == [POISON; 2] && **b == [POISON_ALT; 2])
        .count()
}

fn resolve<'m, 'ctx>(module: &'m Module<'ctx>, kind: Kind) -> Result<Vec<Function<'m, 'ctx>>> {
    ARMS.iter()
        .map(|(suffix, _)| {
            let function = module.function(&format!("{}{suffix}", kind.prefix()))?;
            function.set_max_dynamic_shared(SHARED)?;
            Ok(function)
        })
        .collect()
}

/// Resource report; `_ws` arms must fit 168 registers, zero local bytes and 384 threads.
fn resources(functions: &[Function<'_, '_>], kind: Kind) -> Result<(Vec<Value>, bool)> {
    let mut fit = true;
    let mut report = Vec::new();
    for (function, (suffix, threads)) in functions.iter().zip(ARMS) {
        let r = function.resources()?;
        let ok = u32::try_from(r.max_threads_per_block).is_ok_and(|t| t >= threads)
            && (threads != WS_THREADS
                || (r.local_bytes == 0
                    && u32::try_from(r.registers).is_ok_and(|g| g <= MAX_REGISTERS)));
        fit &= ok;
        report.push(json!({"entry":format!("{}{suffix}", kind.prefix()),"resources":r,"fits":ok}));
    }
    Ok((report, fit))
}

fn context(device: i32) -> Result<Context> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120a"
    );
    Ok(ctx)
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = context(device)?;
    let module = Module::load(&ctx, ptx)?;
    let mut shapes = Vec::new();
    let mut passed = true;
    for kind in [Kind::Swiglu, Kind::Down] {
        let functions = resolve(&module, kind)?;
        let (report, fit) = resources(&functions, kind)?;
        let operands = Operands::new(&ctx, kind)?;
        let rows: Vec<(usize, bool)> = match kind {
            Kind::Swiglu => SWIGLU_ROWS.iter().map(|&m| (m, false)).collect(),
            Kind::Down => DOWN_ROWS
                .iter()
                .map(|&m| (m, false))
                .chain(IN_PLACE_ROWS.iter().map(|&m| (m, true)))
                .collect(),
        };
        let mut cases = Vec::with_capacity(rows.len());
        for (m, in_place) in rows {
            cases.push(case(&ctx, &functions, kind, m, in_place, &operands)?);
        }
        let ok = fit && cases.iter().all(|c| c["all_passed"] == true);
        passed &= ok;
        shapes.push(
            json!({"kernel":kind.prefix(),"n_k":kind.shape(),"resources":report,
            "resources_fit":fit,"cases":cases,"all_passed":ok}),
        );
    }
    Ok(
        json!({"kind":"nvfp4-tma-ws-exact-check","arithmetic_class":"EXACT","all_passed":passed,
        "tolerance":"zero: every BF16 word equal to the _ldm default","shapes":shapes,
        "gpu":ctx.info(),"plan_rows":PLAN_ROWS,
        "scope":"synthetic operands at model shapes; sanitizers are separate runs"}),
    )
}

fn median_us(
    ctx: &Context,
    function: &Function<'_, '_>,
    kind: Kind,
    m: usize,
    threads: u32,
    slots: &mut [u64],
) -> Result<Value> {
    for _ in 0..WARMUPS {
        launch(function, kind, m, threads, slots)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = Vec::with_capacity(TIMED);
    for _ in 0..TIMED {
        start.record()?;
        launch(function, kind, m, threads, slots)?;
        end.record()?;
        end.synchronize()?;
        samples.push(f64::from(end.elapsed_since(&start)?) * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    Ok(
        json!({"median_us":(samples[TIMED / 2 - 1] + samples[TIMED / 2]) * 0.5,
        "p10_us":samples[TIMED / 10],"p90_us":samples[TIMED * 9 / 10],"samples":TIMED}),
    )
}

/// Kernel-only timing of every arm at 1,024 and 2,048 rows (the 32K chunk launch).
pub(crate) fn timing(ptx: &str, device: i32) -> Result<Value> {
    let ctx = context(device)?;
    let module = Module::load(&ctx, ptx)?;
    let mut rows_out = Vec::new();
    for kind in [Kind::Swiglu, Kind::Down] {
        let functions = resolve(&module, kind)?;
        let operands = Operands::new(&ctx, kind)?;
        for m in [1024, 2048] {
            let bytes = m * kind.shape()[0] * 2;
            // Only the down projection reads a residual (m x 5,120); SwiGLU's output is
            // m x 17,408 and its ABI has no residual slot.
            let residual = (kind == Kind::Down)
                .then(|| upload(&ctx, &operands.residual[..bytes]))
                .transpose()?;
            let residual = residual.as_ref().map_or(0, Buffer::pointer);
            let out = Buffer::new(&ctx, bytes)?;
            let mut arms = Vec::new();
            for (function, (suffix, threads)) in functions.iter().zip(ARMS) {
                let mut slots = operands.slots(kind, m, [residual, out.pointer()])?;
                arms.push(
                    json!({"entry":format!("{}{suffix}", kind.prefix()),"threads":threads,
                    "timing":median_us(&ctx, function, kind, m, threads, &mut slots)?}),
                );
            }
            rows_out.push(json!({"kernel":kind.prefix(),"rows":m,"arms":arms}));
        }
    }
    let timed = super::timing_verdict::medians_valid(rows_out.iter().flat_map(arm_timings));
    Ok(
        json!({"kind":"nvfp4-tma-ws-timing","warmups":WARMUPS,"timed":TIMED,"cases":rows_out,
        "all_passed":timed,"all_passed_scope":super::timing_verdict::SCOPE,
        "gpu":ctx.info(),"ninfer_reference_us":{"down_2048":293.0,"swiglu_2048":576.3},
        "scope":"kernel-only CUDA-event time on synthetic operands; not model prefill"}),
    )
}

fn arm_timings(case: &Value) -> impl Iterator<Item = &Value> {
    case["arms"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|arm| &arm["timing"])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_match_the_host_tma_routes() {
        assert_eq!(Kind::Swiglu.grid(2048), [272, 8]);
        assert_eq!(Kind::Down.grid(2048), [40, 8]);
        assert_eq!(Kind::Down.grid(1025), [40, 5]);
        assert!(SWIGLU_ROWS.iter().all(|&m| (256..=PLAN_ROWS).contains(&m)));
        assert!(
            DOWN_ROWS
                .iter()
                .chain(&IN_PLACE_ROWS)
                .all(|&m| (1024..=PLAN_ROWS).contains(&m))
        );
        assert_eq!(ARMS[0], ("_ldm", 256));
        assert_ne!(POISON, POISON_ALT);
        assert!(ARMS.iter().filter(|(_, t)| *t == WS_THREADS).count() == 2);
    }

    #[test]
    fn a_word_is_unwritten_only_when_poisoned_in_both_runs() {
        let first = [POISON, POISON, POISON, POISON, 1, 2];
        let second = [POISON_ALT, POISON_ALT, 7, 7, 1, 2];
        assert_eq!(unwritten_in_both(&first, &second), 1);
        // A legitimately produced 0xa5a5 word is written in both runs.
        assert_eq!(unwritten_in_both(&[POISON; 2], &[POISON; 2]), 0);
    }

    #[test]
    fn timing_operands_fit_every_timed_shape() {
        // The residual covers the down projection only; SwiGLU passes a null residual.
        for m in [1024, 2048] {
            assert!(m * Kind::Down.shape()[0] * 2 <= PLAN_ROWS * HIDDEN * 2);
            assert!(m * Kind::Swiglu.shape()[0] * 2 > PLAN_ROWS * HIDDEN * 2);
        }
    }
}
