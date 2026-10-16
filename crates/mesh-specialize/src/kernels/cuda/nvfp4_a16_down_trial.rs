//! Operator trial for `nvfp4_a16_linear_add_decode_k17408` at the real MLP down shape
//! (K = 17408, N = 5120). Random weights, scales, activations and residual are compared
//! against an independent FP64 host reference; the kernel is then timed with CUDA events
//! in AB/BA order against the current quantize + exact GEMV + residual-add sequence.
//! Kernel-only synthetic timing; never model decode throughput.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::{
    entry_reference::{bf16_to_f32, round_bf16},
    nvfp4_linear_reference::swizzle_weight_scales,
    reference::{decode_e2m1, decode_ue4m3},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const CANDIDATE: &str = "nvfp4_a16_linear_add_decode_k17408";
const QUANTIZE: &str = "nvfp4_quantize_ninfer";
const GEMV: &str = "nvfp4_decode_exact_prmt";
const ADD: &str = "residual_add_bf16";
const K: usize = 17_408;
const N: usize = 5120;
const WEIGHT_GLOBAL: f32 = 64.0;
const INPUT_GLOBAL: f32 = 64.0;
const GUARD: usize = 64;
const CANARY: u8 = 0xd3;
const POISON: u16 = 0x7fc1;
const WARMUPS: usize = 5;
const SAMPLES: usize = 50;
const ROUNDS: usize = 3;
/// (rows, in place): one CTA, a tail inside a 128-row swizzle tile, the real shape twice.
const CASES: [(usize, bool); 4] = [(16, false), (144, false), (N, false), (N, true)];
/// Relative BF16 spacing plus an FP32 accumulation allowance on the absolute product sum.
const RELATIVE_TOLERANCE: f64 = 1.0 / 256.0;
const ACCUMULATION_TOLERANCE: f64 = 2.0e-5;

struct Fixture {
    n: usize,
    input: Vec<u16>,
    residual: Vec<u16>,
    codes: Vec<u8>,
    scales: Vec<u8>,
}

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
}

fn fixture(n: usize, seed: u64) -> Fixture {
    let mut stream = Stream(seed.wrapping_mul(0xd1b5_4a32_d192_ed03));
    let input = (0..K)
        .map(|_| round_bf16((stream.next() % 2049) as f32 / 512.0 - 2.0))
        .collect();
    let residual = (0..n)
        .map(|_| round_bf16((stream.next() % 2049) as f32 / 128.0 - 8.0))
        .collect();
    let codes = (0..n * K / 2).map(|_| stream.next() as u8).collect();
    // Positive finite E4M3 group scales in [0.5, 1.875].
    let scales = (0..n * K / 16)
        .map(|_| 0x30 + (stream.next() % 0x10) as u8)
        .collect();
    Fixture {
        n,
        input,
        residual,
        codes,
        scales,
    }
}

struct Reference {
    /// `residual + projection` in FP64, unrounded.
    value: Vec<f64>,
    /// Sum of absolute terms including the residual.
    absolute: Vec<f64>,
}

/// Independent FP64 logical reference: decoded E2M1 x decoded E4M3 group scale x BF16
/// activation, times the reciprocal weight global scale, plus the BF16 residual.
fn reference(f: &Fixture, inverse_divisor: f32) -> Result<Reference> {
    let mut levels = [0.0_f64; 16];
    for (code, level) in levels.iter_mut().enumerate() {
        *level = f64::from(decode_e2m1(code as u8).map_err(anyhow::Error::msg)?);
    }
    let mut group_scales = [0.0_f64; 127];
    for (code, scale) in group_scales.iter_mut().enumerate() {
        *scale = f64::from(decode_ue4m3(code as u8).map_err(anyhow::Error::msg)?);
    }
    let activations: Vec<f64> = f.input.iter().map(|&b| f64::from(bf16_to_f32(b))).collect();
    let inverse = f64::from(inverse_divisor);
    let mut out = Reference {
        value: Vec::with_capacity(f.n),
        absolute: Vec::with_capacity(f.n),
    };
    for row in 0..f.n {
        let (mut sum, mut absolute) = (0.0_f64, 0.0_f64);
        for group in 0..K / 16 {
            let scale = group_scales[usize::from(f.scales[row * (K / 16) + group])];
            let (mut dot, mut magnitude) = (0.0_f64, 0.0_f64);
            for (offset, activation) in activations[group * 16..group * 16 + 16].iter().enumerate()
            {
                let index = group * 16 + offset;
                let byte = f.codes[row * (K / 2) + index / 2];
                let code = if index % 2 == 0 { byte & 15 } else { byte >> 4 };
                let term = activation * levels[usize::from(code)];
                dot += term;
                magnitude += term.abs();
            }
            sum += dot * scale;
            absolute += magnitude * scale;
        }
        let residual = f64::from(bf16_to_f32(f.residual[row]));
        out.value.push(sum * inverse + residual);
        out.absolute.push(absolute * inverse + residual.abs());
    }
    Ok(out)
}

fn guarded<'ctx>(ctx: &'ctx Context, payload: &[u8]) -> Result<Buffer<'ctx>> {
    let buffer = Buffer::new(ctx, payload.len() + 2 * GUARD)?;
    buffer.upload(&vec![CANARY; buffer.len()])?;
    buffer.upload_at(GUARD, payload)?;
    Ok(buffer)
}

fn plain<'ctx>(ctx: &'ctx Context, payload: &[u8]) -> Result<Buffer<'ctx>> {
    let buffer = Buffer::new(ctx, payload.len())?;
    buffer.upload(payload)?;
    Ok(buffer)
}

fn download(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.download(&mut bytes)?;
    Ok(bytes)
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect()
}

struct Device<'ctx> {
    input: Buffer<'ctx>,
    codes: Buffer<'ctx>,
    scales: Buffer<'ctx>,
    residual: Buffer<'ctx>,
    n: usize,
    inverse_divisor: f32,
}

impl<'ctx> Device<'ctx> {
    fn new(ctx: &'ctx Context, f: &Fixture) -> Result<Self> {
        let swizzled = swizzle_weight_scales(f.n, K, &f.scales)?;
        Ok(Self {
            input: plain(ctx, &bytes(&f.input))?,
            codes: plain(ctx, &f.codes)?,
            scales: plain(ctx, &swizzled)?,
            residual: plain(ctx, &bytes(&f.residual))?,
            n: f.n,
            inverse_divisor: 1.0 / WEIGHT_GLOBAL,
        })
    }

    fn launch_candidate(&self, function: &Function<'_, '_>, out: u64) -> Result<()> {
        let mut pointers = [
            self.input.pointer(),
            self.codes.pointer(),
            self.scales.pointer(),
            self.residual.pointer(),
            out,
        ];
        let mut n = self.n as u32;
        let mut inverse = self.inverse_divisor;
        let mut args: Vec<*mut c_void> = pointers
            .iter_mut()
            .map(|pointer| (pointer as *mut u64).cast())
            .collect();
        args.push((&mut n as *mut u32).cast());
        args.push((&mut inverse as *mut f32).cast());
        // SAFETY: Distinct live allocations sized for n x K, 16-aligned activation, the
        // swizzled scale plane padded to 128 rows, n % 16 == 0, and the seven-argument ABI.
        unsafe { function.launch([(self.n / 16) as u32, 1, 1], [256, 1, 1], 0, &mut args) }
    }

    fn execute(&self, ctx: &Context, function: &Function<'_, '_>, out: u64) -> Result<()> {
        let launched = self.launch_candidate(function, out);
        let synced = ctx.synchronize();
        launched?;
        synced
    }

    fn inputs_intact(&self, f: &Fixture, swizzled: &[u8]) -> Result<bool> {
        Ok(download(&self.input)? == bytes(&f.input)
            && download(&self.codes)? == f.codes
            && download(&self.scales)? == swizzled)
    }
}

fn case(ctx: &Context, module: &Module<'_>, n: usize, in_place: bool) -> Result<Value> {
    let f = fixture(n, n as u64 + u64::from(in_place));
    let device = Device::new(ctx, &f)?;
    let expected = reference(&f, device.inverse_divisor)?;
    let swizzled = swizzle_weight_scales(n, K, &f.scales)?;
    let candidate = module.function(CANDIDATE)?;
    let output = guarded(ctx, &bytes(&vec![POISON; n]))?;
    let out = if in_place {
        device.residual.pointer()
    } else {
        output.pointer() + GUARD as u64
    };
    device.execute(ctx, &candidate, out)?;
    let raw = if in_place {
        download(&device.residual)?
    } else {
        let all = download(&output)?;
        ensure!(
            all[..GUARD]
                .iter()
                .chain(&all[all.len() - GUARD..])
                .all(|&b| b == CANARY),
            "output guard bytes were overwritten"
        );
        all[GUARD..all.len() - GUARD].to_vec()
    };
    let actual = words(&raw);
    let (mut max_abs, mut max_rel, mut max_scaled) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut rounding_flips, mut over_tolerance) = (0_usize, 0_usize);
    let mut finite = true;
    for (row, &bits) in actual.iter().enumerate() {
        let value = f64::from(bf16_to_f32(bits));
        finite &= value.is_finite();
        let want = expected.value[row];
        let error = (value - want).abs();
        max_abs = max_abs.max(error);
        if want.abs() >= 1.0 {
            max_rel = max_rel.max(error / want.abs());
        }
        max_scaled = max_scaled.max(error / expected.absolute[row].max(1.0));
        if error > want.abs() * RELATIVE_TOLERANCE + ACCUMULATION_TOLERANCE * expected.absolute[row]
        {
            over_tolerance += 1;
        }
        rounding_flips += usize::from(bits != round_bf16(want as f32));
    }
    let intact = device.inputs_intact(&f, &swizzled)? || in_place;
    let residual_intact = in_place || download(&device.residual)? == bytes(&f.residual);
    let passed = finite && over_tolerance == 0 && actual.len() == n && intact && residual_intact;
    Ok(json!({
        "n": n, "k": K, "in_place": in_place, "all_passed": passed,
        "max_abs_error": max_abs, "max_rel_error_where_abs_ref_ge_1": max_rel,
        "max_error_over_absolute_sum": max_scaled,
        "rows_over_tolerance": over_tolerance, "rows_not_equal_to_rounded_fp64": rounding_flips,
        "all_outputs_finite": finite, "inputs_and_residual_unchanged": intact && residual_intact,
        "tolerance": "|err| <= |ref| * 2^-8 + 2e-5 * absolute_sum (BF16 spacing + FP32 accumulation)",
    }))
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) * 0.5
    } else {
        sorted[mid]
    }
}

fn event_samples(ctx: &Context, run: &dyn Fn() -> Result<()>) -> Result<Vec<f64>> {
    for _ in 0..WARMUPS {
        run()?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        start.record()?;
        if let Err(error) = run() {
            let _ = ctx.synchronize();
            return Err(error);
        }
        end.record()?;
        end.synchronize()?;
        samples.push(f64::from(end.elapsed_since(&start)?) * 1000.0);
    }
    Ok(samples)
}

/// Quantize + exact GEMV + residual add, the sequence the candidate replaces.
struct Control<'m, 'ctx> {
    quantize: Function<'m, 'ctx>,
    gemv: Function<'m, 'ctx>,
    add: Function<'m, 'ctx>,
    quantized: [Buffer<'ctx>; 3],
    projection: [Buffer<'ctx>; 2],
    sum: Buffer<'ctx>,
}

impl<'m, 'ctx> Control<'m, 'ctx> {
    fn new(ctx: &'ctx Context, module: &'m Module<'ctx>) -> Result<Self> {
        Ok(Self {
            quantize: module.function(QUANTIZE)?,
            gemv: module.function(GEMV)?,
            add: module.function(ADD)?,
            quantized: [
                Buffer::new(ctx, K / 2)?,
                Buffer::new(ctx, K / 16)?,
                Buffer::new(ctx, K / 16 * 4)?,
            ],
            projection: [Buffer::new(ctx, N * 2)?, Buffer::new(ctx, N * 4)?],
            sum: Buffer::new(ctx, N * 2)?,
        })
    }

    fn launch(&self, d: &Device<'_>) -> Result<()> {
        let mut quantize: Vec<u64> = vec![
            d.input.pointer(),
            self.quantized[0].pointer(),
            self.quantized[1].pointer(),
            self.quantized[2].pointer(),
        ];
        let (mut rows, mut width, mut input_global) = (1_u32, K as u32, INPUT_GLOBAL);
        let mut args: Vec<*mut c_void> = quantize
            .iter_mut()
            .map(|p| (p as *mut u64).cast())
            .collect();
        args.push((&mut rows as *mut u32).cast());
        args.push((&mut width as *mut u32).cast());
        args.push((&mut input_global as *mut f32).cast());
        // SAFETY: Quantizer ABI `(input, packed, scales, effective, rows, width, global)`;
        // 16-aligned input, 8-aligned codes, K % 16 == 0, 1088 groups over five 256-thread CTAs.
        unsafe {
            self.quantize.launch(
                [(K / 16).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut args,
            )?
        };
        let mut gemv: Vec<u64> = vec![
            self.quantized[0].pointer(),
            d.codes.pointer(),
            self.quantized[1].pointer(),
            d.scales.pointer(),
            self.projection[0].pointer(),
            self.projection[1].pointer(),
        ];
        let (mut m, mut n, mut k) = (1_u32, N as u32, K as u32);
        let mut factor = 1.0 / (INPUT_GLOBAL * WEIGHT_GLOBAL);
        let mut args: Vec<*mut c_void> = gemv.iter_mut().map(|p| (p as *mut u64).cast()).collect();
        for dimension in [&mut m, &mut n, &mut k] {
            args.push((dimension as *mut u32).cast());
        }
        args.push((&mut factor as *mut f32).cast());
        // SAFETY: Exact-decode ABI and extents as in the stream path, m = 1.
        unsafe {
            self.gemv
                .launch([(N / 4) as u32, 1, 1], [128, 1, 1], 0, &mut args)?
        };
        let mut add: Vec<u64> = vec![
            d.residual.pointer(),
            self.projection[0].pointer(),
            self.sum.pointer(),
        ];
        let mut count = N as u32;
        let mut args: Vec<*mut c_void> = add.iter_mut().map(|p| (p as *mut u64).cast()).collect();
        args.push((&mut count as *mut u32).cast());
        // SAFETY: Residual-add ABI `(residual, branch, output, count)`, disjoint BF16 spans.
        unsafe {
            self.add
                .launch([(N as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, &mut args)
        }
    }
}

fn timing(ctx: &Context, module: &Module<'_>) -> Result<Value> {
    let f = fixture(N, 99);
    let d = Device::new(ctx, &f)?;
    let candidate = module.function(CANDIDATE)?;
    let control = Control::new(ctx, module)?;
    let out = Buffer::new(ctx, N * 2)?;
    let run_control = || -> Result<()> { control.launch(&d) };
    let run_candidate = || -> Result<()> { d.launch_candidate(&candidate, out.pointer()) };
    // Output sanity: the control and candidate agree to BF16 spacing on this fixture.
    run_control()?;
    run_candidate()?;
    ctx.synchronize()?;
    let (control_out, candidate_out) = (words(&download(&control.sum)?), words(&download(&out)?));
    let expected = reference(&f, d.inverse_divisor)?;
    let error = |bits: &[u16]| {
        bits.iter()
            .zip(&expected.value)
            .map(|(&b, &want)| (f64::from(bf16_to_f32(b)) - want).abs())
            .fold(0.0_f64, f64::max)
    };
    let differing = control_out
        .iter()
        .zip(&candidate_out)
        .filter(|(a, b)| a != b)
        .count();
    let (mut control_ab, mut candidate_ab) = (Vec::new(), Vec::new());
    let (mut candidate_ba, mut control_ba) = (Vec::new(), Vec::new());
    for _ in 0..ROUNDS {
        control_ab.extend(event_samples(ctx, &run_control)?);
        candidate_ab.extend(event_samples(ctx, &run_candidate)?);
        candidate_ba.extend(event_samples(ctx, &run_candidate)?);
        control_ba.extend(event_samples(ctx, &run_control)?);
    }
    let pooled = |a: &[f64], b: &[f64]| median(&[a, b].concat());
    let (control_us, candidate_us) = (
        pooled(&control_ab, &control_ba),
        pooled(&candidate_ab, &candidate_ba),
    );
    Ok(json!({
        "warmups": WARMUPS, "samples_per_block": SAMPLES, "rounds": ROUNDS,
        "order": "per round: control, candidate, candidate, control",
        "control_launches": 3, "candidate_launches": 1,
        "control_median_us": control_us, "candidate_median_us": candidate_us,
        "control_ab_median_us": median(&control_ab), "control_ba_median_us": median(&control_ba),
        "candidate_ab_median_us": median(&candidate_ab), "candidate_ba_median_us": median(&candidate_ba),
        "candidate_over_control": candidate_us / control_us,
        "saved_us_per_call": control_us - candidate_us,
        "control_max_abs_error_vs_fp64": error(&control_out),
        "candidate_max_abs_error_vs_fp64": error(&candidate_out),
        "bf16_outputs_differing_control_vs_candidate": differing,
        "scope": "single-call CUDA-event time on synthetic data, no CPU launch gaps; not model decode",
    }))
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    ensure!(
        ptx.contains(".target sm_120a"),
        "NVFP4 A16 down linear-add requires SM120a PTX"
    );
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "NVFP4 A16 down linear-add requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let resources = json!({
        CANDIDATE: module.function(CANDIDATE)?.resources()?,
        QUANTIZE: module.function(QUANTIZE)?.resources()?,
        GEMV: module.function(GEMV)?.resources()?,
        ADD: module.function(ADD)?.resources()?,
    });
    let cases = CASES
        .iter()
        .map(|&(n, in_place)| case(&ctx, &module, n, in_place))
        .collect::<Result<Vec<_>>>()?;
    let correct = cases.iter().all(|c| c["all_passed"] == true);
    let timing = if correct {
        timing(&ctx, &module)?
    } else {
        Value::Null
    };
    Ok(json!({
        "kind": "nvfp4-a16-down-linear-add-operator-check-v1", "device": info,
        "candidate": CANDIDATE, "all_passed": correct, "cases": cases, "timing": timing,
        "resources": resources, "weight_global": WEIGHT_GLOBAL,
        "scope": "synthetic random operator correctness and kernel-only timing; no model quality or decode throughput claim",
    }))
}
