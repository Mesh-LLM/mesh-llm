//! Bounded synthetic qualification of `attention_prompt_bf16` against the
//! independent FP64 oracle, and of `attention_prompt_bf16_tiled` against both the
//! oracle and `attention_prompt_bf16_pipelined`; CUDA-event timing is kernel-only,
//! never model throughput.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::{
    attention_prompt_reference as oracle, entry_reference::round_bf16,
    kernels::candidate_checks::PromptVShape,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const KERNEL: &str = "attention_prompt_bf16";
const SHARED_BYTES: u32 = 3 * 64 * 256 * 2;
const GUARD: usize = 64;
const WARMUP: usize = 3;
const REPETITIONS: usize = 5;

struct Fixture {
    rows: usize,
    past: usize,
    capacity: usize,
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
}

fn value(index: usize, seed: u32, magnitude: f32) -> u16 {
    let mut x = (index as u32).wrapping_add(seed);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    round_bf16(((x % 1025) as f32 - 512.0) * magnitude / 512.0)
}

/// Cache tail past the initialized prefix is NaN poison and must never be read.
fn fixture(rows: usize, past: usize, magnitude: f32) -> Fixture {
    let capacity = past + rows + 67;
    let q = (0..rows * 24 * 256)
        .map(|i| value(i, 17, magnitude))
        .collect();
    let mut k = vec![0x7fc0; capacity * 4 * 256];
    let mut v = k.clone();
    for i in 0..(past + rows) * 4 * 256 {
        k[i] = value(i, 311, magnitude);
        v[i] = value(i, 971, 1.0);
    }
    Fixture {
        rows,
        past,
        capacity,
        q,
        k,
        v,
    }
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn upload<'a>(ctx: &'a Context, words: &[u16]) -> Result<Buffer<'a>> {
    let data = bytes(words);
    let buffer = Buffer::new(ctx, data.len())?;
    buffer.upload(&data)?;
    Ok(buffer)
}
fn scratch(ctx: &Context, size: usize) -> Result<Buffer<'_>> {
    let buffer = Buffer::new(ctx, size + GUARD)?;
    buffer.upload(&vec![0xa5; size + GUARD])?;
    Ok(buffer)
}
fn guarded(buffer: &Buffer<'_>) -> Result<(Vec<u8>, bool)> {
    let mut data = vec![0; buffer.len()];
    buffer.download(&mut data)?;
    let guard = data.split_off(data.len() - GUARD);
    Ok((data, guard.iter().all(|&x| x == 0xa5)))
}

struct Buffers<'a, 'ctx> {
    q: &'a Buffer<'ctx>,
    k: &'a Buffer<'ctx>,
    v: &'a Buffer<'ctx>,
    output: &'a Buffer<'ctx>,
    raw: &'a Buffer<'ctx>,
    /// `false` passes a null raw plane, as the production default does.
    raw_on: bool,
}

fn launch(function: &Function<'_, '_>, b: &Buffers<'_, '_>, f: &Fixture) -> Result<()> {
    let mut pointers = [
        b.q.pointer(),
        b.k.pointer(),
        b.v.pointer(),
        b.output.pointer(),
        if b.raw_on { b.raw.pointer() } else { 0 },
    ];
    let mut dims = [f.rows as u32, f.past as u32, f.capacity as u32];
    let mut scale = oracle::SCALE;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| (p as *mut u64).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| (d as *mut u32).cast::<c_void>()));
    args.push((&mut scale as *mut f32).cast());
    let grid = [f.rows.div_ceil(64) as u32, 24, 1];
    // SAFETY: Exact admitted extents in same-context allocations, kept live through
    // the caller's synchronization; the dynamic shared limit was raised beforehand.
    unsafe { function.launch(grid, [128, 1, 1], SHARED_BYTES, &mut args) }
}

fn check(
    b: &Buffers<'_, '_>,
    expected: &crate::attention_online_reference::Attention,
) -> Result<Value> {
    let (raw, raw_guard) = guarded(b.raw)?;
    let (bits, out_guard) = guarded(b.output)?;
    let raw: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect();
    let bits: Vec<u16> = bits
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| u16::from_le_bytes(*x))
        .collect();
    let mut result = oracle::compare(&raw, &bits, expected)?;
    let guards = raw_guard && out_guard;
    result["guards_intact"] = json!(guards);
    result["all_passed"] = json!(guards && result["all_passed"] == true);
    Ok(result)
}

fn timing(
    ctx: &Context,
    function: &Function<'_, '_>,
    b: &Buffers<'_, '_>,
    f: &Fixture,
) -> Result<Value> {
    for _ in 0..WARMUP {
        launch(function, b, f)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = Vec::with_capacity(REPETITIONS);
    for _ in 0..REPETITIONS {
        start.record()?;
        if let Err(error) = launch(function, b, f) {
            let _ = ctx.synchronize();
            return Err(error);
        }
        end.record()?;
        end.synchronize()?;
        samples.push(end.elapsed_since(&start)?);
    }
    let mut sorted = samples.clone();
    sorted.sort_by(f32::total_cmp);
    Ok(
        json!({"event_ms": samples, "median_event_ms": sorted[sorted.len() / 2],
        "scope": "single kernel event time on synthetic inputs; not model prefill"}),
    )
}

fn case(ctx: &Context, function: &Function<'_, '_>, f: Fixture) -> Result<Value> {
    let expected = oracle::run(&f.q, &f.k, &f.v, f.rows, f.past, f.capacity)?;
    let (q, k, v) = (upload(ctx, &f.q)?, upload(ctx, &f.k)?, upload(ctx, &f.v)?);
    let output = scratch(ctx, f.q.len() * 2)?;
    let raw = scratch(ctx, f.q.len() * 4)?;
    let b = Buffers {
        q: &q,
        k: &k,
        v: &v,
        output: &output,
        raw: &raw,
        raw_on: true,
    };
    let launched = launch(function, &b, &f);
    let sync = ctx.synchronize();
    launched?;
    sync?;
    let fixed = check(&b, &expected)?;
    let times = timing(ctx, function, &b, &f)?;
    let mut unchanged = vec![0; q.len()];
    q.download(&mut unchanged)?;
    let mut inputs_unchanged = unchanged == bytes(&f.q);
    for (buffer, words) in [(&k, &f.k), (&v, &f.v)] {
        let mut data = vec![0; buffer.len()];
        buffer.download(&mut data)?;
        inputs_unchanged &= data == bytes(words);
    }
    Ok(
        json!({"rows": f.rows, "past": f.past, "capacity": f.capacity, "fixed": fixed,
        "inputs_unchanged": inputs_unchanged, "timing": times,
        "all_passed": fixed["all_passed"] == true && inputs_unchanged}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "prompt attention trial requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let function = module.function(KERNEL)?;
    function.set_max_dynamic_shared(SHARED_BYTES)?;
    let mut cases = Vec::new();
    // Partial tiles, exact tile multiples, past>0 chunked prefill with unaligned
    // key-tile boundaries, the 512-row maximum, and a wider-magnitude case.
    for (rows, past, magnitude) in [
        (9, 0, 1.0),
        (17, 5, 1.0),
        (64, 0, 1.0),
        (65, 63, 1.0),
        (106, 0, 1.0),
        (128, 512, 1.0),
        (200, 1001, 1.0),
        (512, 0, 1.0),
        (512, 512, 1.0),
        (77, 31, 8.0),
    ] {
        cases.push(case(&ctx, &function, fixture(rows, past, magnitude))?);
    }
    Ok(
        json!({"kind": "experimental-ninfer-bf16-prompt-attention", "device": info,
        "all_passed": cases.iter().all(|c| c["all_passed"] == true), "cases": cases,
        "resources": function.resources()?, "dynamic_shared_bytes": SHARED_BYTES,
        "scope": "synthetic operator correctness only; stream wiring, model quality and graph unqualified"}),
    )
}

const CONTROL: &str = "attention_prompt_bf16_pipelined";
const CANDIDATE: &str = "attention_prompt_bf16_tiled";
const AB_WARMUPS: usize = 5;
const AB_SAMPLES: usize = 50;
const AB_ROUNDS: usize = 3;
const TIMING_KEYS: [usize; 2] = [8192, 32767];
/// (rows, past, magnitude): partial Q tiles (9, 17, 65, 106, 77, 200), partial K tiles
/// (past + rows not a multiple of 64), unaligned and aligned nonzero past, wide magnitude,
/// and a 2048-row chunk over an unaligned 1000-key prefix. Cache tails are NaN poison.
const TILED_CASES: [(usize, usize, f32); 11] = [
    (9, 0, 1.0),
    (17, 5, 1.0),
    (64, 0, 1.0),
    (64, 1, 1.0),
    (65, 63, 1.0),
    (106, 0, 1.0),
    (128, 512, 1.0),
    (200, 1001, 1.0),
    (512, 512, 1.0),
    (77, 31, 8.0),
    (2048, 1000, 1.0),
];

struct Pair<'m, 'ctx> {
    control: Function<'m, 'ctx>,
    candidate: Function<'m, 'ctx>,
}

struct Pass {
    bits: Vec<u8>,
    raw: Vec<u8>,
    report: Value,
}

/// One launch into fresh guarded outputs. `raw_on = false` passes a null raw plane.
fn pass(
    ctx: &Context,
    function: &Function<'_, '_>,
    inputs: [&Buffer<'_>; 3],
    (f, expected): (&Fixture, &crate::attention_online_reference::Attention),
    raw_on: bool,
) -> Result<Pass> {
    let output = scratch(ctx, f.q.len() * 2)?;
    let raw = scratch(ctx, f.q.len() * 4)?;
    let [q, k, v] = inputs;
    let b = Buffers {
        q,
        k,
        v,
        output: &output,
        raw: &raw,
        raw_on,
    };
    let launched = launch(function, &b, f);
    let sync = ctx.synchronize();
    launched?;
    sync?;
    let report = if raw_on {
        check(&b, expected)?
    } else {
        let (raw_data, raw_guard) = guarded(&raw)?;
        let (_, out_guard) = guarded(&output)?;
        let untouched = raw_data.iter().all(|&x| x == 0xa5);
        let guards = raw_guard && out_guard;
        json!({"raw_untouched": untouched, "guards_intact": guards,
            "all_passed": untouched && guards})
    };
    let (bits, _) = guarded(&output)?;
    let (raw, _) = guarded(&raw)?;
    Ok(Pass { bits, raw, report })
}

fn inputs_unchanged(inputs: [(&Buffer<'_>, &[u16]); 3]) -> Result<bool> {
    let mut same = true;
    for (buffer, words) in inputs {
        let mut data = vec![0; buffer.len()];
        buffer.download(&mut data)?;
        same &= data == bytes(words);
    }
    Ok(same)
}

/// Candidate against the oracle and bitwise against the pipelined control, raw plane on and off.
fn tiled_case(ctx: &Context, pair: &Pair<'_, '_>, f: Fixture) -> Result<Value> {
    let expected = oracle::run(&f.q, &f.k, &f.v, f.rows, f.past, f.capacity)?;
    let (q, k, v) = (upload(ctx, &f.q)?, upload(ctx, &f.k)?, upload(ctx, &f.v)?);
    let (inputs, reference) = ([&q, &k, &v], (&f, &expected));
    let control_on = pass(ctx, &pair.control, inputs, reference, true)?;
    let candidate_on = pass(ctx, &pair.candidate, inputs, reference, true)?;
    let control_off = pass(ctx, &pair.control, inputs, reference, false)?;
    let candidate_off = pass(ctx, &pair.candidate, inputs, reference, false)?;
    let identical_raw_on =
        candidate_on.bits == control_on.bits && candidate_on.raw == control_on.raw;
    let identical_raw_off = candidate_off.bits == control_off.bits;
    let raw_off_matches_on =
        candidate_off.bits == candidate_on.bits && control_off.bits == control_on.bits;
    let unchanged = inputs_unchanged([(&q, &f.q), (&k, &f.k), (&v, &f.v)])?;
    let passed = [
        control_on.report["all_passed"] == true,
        candidate_on.report["all_passed"] == true,
        control_off.report["all_passed"] == true,
        candidate_off.report["all_passed"] == true,
        identical_raw_on,
        identical_raw_off,
        raw_off_matches_on,
        unchanged,
    ];
    Ok(
        json!({"rows": f.rows, "past": f.past, "capacity": f.capacity,
        "control_raw_on": control_on.report, "candidate_raw_on": candidate_on.report,
        "control_raw_off": control_off.report, "candidate_raw_off": candidate_off.report,
        "bitwise_identical_raw_on": identical_raw_on,
        "bitwise_identical_raw_off": identical_raw_off,
        "raw_off_bf16_matches_raw_on": raw_off_matches_on,
        "inputs_unchanged": unchanged, "all_passed": passed.iter().all(|&x| x)}),
    )
}

fn event_samples(
    ctx: &Context,
    function: &Function<'_, '_>,
    b: &Buffers<'_, '_>,
    f: &Fixture,
) -> Result<Vec<f64>> {
    for _ in 0..AB_WARMUPS {
        launch(function, b, f)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = Vec::with_capacity(AB_SAMPLES);
    for _ in 0..AB_SAMPLES {
        start.record()?;
        if let Err(error) = launch(function, b, f) {
            let _ = ctx.synchronize();
            return Err(error);
        }
        end.record()?;
        end.synchronize()?;
        samples.push(f64::from(end.elapsed_since(&start)?) * 1000.0);
    }
    Ok(samples)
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

/// Samples of one kernel, split by which kernel ran first in the measurement sequence.
#[derive(Default)]
struct Sequenced {
    control_then_candidate: Vec<f64>,
    candidate_then_control: Vec<f64>,
}

impl Sequenced {
    fn pooled(&self) -> Vec<f64> {
        [
            &self.control_then_candidate[..],
            &self.candidate_then_control[..],
        ]
        .concat()
    }

    fn summary(&self) -> Value {
        json!({"control_then_candidate_median_us": median(&self.control_then_candidate),
            "candidate_then_control_median_us": median(&self.candidate_then_control),
            "median_us": median(&self.pooled()),
            "control_then_candidate_us": self.control_then_candidate,
            "candidate_then_control_us": self.candidate_then_control})
    }
}

/// AB/BA CUDA-event timing at one key count; raw plane null as in production.
fn timing_case(ctx: &Context, pair: &Pair<'_, '_>, f: Fixture) -> Result<Value> {
    let (q, k, v) = (upload(ctx, &f.q)?, upload(ctx, &f.k)?, upload(ctx, &f.v)?);
    let (control_out, candidate_out) = (scratch(ctx, f.q.len() * 2)?, scratch(ctx, f.q.len() * 2)?);
    let raw = scratch(ctx, 0)?;
    let buffers = |output| Buffers {
        q: &q,
        k: &k,
        v: &v,
        output,
        raw: &raw,
        raw_on: false,
    };
    let (control_b, candidate_b) = (buffers(&control_out), buffers(&candidate_out));
    let (mut control, mut candidate) = (Sequenced::default(), Sequenced::default());
    for _ in 0..AB_ROUNDS {
        control
            .control_then_candidate
            .extend(event_samples(ctx, &pair.control, &control_b, &f)?);
        candidate.control_then_candidate.extend(event_samples(
            ctx,
            &pair.candidate,
            &candidate_b,
            &f,
        )?);
        candidate.candidate_then_control.extend(event_samples(
            ctx,
            &pair.candidate,
            &candidate_b,
            &f,
        )?);
        control
            .candidate_then_control
            .extend(event_samples(ctx, &pair.control, &control_b, &f)?);
    }
    let (control_bits, _) = guarded(&control_out)?;
    let (candidate_bits, _) = guarded(&candidate_out)?;
    let identical = control_bits == candidate_bits;
    let ratio = |a: f64, b: f64| a / b;
    Ok(
        json!({"rows": f.rows, "keys": f.past + f.rows, "past": f.past, "capacity": f.capacity,
        "warmups": AB_WARMUPS, "samples_per_block": AB_SAMPLES, "rounds": AB_ROUNDS,
        "control": control.summary(), "candidate": candidate.summary(),
        "candidate_over_control": ratio(median(&candidate.pooled()), median(&control.pooled())),
        "candidate_over_control_control_first": ratio(
            median(&candidate.control_then_candidate), median(&control.control_then_candidate)),
        "candidate_over_control_candidate_first": ratio(
            median(&candidate.candidate_then_control), median(&control.candidate_then_control)),
        "bitwise_identical": identical, "all_passed": identical,
        "scope": "single-launch CUDA-event time on synthetic inputs; not model prefill"}),
    )
}

/// Tiled candidate against the pipelined control and the oracle, then AB/BA timing at
/// 8192 and 32767 keys (or `--keys`) with `--rows` rows (default 2048).
pub(crate) fn run_tiled(ptx: &str, device: i32, shape: PromptVShape) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "prompt attention tiled trial requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let pair = Pair {
        control: module.function(CONTROL)?,
        candidate: module.function(CANDIDATE)?,
    };
    pair.control.set_max_dynamic_shared(SHARED_BYTES)?;
    pair.candidate.set_max_dynamic_shared(SHARED_BYTES)?;
    let mut correctness = Vec::new();
    for (rows, past, magnitude) in TILED_CASES {
        correctness.push(tiled_case(&ctx, &pair, fixture(rows, past, magnitude))?);
    }
    let keys = shape
        .keys
        .map_or_else(|| TIMING_KEYS.to_vec(), |keys| vec![keys]);
    let mut timing = Vec::new();
    for keys in keys {
        timing.push(timing_case(
            &ctx,
            &pair,
            fixture(shape.rows, keys - shape.rows, 1.0),
        )?);
    }
    let passed = correctness
        .iter()
        .chain(&timing)
        .all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind": "experimental-ninfer-bf16-prompt-attention-tiled", "device": info,
        "control": CONTROL, "candidate": CANDIDATE, "all_passed": passed,
        "correctness": correctness, "timing": timing,
        "resources": {CONTROL: pair.control.resources()?, CANDIDATE: pair.candidate.resources()?},
        "dynamic_shared_bytes": SHARED_BYTES,
        "scope": "synthetic operator correctness and timing only; stream wiring, model quality and graph unqualified"}),
    )
}
