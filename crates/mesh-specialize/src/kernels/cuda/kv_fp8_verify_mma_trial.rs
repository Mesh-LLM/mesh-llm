//! Bounded synthetic qualification of `attention_split_fine_fp8_mma[_position]` against
//! the independent FP64 oracle and the `attention_split_fine_fp8` control (both
//! followed by the unchanged `attention_split_reduce_bf16`); CUDA-event timing is
//! partial-plus-reduce on synthetic inputs, never model throughput.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::{
    attention_online_reference::Attention, attention_v2_reference as oracle,
    entry_reference::round_bf16, kernels::candidate_checks::PromptVShape,
    kernels::kv_fp8_verify_mma as selector,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
const FILL: u8 = 0xa5;
const SCALE: f32 = 0.0625;
const MAX_SLOTS: usize = 85;
const V1_BLOCK: u32 = 192;
const WARMUPS: usize = 5;
const SAMPLES: usize = 50;
const ROUNDS: usize = 3;
const TIMING_KEYS: [usize; 2] = [8192, 32767];
/// Sanity gate on the timing fixtures only; correctness is gated by the oracle cases.
const TIMING_MAX_DIFF: f32 = 1.0e-3;
/// (rows, past, magnitude, spare capacity): tails inside and across 32-key tiles, past 0,
/// every row count 2..=5, wide magnitude, and a wide capacity so most splits are inactive.
const CASES: [(usize, usize, f32, usize); 14] = [
    (2, 0, 1.0, 19),
    (3, 1, 1.0, 19),
    (4, 14, 1.0, 19),
    (5, 0, 1.0, 19),
    (5, 27, 1.0, 19),
    (5, 28, 1.0, 19),
    (5, 31, 1.0, 19),
    (5, 32, 1.0, 19),
    (2, 62, 1.0, 19),
    (3, 4093, 1.0, 19),
    (5, 8190, 1.0, 19),
    (5, 67, 16.0, 19),
    (4, 33, 1.0, 1500),
    (5, 513, 8.0, 1500),
];

struct Fixture {
    rows: usize,
    past: usize,
    capacity: usize,
    q: Vec<u16>,
    k: Vec<u8>,
    v: Vec<u8>,
    k_scale: Vec<u16>,
    v_scale: Vec<u16>,
}

impl Fixture {
    fn slots(&self) -> usize {
        self.capacity.div_ceil(16).min(MAX_SLOTS)
    }
}

fn value(index: usize, seed: u32, magnitude: f32) -> u16 {
    let mut x = (index as u32).wrapping_add(seed);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    round_bf16(((x % 1025) as f32 - 512.0) * magnitude / 512.0)
}

/// Cache rows past the initialized prefix are NaN poison and must never be read.
fn fixture(rows: usize, past: usize, magnitude: f32, spare: usize) -> Result<Fixture> {
    let capacity = past + rows + spare;
    let q = (0..rows * 24 * 256)
        .map(|i| value(i, 17, magnitude))
        .collect();
    let mut k = vec![0x7fc0; capacity * 4 * 256];
    let mut v = k.clone();
    for i in 0..(past + rows) * 4 * 256 {
        k[i] = value(i, 311, magnitude);
        v[i] = value(i, 971, 1.0);
    }
    let initialized = (past + rows) * 4;
    let encode = |values: &[u16]| {
        crate::kv_fp8_reference::encode_bf16_rows(&values[..initialized * 256], initialized)
    };
    // Fixture generation uses the independent host encoder, never a device codec.
    let (key, value) = (encode(&k)?, encode(&v)?);
    ensure!(
        key.status
            .iter()
            .chain(&value.status)
            .all(|status| *status == 0),
        "fixture encode failed"
    );
    let pad_codes = |mut codes: Vec<u8>| {
        codes.resize(capacity * 4 * 256, 0x7f);
        codes
    };
    let pad_scales = |mut scales: Vec<u16>| {
        scales.resize(capacity * 4, 0x7e00);
        scales
    };
    Ok(Fixture {
        rows,
        past,
        capacity,
        q,
        k: pad_codes(key.codes),
        v: pad_codes(value.codes),
        k_scale: pad_scales(key.scales_f16),
        v_scale: pad_scales(value.scales_f16),
    })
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
    buffer.upload(&vec![FILL; size + GUARD])?;
    Ok(buffer)
}

fn guarded(buffer: &Buffer<'_>) -> Result<(Vec<u8>, bool)> {
    let mut data = vec![0; buffer.len()];
    buffer.download(&mut data)?;
    let guard = data.split_off(data.len() - GUARD);
    Ok((data, guard.iter().all(|&x| x == FILL)))
}

fn floats(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}

fn halves(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|x| u16::from_le_bytes(*x))
        .collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(
            0.0,
            |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) },
        )
}

struct Inputs<'a, 'ctx> {
    q: &'a Buffer<'ctx>,
    k: &'a Buffer<'ctx>,
    v: &'a Buffer<'ctx>,
    k_scale: &'a Buffer<'ctx>,
    v_scale: &'a Buffer<'ctx>,
}

struct Outputs<'ctx> {
    workspace: Buffer<'ctx>,
    output: Buffer<'ctx>,
    raw: Buffer<'ctx>,
}

impl<'ctx> Outputs<'ctx> {
    fn new(ctx: &'ctx Context, f: &Fixture) -> Result<Self> {
        let workspace = f.rows * 24 * f.slots() * 258 * 4;
        Ok(Self {
            workspace: scratch(ctx, workspace)?,
            output: scratch(ctx, f.q.len() * 2)?,
            raw: scratch(ctx, f.q.len() * 4)?,
        })
    }
}

/// One partial entry and its block width.
#[derive(Clone, Copy)]
struct Partial<'a, 'm, 'ctx> {
    function: &'a Function<'m, 'ctx>,
    block: u32,
    position: Option<&'a Buffer<'ctx>>,
}

fn launch_partial(
    partial: Partial<'_, '_, '_>,
    inputs: &Inputs<'_, '_>,
    out: &Outputs<'_>,
    f: &Fixture,
) -> Result<()> {
    let mut pointers = vec![
        inputs.q.pointer(),
        inputs.k.pointer(),
        inputs.v.pointer(),
        inputs.k_scale.pointer(),
        inputs.v_scale.pointer(),
        out.workspace.pointer(),
    ];
    let mut dims = vec![f.rows as u32, 24, 4, 256, f.past as u32];
    dims.extend([f.capacity as u32, f.slots() as u32]);
    if let Some(position) = partial.position {
        pointers.push(position.pointer());
        dims.remove(4);
    }
    let mut scale = SCALE;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| (p as *mut u64).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| (d as *mut u32).cast::<c_void>()));
    args.push((&mut scale as *mut f32).cast());
    let grid = [4, f.slots() as u32, 1];
    // SAFETY: Exact admitted extents in same-context allocations, kept live through the
    // caller's synchronization; the entries use only static shared memory.
    unsafe {
        partial
            .function
            .launch(grid, [partial.block, 1, 1], 0, &mut args)
    }
}

fn launch_reduce(reduce: &Function<'_, '_>, out: &Outputs<'_>, f: &Fixture) -> Result<()> {
    let mut pointers = [
        out.workspace.pointer(),
        out.output.pointer(),
        out.raw.pointer(),
    ];
    let mut dims = [f.rows as u32, f.slots() as u32];
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| (p as *mut u64).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| (d as *mut u32).cast::<c_void>()));
    // SAFETY: The default stream orders the fully written workspace before the reduce.
    unsafe { reduce.launch([(f.rows * 24) as u32, 1, 1], [256, 1, 1], 0, &mut args) }
}

struct Kernels<'m, 'ctx> {
    v1: Function<'m, 'ctx>,
    mma: Function<'m, 'ctx>,
    mma_position: Function<'m, 'ctx>,
    reduce: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    fn load(module: &'m Module<'ctx>) -> Result<Self> {
        Ok(Self {
            v1: module.function("attention_split_fine_fp8")?,
            mma: module.function(selector::KERNELS[0])?,
            mma_position: module.function(selector::KERNELS[1])?,
            reduce: module.function("attention_split_reduce_bf16")?,
        })
    }

    fn pair(
        &self,
        partial: Partial<'_, '_, '_>,
        inputs: &Inputs<'_, '_>,
        out: &Outputs<'_>,
        f: &Fixture,
    ) -> Result<()> {
        launch_partial(partial, inputs, out, f)?;
        launch_reduce(&self.reduce, out, f)
    }
}

struct Pass {
    raw: Vec<f32>,
    bits: Vec<u16>,
    report: Value,
}

/// Run one partial-plus-reduce into fresh guarded buffers and compare with the oracle.
fn pass(
    ctx: &Context,
    kernels: &Kernels<'_, '_>,
    partial: Partial<'_, '_, '_>,
    (inputs, f, expected): (&Inputs<'_, '_>, &Fixture, &Attention),
) -> Result<Pass> {
    let out = Outputs::new(ctx, f)?;
    let launched = kernels.pair(partial, inputs, &out, f);
    let sync = ctx.synchronize();
    launched?;
    sync?;
    let ((raw, raw_guard), (bits, bits_guard), (_, workspace_guard)) = (
        guarded(&out.raw)?,
        guarded(&out.output)?,
        guarded(&out.workspace)?,
    );
    let (raw, bits) = (floats(&raw), halves(&bits));
    let mut report = oracle::compare(&raw, &bits, expected)?;
    let guards = raw_guard && bits_guard && workspace_guard;
    report["guards_intact"] = json!(guards);
    report["all_passed"] = json!(guards && report["all_passed"] == true);
    report["max_abs_error_vs_fp64"] = json!(max_abs(&raw, &expected.unrounded));
    Ok(Pass { raw, bits, report })
}

fn inputs_unchanged(pairs: &[(&Buffer<'_>, Vec<u8>)]) -> Result<bool> {
    let mut same = true;
    for (buffer, expected) in pairs {
        let mut data = vec![0; buffer.len()];
        buffer.download(&mut data)?;
        same &= data == *expected;
    }
    Ok(same)
}

fn upload_codes<'a>(ctx: &'a Context, codes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, codes.len())?;
    buffer.upload(codes)?;
    Ok(buffer)
}

fn expected(f: &Fixture) -> Result<Attention> {
    let rows = (f.past + f.rows) * 4;
    let decode = |codes: &[u8], scales: &[u16]| -> Result<Vec<u16>> {
        let decoded =
            crate::kv_fp8_reference::decode_bf16_rows(&codes[..rows * 256], &scales[..rows], rows)?;
        ensure!(
            decoded.status.iter().all(|status| *status == 0),
            "invalid fixture KV"
        );
        let mut values = decoded.values_bf16;
        values.resize(f.capacity * 4 * 256, 0x7fc0);
        Ok(values)
    };
    oracle::run(
        &f.q,
        &decode(&f.k, &f.k_scale)?,
        &decode(&f.v, &f.v_scale)?,
        f.rows,
        f.past,
        f.capacity,
    )
}

fn correctness(ctx: &Context, kernels: &Kernels<'_, '_>, f: Fixture) -> Result<Value> {
    let expected = expected(&f)?;
    let (q, k, v) = (
        upload(ctx, &f.q)?,
        upload_codes(ctx, &f.k)?,
        upload_codes(ctx, &f.v)?,
    );
    let (k_scale, v_scale) = (upload(ctx, &f.k_scale)?, upload(ctx, &f.v_scale)?);
    let inputs = Inputs {
        q: &q,
        k: &k,
        v: &v,
        k_scale: &k_scale,
        v_scale: &v_scale,
    };
    let position = Buffer::new(ctx, 4)?;
    position.upload(&(f.past as u32).to_le_bytes())?;
    let context = (&inputs, &f, &expected);
    let partial = |function, block, position| Partial {
        function,
        block,
        position,
    };
    let control = pass(ctx, kernels, partial(&kernels.v1, V1_BLOCK, None), context)?;
    let eager = pass(
        ctx,
        kernels,
        partial(&kernels.mma, selector::THREADS, None),
        context,
    )?;
    let graph = pass(
        ctx,
        kernels,
        partial(&kernels.mma_position, selector::THREADS, Some(&position)),
        context,
    )?;
    let identical = eager.bits == graph.bits && eager.raw == graph.raw;
    let unchanged = inputs_unchanged(&[
        (&q, bytes(&f.q)),
        (&k, f.k.clone()),
        (&v, f.v.clone()),
        (&k_scale, bytes(&f.k_scale)),
        (&v_scale, bytes(&f.v_scale)),
    ])?;
    let passed = [
        control.report["all_passed"] == true,
        eager.report["all_passed"] == true,
        graph.report["all_passed"] == true,
        identical,
        unchanged,
    ];
    Ok(
        json!({"rows": f.rows, "past": f.past, "capacity": f.capacity, "split_slots": f.slots(),
        "v1": control.report, "mma": eager.report, "mma_position": graph.report,
        "max_abs_error_vs_fp64": {"v1": control.report["max_abs_error_vs_fp64"],
            "mma": eager.report["max_abs_error_vs_fp64"]},
        "max_abs_mma_vs_v1": max_abs(&eager.raw, &control.raw),
        "position_bitwise_identical": identical, "inputs_unchanged": unchanged,
        "all_passed": passed.iter().all(|&x| x)}),
    )
}

/// Rows past the kernel's contract must return without writing a single workspace byte.
fn out_of_contract_rows(ctx: &Context, kernels: &Kernels<'_, '_>) -> Result<Value> {
    let mut f = fixture(5, 100, 1.0, 19)?;
    f.rows = 6;
    f.q = (0..6 * 24 * 256).map(|i| value(i, 17, 1.0)).collect();
    let (q, k, v) = (
        upload(ctx, &f.q)?,
        upload_codes(ctx, &f.k)?,
        upload_codes(ctx, &f.v)?,
    );
    let (k_scale, v_scale) = (upload(ctx, &f.k_scale)?, upload(ctx, &f.v_scale)?);
    let inputs = Inputs {
        q: &q,
        k: &k,
        v: &v,
        k_scale: &k_scale,
        v_scale: &v_scale,
    };
    let out = Outputs::new(ctx, &f)?;
    let partial = Partial {
        function: &kernels.mma,
        block: selector::THREADS,
        position: None,
    };
    let launched = launch_partial(partial, &inputs, &out, &f);
    let sync = ctx.synchronize();
    launched?;
    sync?;
    let (data, guard) = guarded(&out.workspace)?;
    let untouched = data.iter().all(|&x| x == FILL);
    Ok(
        json!({"rows": 6, "workspace_untouched": untouched, "guard_intact": guard,
        "all_passed": untouched && guard}),
    )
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
    control_first: Vec<f64>,
    candidate_first: Vec<f64>,
}

impl Sequenced {
    fn pooled(&self) -> Vec<f64> {
        [&self.control_first[..], &self.candidate_first[..]].concat()
    }

    fn summary(&self) -> Value {
        json!({"control_first_median_us": median(&self.control_first),
            "candidate_first_median_us": median(&self.candidate_first),
            "median_us": median(&self.pooled()),
            "control_first_us": self.control_first, "candidate_first_us": self.candidate_first})
    }
}

struct Timed<'a, 'ctx> {
    partial: Partial<'a, 'a, 'ctx>,
    out: &'a Outputs<'ctx>,
}

fn event_samples(
    ctx: &Context,
    kernels: &Kernels<'_, '_>,
    run: &Timed<'_, '_>,
    (inputs, f): (&Inputs<'_, '_>, &Fixture),
) -> Result<Vec<f64>> {
    for _ in 0..WARMUPS {
        kernels.pair(run.partial, inputs, run.out, f)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        start.record()?;
        if let Err(error) = kernels.pair(run.partial, inputs, run.out, f) {
            ctx.synchronize()?;
            return Err(error);
        }
        end.record()?;
        end.synchronize()?;
        samples.push(f64::from(end.elapsed_since(&start)?) * 1000.0);
    }
    Ok(samples)
}

/// AB/BA CUDA-event timing of v1 (control) against the MMA candidate at one key count.
fn timing_case(ctx: &Context, kernels: &Kernels<'_, '_>, f: Fixture) -> Result<Value> {
    let (q, k, v) = (
        upload(ctx, &f.q)?,
        upload_codes(ctx, &f.k)?,
        upload_codes(ctx, &f.v)?,
    );
    let (k_scale, v_scale) = (upload(ctx, &f.k_scale)?, upload(ctx, &f.v_scale)?);
    let inputs = Inputs {
        q: &q,
        k: &k,
        v: &v,
        k_scale: &k_scale,
        v_scale: &v_scale,
    };
    let (control_out, candidate_out) = (Outputs::new(ctx, &f)?, Outputs::new(ctx, &f)?);
    let control = Timed {
        partial: Partial {
            function: &kernels.v1,
            block: V1_BLOCK,
            position: None,
        },
        out: &control_out,
    };
    let candidate = Timed {
        partial: Partial {
            function: &kernels.mma,
            block: selector::THREADS,
            position: None,
        },
        out: &candidate_out,
    };
    let shared = (&inputs, &f);
    let (mut control_times, mut candidate_times) = (Sequenced::default(), Sequenced::default());
    for _ in 0..ROUNDS {
        control_times
            .control_first
            .extend(event_samples(ctx, kernels, &control, shared)?);
        candidate_times
            .control_first
            .extend(event_samples(ctx, kernels, &candidate, shared)?);
        candidate_times
            .candidate_first
            .extend(event_samples(ctx, kernels, &candidate, shared)?);
        control_times
            .candidate_first
            .extend(event_samples(ctx, kernels, &control, shared)?);
    }
    let control_raw = floats(&guarded(&control_out.raw)?.0);
    let candidate_raw = floats(&guarded(&candidate_out.raw)?.0);
    let difference = max_abs(&candidate_raw, &control_raw);
    let ratio = |a: &[f64], b: &[f64]| median(a) / median(b);
    let passed = difference.is_finite() && difference <= TIMING_MAX_DIFF;
    Ok(
        json!({"rows": f.rows, "keys": f.past + f.rows, "past": f.past, "capacity": f.capacity,
        "split_slots": f.slots(), "warmups": WARMUPS, "samples_per_block": SAMPLES,
        "rounds": ROUNDS, "v1": control_times.summary(), "mma": candidate_times.summary(),
        "mma_over_v1": ratio(&candidate_times.pooled(), &control_times.pooled()),
        "mma_over_v1_v1_first": ratio(&candidate_times.control_first, &control_times.control_first),
        "mma_over_v1_mma_first": ratio(&candidate_times.candidate_first, &control_times.candidate_first),
        "max_abs_mma_vs_v1": difference, "sanity_max_abs_gate": TIMING_MAX_DIFF,
        "all_passed": passed,
        "scope": "single partial-plus-reduce CUDA-event time on synthetic inputs; not model decode"}),
    )
}

/// MMA candidate against the oracle and v1 over `CASES`, then AB/BA timing at 8192 and 32767
/// keys (or `--keys`) with `--rows` rows (default 5).
pub(crate) fn run(ptx: &str, device: i32, shape: PromptVShape) -> Result<Value> {
    ensure!(
        selector::uses(shape.rows),
        "verify attention MMA check needs --rows in {}..={}",
        selector::MIN_ROWS,
        selector::MAX_ROWS
    );
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "verify attention MMA check requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let kernels = Kernels::load(&module)?;
    let mut cases = Vec::new();
    for (rows, past, magnitude, spare) in CASES {
        cases.push(correctness(
            &ctx,
            &kernels,
            fixture(rows, past, magnitude, spare)?,
        )?);
    }
    let contract = out_of_contract_rows(&ctx, &kernels)?;
    let key_counts = shape
        .keys
        .map_or_else(|| TIMING_KEYS.to_vec(), |keys| vec![keys]);
    let mut timing = Vec::new();
    for keys in key_counts {
        timing.push(timing_case(
            &ctx,
            &kernels,
            fixture(shape.rows, keys - shape.rows, 1.0, 19)?,
        )?);
    }
    let passed = cases
        .iter()
        .chain(&timing)
        .chain([&contract])
        .all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind": "experimental-fp8-kv-verify-attention-mma", "device": info,
        "control": "attention_split_fine_fp8", "candidate": selector::KERNELS,
        "all_passed": passed, "correctness": cases, "out_of_contract": contract,
        "timing": timing,
        "resources": {"v1": kernels.v1.resources()?, "mma": kernels.mma.resources()?,
            "mma_position": kernels.mma_position.resources()?,
            "reduce": kernels.reduce.resources()?},
        "scope": "synthetic operator correctness and timing only; stream wiring, graph replay and model quality unqualified"}),
    )
}
