//! Bounded synthetic qualification of `attention_prompt_bf16` against the
//! independent FP64 oracle; CUDA-event timing is kernel-only, never model throughput.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::{attention_prompt_reference as oracle, entry_reference::round_bf16};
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
}

fn launch(function: &Function<'_, '_>, b: &Buffers<'_, '_>, f: &Fixture) -> Result<()> {
    let mut pointers = [
        b.q.pointer(),
        b.k.pointer(),
        b.v.pointer(),
        b.output.pointer(),
        b.raw.pointer(),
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
