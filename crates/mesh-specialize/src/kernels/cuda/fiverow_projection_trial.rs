//! Operator check of `fp8_a16_small_t_w4v16_segments` against the current kernels.
//!
//! EXACT gate: every output word of every segment equals, bit for bit, both the
//! single-matrix `fp8_a16_small_t_w16s1` launch and (for the dispatched pairs) the
//! `fp8_a16_small_t_w16s1_pair` launch on identical operands, in both the BF16 and FP32
//! planes, across two poisoned candidate launches. Also checked: the independent FP64
//! oracle under the unchanged W16 sliced-K bound, finiteness, BF16 == RNE(raw), guard
//! words and no unwritten output. Event timings are synthetic standalone launches and
//! never model throughput.
use super::driver::{Buffer, Context, Event, Function, Module};
use super::verify_small_t_trial::fixture::Stream;
use crate::{
    entry_reference::{bf16_to_f32, round_bf16},
    kernels::verify_fiverow_projection::{self as candidate, ATTENTION, GDN},
    kernels::verify_gdn_projection::relative_bound,
    stream_verify_small_t_reference::{self as oracle, Fp8Projection, Shape},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const SINGLE: &str = "fp8_a16_small_t_w16s1";
const PAIR: &str = "fp8_a16_small_t_w16s1_pair";
const GUARD: usize = 64;

/// One kernel parameter: a device address or a 32-bit scalar.
#[derive(Clone, Copy)]
enum Arg {
    P(u64),
    U(u32),
}

/// Little-endian 8-byte slots; CUDA reads each parameter's own size (as `ops::Args`).
fn launch(f: &Function<'_, '_>, grid: u32, threads: u32, args: &[Arg]) -> Result<()> {
    let mut slots: Vec<u64> = args
        .iter()
        .map(|a| match *a {
            Arg::P(p) => p,
            Arg::U(u) => u64::from(u),
        })
        .collect();
    let mut pointers: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|s| std::ptr::from_mut(s).cast())
        .collect();
    // SAFETY: Parameters are in each entry's declared order (u64 pointers, u32 scalars in
    // the low bytes of little-endian slots); every buffer covers its documented extent and
    // outlives the caller's synchronize; grid/block are the entry's contract.
    unsafe { f.launch([grid, 1, 1], [threads, 1, 1], 0, &mut pointers) }
}

struct Matrix<'c> {
    n: usize,
    weight: Buffer<'c>,
    scale: Buffer<'c>,
    host_weight: Vec<u8>,
    host_scale: Vec<u16>,
}

struct Out<'c> {
    values: Buffer<'c>,
    raw: Buffer<'c>,
}

struct Planes {
    values: Vec<u16>,
    raw: Vec<u32>,
    guards: bool,
}

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn upload<'c>(ctx: &'c Context, bytes: &[u8]) -> Result<Buffer<'c>> {
    let buffer = Buffer::new(ctx, bytes.len().max(16))?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

fn poisoned<'c>(ctx: &'c Context, elements: usize) -> Result<Out<'c>> {
    Ok(Out {
        values: upload(ctx, &vec![0xff; (elements + GUARD) * 2])?,
        raw: upload(ctx, &vec![0xff; (elements + GUARD) * 4])?,
    })
}

fn download(out: &Out<'_>, elements: usize) -> Result<Planes> {
    let mut v = vec![0; (elements + GUARD) * 2];
    out.values.download(&mut v)?;
    let mut r = vec![0; (elements + GUARD) * 4];
    out.raw.download(&mut r)?;
    let guards = v[elements * 2..]
        .iter()
        .chain(&r[elements * 4..])
        .all(|&b| b == 0xff);
    let values = v[..elements * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    let raw = r[..elements * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    Ok(Planes {
        values,
        raw,
        guards,
    })
}

struct Kernels<'m, 'c> {
    candidate: Function<'m, 'c>,
    single: Function<'m, 'c>,
    pair: Function<'m, 'c>,
}

struct Case<'c> {
    k: usize,
    tokens: usize,
    input: Buffer<'c>,
    host_input: Vec<u16>,
    matrices: Vec<Matrix<'c>>,
}

impl<'c> Case<'c> {
    fn new(ctx: &'c Context, channels: &[usize], k: usize, tokens: usize) -> Result<Self> {
        let seed = channels.iter().fold(k * 131 + tokens, |a, n| a * 31 + n);
        let mut stream = Stream::new(u64::try_from(seed)?);
        let host_input = stream.activations(tokens * k);
        let mut matrices = Vec::new();
        for &n in channels {
            let host_weight = stream.e4m3_weights(n * k);
            let host_scale = stream.bf16_scales(n);
            matrices.push(Matrix {
                n,
                weight: upload(ctx, &host_weight)?,
                scale: upload(ctx, &words(&host_scale))?,
                host_weight,
                host_scale,
            });
        }
        Ok(Self {
            k,
            tokens,
            input: upload(ctx, &words(&host_input))?,
            host_input,
            matrices,
        })
    }

    fn dims(&self) -> Result<[u32; 2]> {
        Ok([u32::try_from(self.k)?, u32::try_from(self.tokens)?])
    }

    fn segments(&self, f: &Function<'_, '_>, outs: &[Out<'_>]) -> Result<()> {
        let mut args = vec![Arg::P(self.input.pointer())];
        let mut rows = 0;
        for index in 0..candidate::MAX_SEGMENTS {
            match (self.matrices.get(index), outs.get(index)) {
                (Some(m), Some(o)) => {
                    args.extend([
                        Arg::P(m.weight.pointer()),
                        Arg::P(m.scale.pointer()),
                        Arg::P(o.values.pointer()),
                        Arg::P(o.raw.pointer()),
                        Arg::U(u32::try_from(m.n)?),
                    ]);
                    rows += m.n;
                }
                _ => args.extend([Arg::P(0), Arg::P(0), Arg::P(0), Arg::P(0), Arg::U(0)]),
            }
        }
        let [k, tokens] = self.dims()?;
        args.extend([Arg::U(k), Arg::U(tokens)]);
        let grid = u32::try_from(rows / candidate::ROWS_PER_CTA)?;
        launch(f, grid, candidate::THREADS, &args)
    }

    fn single(&self, f: &Function<'_, '_>, index: usize, out: &Out<'_>) -> Result<()> {
        let m = &self.matrices[index];
        let [k, tokens] = self.dims()?;
        let args = [
            Arg::P(self.input.pointer()),
            Arg::P(m.weight.pointer()),
            Arg::P(m.scale.pointer()),
            Arg::P(out.values.pointer()),
            Arg::P(out.raw.pointer()),
            Arg::U(u32::try_from(m.n)?),
            Arg::U(k),
            Arg::U(tokens),
        ];
        launch(f, u32::try_from(m.n / 16)?, 512, &args)
    }

    fn pair(&self, f: &Function<'_, '_>, [a, b]: [usize; 2], outs: [&Out<'_>; 2]) -> Result<()> {
        let [k, tokens] = self.dims()?;
        let mut args = vec![Arg::P(self.input.pointer())];
        for (index, out) in [a, b].into_iter().zip(outs) {
            let m = &self.matrices[index];
            args.extend([
                Arg::P(m.weight.pointer()),
                Arg::P(m.scale.pointer()),
                Arg::P(out.values.pointer()),
                Arg::P(out.raw.pointer()),
                Arg::U(u32::try_from(m.n)?),
            ]);
        }
        args.extend([Arg::U(k), Arg::U(tokens)]);
        let rows = self.matrices[a].n + self.matrices[b].n;
        launch(f, u32::try_from(rows / 16)?, 512, &args)
    }
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "five-row projection check requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let kernels = Kernels {
        candidate: module.function(candidate::KERNEL)?,
        single: module.function(SINGLE)?,
        pair: module.function(PAIR)?,
    };
    let mut cases = Vec::new();
    for channels in [&GDN[..], &ATTENTION] {
        for tokens in [1, 2, 3, 4, 5, 8] {
            cases.push(exact_case(&ctx, &kernels, channels, 5120, tokens)?);
        }
    }
    for channels in [&[48, 32, 16][..], &[16][..], &[32, 16][..], &[16, 16, 16]] {
        for k in [1024, 2048, 5120] {
            for tokens in [1, 5, 8] {
                cases.push(exact_case(&ctx, &kernels, channels, k, tokens)?);
            }
        }
    }
    let timing = [&GDN[..], &ATTENTION]
        .into_iter()
        .map(|channels| time(&ctx, &kernels, channels))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({
        "kind": "fiverow-projection-check", "classification": "EXACT",
        "all_passed": cases.iter().all(|c| c["passed"] == true),
        "case_count": cases.len(), "device": ctx.info(), "kernel": candidate::KERNEL,
        "geometry": {"block": [candidate::THREADS, 1, 1], "grid": "[sum(n)/16,1,1]",
            "static_shared_bytes": 8192, "k_warps": 4, "virtual_w16_slices": 16, "stages": 1},
        "resources": {"candidate": kernels.candidate.resources()?,
            "single": kernels.single.resources()?, "pair": kernels.pair.resources()?},
        "cases": cases, "timing": timing,
        "gate": "bitwise BF16 and FP32 planes equal fp8_a16_small_t_w16s1 per segment and fp8_a16_small_t_w16s1_pair for dispatched pairs; repeat bitwise; FP64 oracle within the unchanged W16 bound; finite; BF16 == RNE(raw); guards; no unwritten words",
        "timing_scope": "synthetic standalone CUDA events, 7 alternating pairs x 32 launches; not model throughput",
    }))
}

/// Downloaded planes of one case: two candidate repeats, per-segment single launches,
/// and the dispatched pair (GDN qkv+z, attention k+v) where the case has one.
struct Results {
    repeats: [Vec<Planes>; 2],
    single: Vec<Planes>,
    pair: Option<([usize; 2], [Planes; 2])>,
}

fn fresh<'c>(ctx: &'c Context, sizes: &[usize]) -> Result<Vec<Out<'c>>> {
    sizes.iter().map(|&e| poisoned(ctx, e)).collect()
}

fn download_all(outs: &[Out<'_>], sizes: &[usize]) -> Result<Vec<Planes>> {
    outs.iter()
        .zip(sizes)
        .map(|(o, &e)| download(o, e))
        .collect()
}

fn launch_all(ctx: &Context, kernels: &Kernels<'_, '_>, case: &Case<'_>) -> Result<Results> {
    let sizes: Vec<usize> = case.matrices.iter().map(|m| m.n * case.tokens).collect();
    let mut repeats = [Vec::new(), Vec::new()];
    for planes in &mut repeats {
        let outs = fresh(ctx, &sizes)?;
        case.segments(&kernels.candidate, &outs)?;
        ctx.synchronize()?;
        *planes = download_all(&outs, &sizes)?;
    }
    let controls = fresh(ctx, &sizes)?;
    for (index, out) in controls.iter().enumerate() {
        case.single(&kernels.single, index, out)?;
    }
    let indices = match case.matrices.len() {
        2 => Some([0, 1]),
        3 => Some([1, 2]),
        _ => None,
    };
    let mut pair = None;
    if let Some([a, b]) = indices {
        let outs = [poisoned(ctx, sizes[a])?, poisoned(ctx, sizes[b])?];
        case.pair(&kernels.pair, [a, b], [&outs[0], &outs[1]])?;
        ctx.synchronize()?;
        let planes = [download(&outs[0], sizes[a])?, download(&outs[1], sizes[b])?];
        pair = Some(([a, b], planes));
    }
    ctx.synchronize()?;
    Ok(Results {
        repeats,
        single: download_all(&controls, &sizes)?,
        pair,
    })
}

fn mismatches(x: &Planes, y: &Planes) -> usize {
    let values = x.values.iter().zip(&y.values).filter(|(a, b)| a != b);
    let raw = x.raw.iter().zip(&y.raw).filter(|(a, b)| a != b);
    values.count() + raw.count()
}

fn judge(case: &Case<'_>, results: &Results, index: usize) -> Result<Value> {
    let m = &case.matrices[index];
    let first = &results.repeats[0][index];
    let shape = Shape {
        n: m.n,
        k: case.k,
        tokens: case.tokens,
    };
    let expected = oracle::fp8_projection(&Fp8Projection {
        input: &case.host_input,
        weight: &m.host_weight,
        scale: &m.host_scale,
        shape,
    })?;
    let relative = relative_bound(case.k, 16)?;
    let within = expected.iter().zip(&first.raw).all(|(dot, &raw)| {
        let error = (f64::from(f32::from_bits(raw)) - dot.value).abs();
        error.is_finite() && error <= relative * dot.absolute
    });
    let finite = first.raw.iter().all(|&r| f32::from_bits(r).is_finite())
        && first.values.iter().all(|&v| bf16_to_f32(v).is_finite());
    let rne =
        (first.values.iter().zip(&first.raw)).all(|(&v, &r)| v == round_bf16(f32::from_bits(r)));
    let unwritten = first.values.iter().filter(|&&v| v == 0xffff).count()
        + first.raw.iter().filter(|&&r| r == u32::MAX).count();
    let vs_single = mismatches(first, &results.single[index]);
    let vs_repeat = mismatches(first, &results.repeats[1][index]);
    let vs_pair = results.pair.as_ref().and_then(|(indices, planes)| {
        let slot = indices.iter().position(|&i| i == index)?;
        Some(mismatches(first, &planes[slot]))
    });
    let guards = first.guards && results.repeats[1][index].guards && results.single[index].guards;
    let exact = vs_single == 0 && vs_repeat == 0 && vs_pair.unwrap_or(0) == 0;
    let passed = within && finite && rne && unwritten == 0 && guards && exact;
    Ok(
        json!({"n": m.n, "passed": passed, "mismatches_vs_w16s1": vs_single,
        "mismatches_vs_w16s1_pair": vs_pair, "repeat_mismatches": vs_repeat,
        "within_fp64_bound": within, "relative_bound": relative, "finite": finite,
        "bf16_matches_raw_rne": rne, "unwritten_words": unwritten, "guards_intact": guards}),
    )
}

fn exact_case(
    ctx: &Context,
    kernels: &Kernels<'_, '_>,
    channels: &[usize],
    k: usize,
    tokens: usize,
) -> Result<Value> {
    let case = Case::new(ctx, channels, k, tokens)?;
    let results = launch_all(ctx, kernels, &case)?;
    let segments = (0..channels.len())
        .map(|index| judge(&case, &results, index))
        .collect::<Result<Vec<_>>>()?;
    let passed = segments.iter().all(|s| s["passed"] == true);
    Ok(
        json!({"channels": channels, "k": k, "tokens": tokens, "passed": passed,
        "segments": segments}),
    )
}

fn time(ctx: &Context, kernels: &Kernels<'_, '_>, channels: &[usize]) -> Result<Value> {
    let case = Case::new(ctx, channels, 5120, 5)?;
    let outs = channels
        .iter()
        .map(|n| poisoned(ctx, n * 5))
        .collect::<Result<Vec<_>>>()?;
    // Arm 0: the launches the current dispatch makes; arm 1: one segmented launch.
    let enqueue = |arm: usize| -> Result<()> {
        match (arm, channels.len()) {
            (0, 2) => case.pair(&kernels.pair, [0, 1], [&outs[0], &outs[1]]),
            (0, _) => {
                case.single(&kernels.single, 0, &outs[0])?;
                case.pair(&kernels.pair, [1, 2], [&outs[1], &outs[2]])
            }
            _ => case.segments(&kernels.candidate, &outs),
        }
    };
    for arm in 0..2 {
        enqueue(arm)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = [Vec::new(), Vec::new()];
    for pair in 0..7 {
        let order = if pair % 2 == 0 { [0, 1] } else { [1, 0] };
        for arm in order {
            start.record()?;
            for _ in 0..32 {
                enqueue(arm)?;
            }
            end.record()?;
            end.synchronize()?;
            samples[arm].push(f64::from(end.elapsed_since(&start)?) * 1000.0 / 32.0);
        }
    }
    let median = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    };
    Ok(json!({"channels": channels, "tokens": 5, "k": 5120,
        "current_launches": if channels.len() == 2 { "w16s1_pair grid 1024" } else { "w16s1 grid 768 + w16s1_pair grid 128" },
        "candidate_launch": format!("{} grid {}", candidate::KERNEL, channels.iter().sum::<usize>() / 16),
        "current_us": samples[0], "candidate_us": samples[1],
        "current_median_us": median(&samples[0]), "candidate_median_us": median(&samples[1])}))
}
