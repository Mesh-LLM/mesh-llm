//! Bounded standalone shared-weight operator and actual CUDA-event comparisons.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::kernels::{canonical_fp8_rows, canonical_fp8_shared as candidate};
use anyhow::{Result, ensure};
use canonical_fp8_rows::reference::{Fixture, Pattern};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 256;
const SLOTS: usize = 6;
const CONTROL: &str = canonical_fp8_rows::CONTROL;
const ROW_LIFT: &str = canonical_fp8_rows::KERNEL;
const SLICED: &str = "fp8_a16_small_t_w16s1";

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let ordinary = module.function(CONTROL)?;
    let mut resources = Vec::new();
    let mut cases = Vec::new();
    for (index, name) in candidate::KERNELS.iter().enumerate() {
        let shared = module.function(name)?;
        resources.push(json!({"symbol":name,"resources":shared.resources()?}));
        let capacity = index + 1;
        for k in [256, 512, 5120, 6144, 17408] {
            for n in [1, 2, 15, 16, 17, 31, 33] {
                for pattern in [
                    Pattern::RandomFinite,
                    Pattern::Cancellation,
                    Pattern::Bf16Boundary,
                ] {
                    cases.push(case(
                        &ctx,
                        [&ordinary, &shared],
                        Fixture::new(n, k, capacity, pattern),
                        capacity,
                        pattern,
                    )?);
                }
            }
        }
        for n in [6144, 10240] {
            cases.push(case(
                &ctx,
                [&ordinary, &shared],
                Fixture::new(n, 5120, capacity, Pattern::RandomFinite),
                capacity,
                Pattern::RandomFinite,
            )?);
        }
        // Exercise inactive named slots in EVERY larger specialization. Payloads
        // contain only active inputs plus poisoned suffix, with independently
        // changed suffix and reversed active order in the second case variant.
        for active in 1..capacity {
            cases.push(case(
                &ctx,
                [&ordinary, &shared],
                Fixture::new(17, 5120, active, Pattern::RandomFinite),
                capacity,
                Pattern::RandomFinite,
            )?);
        }
    }
    let all_passed = cases.iter().all(|c| c["all_passed"] == true);
    // Do not benchmark a candidate already disproved by operator comparisons.
    let timing = if all_passed {
        timing(&ctx, &module)?
    } else {
        Value::Null
    };
    Ok(
        json!({"kind":"canonical-fp8-shared-check", "inactive_default":true,
        "device":ctx.info(), "jit_log":module.jit_log(),
        "ordinary_kernel":CONTROL, "ordinary_resources":ordinary.resources()?,
        "candidate_resources":resources, "block":[256,1,1], "dynamic_shared_bytes":0,
        "guard_bytes_each_side":GUARD, "allocated_token_slots":SLOTS,
        "case_count":cases.len(), "cases":cases,"all_passed":all_passed,"timing":timing,
        "scope":"standalone operator only; no model throughput or sanitizer qualification"}),
    )
}

struct Guarded<'a> {
    buffer: Buffer<'a>,
    original: Vec<u8>,
}

impl<'a> Guarded<'a> {
    fn new(ctx: &'a Context, payload: &[u8], poison: u8) -> Result<Self> {
        let mut original = vec![poison; payload.len() + 2 * GUARD];
        original[GUARD..GUARD + payload.len()].copy_from_slice(payload);
        let buffer = Buffer::new(ctx, original.len())?;
        buffer.upload(&original)?;
        Ok(Self { buffer, original })
    }
    fn pointer(&self) -> u64 {
        self.buffer.pointer() + GUARD as u64
    }
    fn read(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; self.original.len()];
        self.buffer.download(&mut bytes)?;
        Ok(bytes)
    }
    fn unchanged(&self) -> Result<bool> {
        Ok(self.read()? == self.original)
    }
    fn outside(&self, bytes: &[u8], active: usize) -> bool {
        bytes[..GUARD] == self.original[..GUARD]
            && bytes[GUARD + active..] == self.original[GUARD + active..]
    }
}

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Planes {
    values: Vec<u16>,
    raw: Vec<f32>,
    intact: bool,
}

fn launch(
    ctx: &Context,
    function: &Function<'_, '_>,
    f: &Fixture,
    ordinary: bool,
    poison: u8,
) -> Result<Planes> {
    candidate::geometry(f.n, f.k, f.tokens)?;
    let mut input = vec![poison; SLOTS * f.k * 2];
    input[..f.tokens * f.k * 2].copy_from_slice(&words(&f.input));
    let input = Guarded::new(ctx, &input, poison)?;
    let weight = Guarded::new(ctx, &f.weight, poison)?;
    let scale = Guarded::new(ctx, &words(&f.scale), poison)?;
    let values = Guarded::new(ctx, &vec![poison; SLOTS * f.n * 2], poison)?;
    let raw = Guarded::new(ctx, &vec![poison; SLOTS * f.n * 4], poison)?;
    let pointers = [
        input.pointer(),
        weight.pointer(),
        scale.pointer(),
        values.pointer(),
        raw.pointer(),
    ];
    let dims = [
        u32::try_from(f.n)?,
        u32::try_from(f.k)?,
        u32::try_from(f.tokens)?,
    ];
    enqueue(
        function,
        if ordinary {
            Kind::Ordinary
        } else {
            Kind::Shared
        },
        pointers,
        dims,
        true,
    )?;
    ctx.synchronize()?;
    let vb = values.read()?;
    let rb = raw.read()?;
    let count = f.tokens * f.n;
    let intact = values.outside(&vb, count * 2)
        && raw.outside(&rb, count * 4)
        && input.unchanged()?
        && weight.unchanged()?
        && scale.unchanged()?;
    Ok(Planes {
        values: vb[GUARD..GUARD + count * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect(),
        raw: rb[GUARD..GUARD + count * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        intact,
    })
}

fn case(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    mut f: Fixture,
    capacity: usize,
    pattern: Pattern,
) -> Result<Value> {
    let mut variants = Vec::new();
    let mut previous: Option<Planes> = None;
    for (reverse, poison) in [(false, 0xff), (true, 0xa5)] {
        if reverse {
            let original = f.input.clone();
            for t in 0..f.tokens {
                f.input[t * f.k..(t + 1) * f.k]
                    .copy_from_slice(&original[(f.tokens - 1 - t) * f.k..(f.tokens - t) * f.k]);
            }
        }
        let control = launch(ctx, functions[0], &f, true, poison)?;
        let actual = launch(ctx, functions[1], &f, false, poison)?;
        let compared = candidate::compare(
            &f,
            (&control.values, &control.raw),
            (&actual.values, &actual.raw),
            previous.as_ref().map(|p| (&p.values[..], &p.raw[..])),
        )?;
        let unwritten = [&control, &actual]
            .into_iter()
            .map(|p| {
                p.values
                    .iter()
                    .filter(|&&v| v == u16::from_le_bytes([poison; 2]))
                    .count()
                    + p.raw
                        .iter()
                        .filter(|v| v.to_bits() == u32::from_le_bytes([poison; 4]))
                        .count()
            })
            .sum::<usize>();
        let passed =
            control.intact && actual.intact && unwritten == 0 && compared["passed"] == true;
        variants.push(json!({"reversed_tokens":reverse,"poison_byte":poison,
            "guards_unused_slots_and_inputs_intact":control.intact && actual.intact,
            "unwritten_words":unwritten,"comparison":compared,"all_passed":passed}));
        previous = Some(actual);
    }
    Ok(
        json!({"n":f.n,"k":f.k,"tokens":f.tokens,"capacity":capacity,
        "pattern":format!("{pattern:?}"),"variants":variants,
        "all_passed":variants.iter().all(|v|v["all_passed"]==true)}),
    )
}

#[derive(Clone, Copy)]
enum Kind {
    Ordinary,
    RowLift,
    Sliced,
    Shared,
}

fn enqueue(
    function: &Function<'_, '_>,
    kind: Kind,
    pointers: [u64; 5],
    dims: [u32; 3],
    excess: bool,
) -> Result<()> {
    let [n, k, tokens] = dims;
    let launches = match kind {
        Kind::Ordinary => tokens,
        Kind::RowLift | Kind::Sliced | Kind::Shared => 1,
    };
    for token in 0..launches {
        let mut ptrs = pointers;
        ptrs[0] += u64::from(token) * u64::from(k) * 2;
        ptrs[3] += u64::from(token) * u64::from(n) * 2;
        ptrs[4] += u64::from(token) * u64::from(n) * 4;
        let mut scalars = dims;
        let (count, y, threads) = match kind {
            Kind::Ordinary => (2, 1, 256),
            Kind::RowLift => (3, tokens, 256),
            Kind::Sliced => (3, 1, 512),
            Kind::Shared => (3, 1, 256),
        };
        let mut args = ptrs
            .iter_mut()
            .map(|p| std::ptr::from_mut(p).cast::<c_void>())
            .chain(
                scalars[..count]
                    .iter_mut()
                    .map(|s| std::ptr::from_mut(s).cast::<c_void>()),
            )
            .collect::<Vec<_>>();
        let extra = u32::from(excess);
        let extra_y = match kind {
            Kind::Shared => extra,
            Kind::Ordinary | Kind::RowLift | Kind::Sliced => 0,
        };
        // SAFETY: Callers retain aligned dense buffers through stream completion.
        // The five pointers and two/three scalars match these published kernel ABIs.
        // Ordinary tolerates excess X; shared explicitly rejects excess Y/Z CTAs.
        unsafe {
            function.launch(
                [n.div_ceil(16) + extra, y + extra_y, 1],
                [threads, 1, 1],
                0,
                &mut args,
            )?;
        }
    }
    Ok(())
}

fn timing(ctx: &Context, module: &Module<'_>) -> Result<Value> {
    let mut cases = Vec::new();
    for (n, k) in [(10240, 5120), (6144, 5120), (5120, 6144), (17408, 5120)] {
        for tokens in 1..=5 {
            cases.push(timed_case(
                ctx,
                module,
                Fixture::new(n, k, tokens, Pattern::RandomFinite),
            )?);
        }
    }
    Ok(json!({"cases":cases,"repetitions_per_event":32,"pairs":7,
        "order":["ordinary-M1-launches","row-lift","sliced-w16","shared"],
        "scope":"standalone projection events only; sliced arithmetic is not canonical"}))
}

fn timed_case(ctx: &Context, module: &Module<'_>, f: Fixture) -> Result<Value> {
    let upload = |bytes: &[u8]| -> Result<Buffer<'_>> {
        let b = Buffer::new(ctx, bytes.len())?;
        b.upload(bytes)?;
        Ok(b)
    };
    let input = upload(&words(&f.input))?;
    let weight = upload(&f.weight)?;
    let scale = upload(&words(&f.scale))?;
    let values = Buffer::new(ctx, f.tokens * f.n * 2)?;
    let raw = Buffer::new(ctx, f.tokens * f.n * 4)?;
    let pointers = [
        input.pointer(),
        weight.pointer(),
        scale.pointer(),
        values.pointer(),
        raw.pointer(),
    ];
    let dims = [
        u32::try_from(f.n)?,
        u32::try_from(f.k)?,
        u32::try_from(f.tokens)?,
    ];
    let functions = [
        module.function(CONTROL)?,
        module.function(ROW_LIFT)?,
        module.function(SLICED)?,
        module.function(candidate::KERNELS[f.tokens - 1])?,
    ];
    let kinds = [Kind::Ordinary, Kind::RowLift, Kind::Sliced, Kind::Shared];
    for i in 0..4 {
        enqueue(&functions[i], kinds[i], pointers, dims, false)?;
    }
    ctx.synchronize()?;
    let start = Event::new(ctx)?;
    let end = Event::new(ctx)?;
    let mut samples = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for pair in 0..7 {
        let order = if pair % 2 == 0 {
            [0, 1, 2, 3]
        } else {
            [3, 2, 1, 0]
        };
        for i in order {
            start.record()?;
            for _ in 0..32 {
                enqueue(&functions[i], kinds[i], pointers, dims, false)?;
            }
            end.record()?;
            end.synchronize()?;
            samples[i].push(f64::from(end.elapsed_since(&start)?) * 1000.0 / 32.0);
        }
    }
    let medians = samples.each_ref().map(|s| {
        let mut sorted = s.clone();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    });
    let resources = functions
        .iter()
        .map(Function::resources)
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"n":f.n,"k":f.k,"tokens":f.tokens,"event_us":samples,
        "median_us":medians,"resources":resources,
        "shared_over_ordinary":medians[3]/medians[0],
        "shared_over_row_lift":medians[3]/medians[1],
        "shared_over_sliced_w16":medians[3]/medians[2]}))
}
