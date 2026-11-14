//! E-3 (`prefill-wave2-20261114`): `attention_prep_qk_fused_v2` against the default
//! `attention_prep_qk_fused` (itself qualified against the control chain by
//! `attn-prep-fused-check`), zero tolerance on every Q, K and gate word, at the model's attention
//! shape (24 Q heads, 4 KV heads, width 256, rotary 64) over prefill row counts, with poisoned
//! guard bands. Timing reports kernel-only medians at 2,048 rows (not model prefill).
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::kernels::attn_prep_fused::{QK_V1, QK_V2, qk_grid};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const Q_HEADS: usize = 24;
const KV_HEADS: usize = 4;
const WIDTH: usize = 256;
const ROTARY: usize = 64;
const EPSILON: f32 = 1.0e-6;
const ROWS: [usize; 7] = [1, 7, 9, 64, 255, 2047, 2048];
const GUARD: usize = 64;
const POISON: u8 = 0xa5;
/// The reference also runs over this poison; a word is unwritten only if it holds the poison
/// in both reference runs (0xa5a5 is a valid BF16 output, about -2.9e-16).
const POISON_ALT: u8 = 0x5a;
const WARMUPS: usize = 5;
const TIMED: usize = 50;

fn words(count: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..count)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let v = (f32::from((state & 2047) as u16) - 1024.0) / 512.0;
            crate::entry_reference::round_bf16(v).to_le_bytes()
        })
        .collect()
}

fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

struct Inputs<'a> {
    q: Buffer<'a>,
    k: Buffer<'a>,
    weights: [Buffer<'a>; 2],
    trig: [Buffer<'a>; 2],
}

impl<'a> Inputs<'a> {
    fn new(ctx: &'a Context, rows: usize) -> Result<Self> {
        Ok(Self {
            q: upload(ctx, &words(rows * 2 * Q_HEADS * WIDTH, 29))?,
            k: upload(ctx, &words(rows * KV_HEADS * WIDTH, 31))?,
            weights: [
                upload(ctx, &words(WIDTH, 37))?,
                upload(ctx, &words(WIDTH, 41))?,
            ],
            trig: [
                upload(ctx, &words(rows * ROTARY / 2, 43))?,
                upload(ctx, &words(rows * ROTARY / 2, 47))?,
            ],
        })
    }
}

/// `[q_out, k_out, gate]` with guard bands.
struct Outputs<'a> {
    buffers: [Buffer<'a>; 3],
    bytes: [usize; 3],
    poison: u8,
}

impl<'a> Outputs<'a> {
    fn new(ctx: &'a Context, rows: usize, poison: u8) -> Result<Self> {
        let bytes = [
            rows * Q_HEADS * WIDTH * 2,
            rows * KV_HEADS * WIDTH * 2,
            rows * Q_HEADS * WIDTH * 2,
        ];
        let make = |n: usize| upload(ctx, &vec![poison; n + 2 * GUARD]);
        Ok(Self {
            buffers: [make(bytes[0])?, make(bytes[1])?, make(bytes[2])?],
            bytes,
            poison,
        })
    }

    fn pointer(&self, index: usize) -> u64 {
        self.buffers[index].pointer() + GUARD as u64
    }

    fn read(&self) -> Result<(Vec<Vec<u8>>, bool)> {
        let mut planes = Vec::new();
        let mut guards = true;
        for (buffer, &n) in self.buffers.iter().zip(&self.bytes) {
            let mut bytes = vec![0; n + 2 * GUARD];
            buffer.download(&mut bytes)?;
            guards &= bytes[..GUARD]
                .iter()
                .chain(&bytes[GUARD + n..])
                .all(|&b| b == self.poison);
            planes.push(bytes[GUARD..GUARD + n].to_vec());
        }
        Ok((planes, guards))
    }
}

fn launch(
    function: &Function<'_, '_>,
    rows: usize,
    inputs: &Inputs<'_>,
    out: &Outputs<'_>,
) -> Result<()> {
    let mut pointers = [
        inputs.q.pointer(),
        inputs.k.pointer(),
        inputs.weights[0].pointer(),
        inputs.weights[1].pointer(),
        inputs.trig[0].pointer(),
        inputs.trig[1].pointer(),
        out.pointer(0),
        out.pointer(1),
        out.pointer(2),
    ];
    let mut dims = [rows, Q_HEADS, KV_HEADS, WIDTH, ROTARY].map(|v| v as u32);
    let mut epsilon = EPSILON;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| std::ptr::from_mut(d).cast()));
    args.push(std::ptr::from_mut(&mut epsilon).cast());
    let ctas = u32::try_from(qk_grid(rows, Q_HEADS, KV_HEADS))?;
    // SAFETY: Inputs cover `rows` rows of the model layout, outputs are disjoint guarded planes,
    // and every buffer outlives the caller's synchronize.
    unsafe { function.launch([ctas, 1, 1], [256, 1, 1], 0, &mut args) }
}

fn case(ctx: &Context, functions: &[Function<'_, '_>; 2], rows: usize) -> Result<Value> {
    let inputs = Inputs::new(ctx, rows)?;
    let mut results = Vec::new();
    // v1, v2, then v1 again over the alternate poison.
    for (function, poison) in [
        (&functions[0], POISON),
        (&functions[1], POISON),
        (&functions[0], POISON_ALT),
    ] {
        let out = Outputs::new(ctx, rows, poison)?;
        launch(function, rows, &inputs, &out)?;
        ctx.synchronize()?;
        results.push(out.read()?);
    }
    let names = ["q_out", "k_out", "gate"];
    let mut planes = Vec::new();
    let guards = results.iter().all(|r| r.1);
    let mut passed = guards;
    for (i, name) in names.iter().enumerate() {
        let (old, new) = (&results[0].0[i], &results[1].0[i]);
        let mismatches = old
            .as_chunks::<2>()
            .0
            .iter()
            .zip(new.as_chunks::<2>().0)
            .filter(|(a, b)| a != b)
            .count();
        let again = &results[2].0[i];
        let (mut unwritten, mut rerun) = (0, 0);
        for (a, b) in old.as_chunks::<2>().0.iter().zip(again.as_chunks::<2>().0) {
            let poisoned = (*a, *b) == ([POISON; 2], [POISON_ALT; 2]);
            unwritten += usize::from(poisoned);
            rerun += usize::from(a != b && !poisoned);
        }
        passed &= mismatches == 0 && unwritten == 0 && rerun == 0;
        planes.push(
            json!({"plane":name,"bit_mismatch_count":mismatches,"reference_unwritten":unwritten,
            "reference_rerun_mismatches":rerun}),
        );
    }
    Ok(
        json!({"rows":rows,"planes":planes,"guards":guards,"poison_bytes":[POISON, POISON_ALT],
        "all_passed":passed}),
    )
}

fn load<'c>(ctx: &'c Context, ptx: &str) -> Result<Module<'c>> {
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    Module::load(ctx, ptx)
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = load(&ctx, ptx)?;
    let functions = [module.function(QK_V1)?, module.function(QK_V2)?];
    let mut cases = Vec::new();
    for rows in ROWS {
        cases.push(case(&ctx, &functions, rows)?);
    }
    let resources = [functions[0].resources()?, functions[1].resources()?];
    let spill_free = resources[1].local_bytes == 0;
    Ok(
        json!({"kind":"attn-prep-qk-v2-exact-check","arithmetic_class":"EXACT",
        "all_passed":spill_free && cases.iter().all(|c| c["all_passed"] == true),
        "shape":{"q_heads":Q_HEADS,"kv_heads":KV_HEADS,"width":WIDTH,"rotary":ROTARY},
        "resources":{"v1":resources[0],"v2":resources[1]},"v2_spill_free":spill_free,
        "cases":cases,"gpu":ctx.info(),
        "reference":"attention_prep_qk_fused (qualified vs the control chain by attn-prep-fused-check)"}),
    )
}

pub(crate) fn timing(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = load(&ctx, ptx)?;
    let rows = 2048;
    let inputs = Inputs::new(&ctx, rows)?;
    let out = Outputs::new(&ctx, rows, POISON)?;
    let mut arms = Vec::new();
    for name in [QK_V1, QK_V2] {
        let function = module.function(name)?;
        for _ in 0..WARMUPS {
            launch(&function, rows, &inputs, &out)?;
        }
        ctx.synchronize()?;
        let (start, end) = (Event::new(&ctx)?, Event::new(&ctx)?);
        let mut samples = Vec::with_capacity(TIMED);
        for _ in 0..TIMED {
            start.record()?;
            launch(&function, rows, &inputs, &out)?;
            end.record()?;
            end.synchronize()?;
            samples.push(f64::from(end.elapsed_since(&start)?) * 1000.0);
        }
        samples.sort_by(f64::total_cmp);
        arms.push(
            json!({"entry":name,"median_us":(samples[TIMED / 2 - 1] + samples[TIMED / 2]) * 0.5,
            "p10_us":samples[TIMED / 10],"p90_us":samples[TIMED * 9 / 10]}),
        );
    }
    let timed = super::timing_verdict::medians_valid(&arms);
    Ok(
        json!({"kind":"attn-prep-qk-v2-timing","rows":rows,"arms":arms,"gpu":ctx.info(),
        "all_passed":timed,"all_passed_scope":super::timing_verdict::SCOPE,
        "ninfer_us":27.7,"ours_trace_us":46.5,
        "scope":"kernel-only CUDA-event time, synthetic operands; not model prefill"}),
    )
}
