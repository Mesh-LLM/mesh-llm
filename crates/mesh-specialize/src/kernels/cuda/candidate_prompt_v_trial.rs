//! Matched synthetic operator timing, not model throughput or isolated format attribution.
use super::{
    driver::{Buffer, Context, Event, Function, Module},
    stream_forward::prompt_attention as production,
};
use crate::{
    attention_v_fp16_reference::bf16_to_fp16,
    entry_reference::round_bf16,
    kernels::candidate_checks::PromptVShape,
    packages::qwen3_8_27b::attention::{ATTENTION_OUTPUT_WIDTH, HEAD_WIDTH, KV_CHANNELS},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const ENTRIES: [&str; 2] = ["attention_prompt_bf16_pipelined", "attention_prompt_v_fp16"];
const WARMUPS: usize = 5;
const TIMED: usize = 50;
const ATOL: f32 = 0.000_25;
const RTOL: f32 = 0.01;

fn random_words(count: usize, seed: u32) -> Vec<u16> {
    let table: Vec<_> = (0..=1024_u16)
        .map(|x| round_bf16((f32::from(x) - 512.0) / 512.0))
        .collect();
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let [a, b, _, _] = state.to_le_bytes();
            table[usize::from(u16::from_le_bytes([a, b]) % 1025)]
        })
        .collect()
}

fn upload<'a>(ctx: &'a Context, words: &[u16]) -> Result<Buffer<'a>> {
    let data: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let buffer = Buffer::new(ctx, data.len())?;
    buffer.upload(&data)?;
    Ok(buffer)
}

struct Operands<'a, 'ctx> {
    q: &'a Buffer<'ctx>,
    k: &'a Buffer<'ctx>,
    v: &'a Buffer<'ctx>,
    output: &'a Buffer<'ctx>,
    rows: usize,
    keys: usize,
}

fn launch(function: &Function<'_, '_>, b: &Operands<'_, '_>) -> Result<()> {
    let mut pointers = [
        b.q.pointer(),
        b.k.pointer(),
        b.v.pointer(),
        b.output.pointer(),
        0,
    ];
    let mut dims = [
        u32::try_from(b.rows)?,
        u32::try_from(b.keys - b.rows)?,
        u32::try_from(b.keys)?,
    ];
    let mut scale = 0.0625_f32;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| std::ptr::from_mut(d).cast()));
    args.push(std::ptr::from_mut(&mut scale).cast());
    // SAFETY: Validated rows/keys, same-context aligned allocations with exact package
    // extents, disjoint output, null raw plane, and raised shared limit. The caller
    // synchronizes before readback or releasing any allocation (FFI/lifetime contract).
    unsafe {
        function.launch(
            production::grid(b.rows)?,
            production::BLOCK,
            production::SHARED_BYTES,
            &mut args,
        )
    }
}

fn timing(ctx: &Context, function: &Function<'_, '_>, b: &Operands<'_, '_>) -> Result<Value> {
    for _ in 0..WARMUPS {
        launch(function, b)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = Vec::with_capacity(TIMED);
    for _ in 0..TIMED {
        start.record()?;
        launch(function, b)?;
        end.record()?;
        end.synchronize()?;
        samples.push(f64::from(end.elapsed_since(&start)?) * 1000.0);
    }
    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);
    Ok(
        json!({"samples_us":samples,"median_us":(sorted[24]+sorted[25])*0.5,
        "p10_us":sorted[4]*0.1+sorted[5]*0.9,"p90_us":sorted[44]*0.9+sorted[45]*0.1}),
    )
}

fn compare(a: &[u8], b: &[u8]) -> Value {
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut failures = 0_usize;
    let mut nonfinite = 0_usize;
    for (a, b) in a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0) {
        let a = f32::from_bits(u32::from(u16::from_le_bytes(*a)) << 16);
        let b = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
        let diff = (a - b).abs();
        let denominator = a.abs().max(b.abs()).max(1e-8);
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(diff / denominator);
        if !a.is_finite() || !b.is_finite() {
            nonfinite += 1;
        }
        if !diff.is_finite() || diff > ATOL + RTOL * a.abs().max(b.abs()) {
            failures += 1;
        }
    }
    json!({"max_abs":max_abs,"max_rel":max_rel,"relative_denominator_floor":1e-8,
        "atol":ATOL,"rtol":RTOL,"failures":failures,"nonfinite":nonfinite,
        "elements":a.len()/2,"all_passed":failures == 0 && a.len() == b.len()})
}

fn case(ctx: &Context, module: &Module<'_>, shape: PromptVShape, keys: usize) -> Result<Value> {
    let q = upload(ctx, &random_words(shape.rows * ATTENTION_OUTPUT_WIDTH, 17))?;
    let k = upload(ctx, &random_words(keys * KV_CHANNELS, 311))?;
    let words = random_words(keys * KV_CHANNELS, 971);
    let v_bf16 = upload(ctx, &words)?;
    let converted: Vec<_> = words.iter().map(|&word| bf16_to_fp16(word)).collect();
    let v_fp16 = upload(ctx, &converted)?;
    let mut outputs = Vec::new();
    let mut timings = Vec::new();
    for (entry, v) in ENTRIES.into_iter().zip([&v_bf16, &v_fp16]) {
        let function = module.function(entry)?;
        function.set_max_dynamic_shared(production::SHARED_BYTES)?;
        let output = Buffer::new(ctx, shape.rows * ATTENTION_OUTPUT_WIDTH * 2)?;
        output.upload(&vec![0xff; output.len()])?;
        let operands = Operands {
            q: &q,
            k: &k,
            v,
            output: &output,
            rows: shape.rows,
            keys,
        };
        let times = timing(ctx, &function, &operands)?;
        let mut bytes = vec![0; output.len()];
        output.download(&mut bytes)?;
        outputs.push(bytes);
        timings.push(json!({"entry":entry,"timing":times,"resources":function.resources()?}));
    }
    let errors = compare(&outputs[0], &outputs[1]);
    Ok(
        json!({"rows":shape.rows,"keys":keys,"past":keys-shape.rows,"capacity":keys,
        "kernels":timings,"errors":errors,"all_passed":errors["all_passed"],
        "grid":production::grid(shape.rows)?,"block":production::BLOCK,"shared_bytes":production::SHARED_BYTES}),
    )
}

pub(crate) fn run(ptx: &str, device: i32, shape: PromptVShape) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120 GPU"
    );
    let module = Module::load(&ctx, ptx)?;
    let keys = shape
        .keys
        .map_or_else(|| vec![8192, 32767], |keys| vec![keys]);
    let mut cases = Vec::new();
    for keys in keys {
        cases.push(case(&ctx, &module, shape, keys)?);
    }
    Ok(
        json!({"kind":"candidate-prompt-v-fp16-operator-check","device":ctx.info(),
        "warmups":WARMUPS,"timed":TIMED,"query_heads":ATTENTION_OUTPUT_WIDTH/HEAD_WIDTH,
        "kv_heads":KV_CHANNELS/HEAD_WIDTH,"head_width":HEAD_WIDTH,"raw_output":false,
        "schedules_identical":false,"input_seed":{"q":17,"k":311,"v":971},
        "v_conversion":"host RNE FP16 from identical represented BF16 V",
        "all_passed":cases.iter().all(|c| c["all_passed"] == true),"cases":cases,
        "scope":"synthetic operator timing; V format plus schedule difference; not model prefill or causal attribution"}),
    )
}
