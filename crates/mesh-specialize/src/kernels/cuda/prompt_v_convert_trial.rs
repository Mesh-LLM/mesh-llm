//! A-0 falsifier (`prefill-wave2-20261114`, DESIGN.md section A): the cost of the per-key-block
//! BF16->FP16 V pass in `attention_prompt_bf16_tiled`. The production entry (BF16 V, converted
//! in shared memory every key block) and `attention_prompt_bf16_tiled_vf16` (identical body
//! without the pass, reading host-RNE FP16 V) run on the same Q/K and the same represented V.
//! Outputs must be bit-identical (zero tolerance), which also proves the pass is the only
//! difference. Reported: per-launch medians, their ratio, and the delta per key block step
//! `(t_bf16 - t_vf16) / key_blocks`, where key_blocks sums the 32 query tiles of one head (all
//! 24 heads run concurrently, so this is the launch-level cost of one tile's conversion step). Synthetic operator timing, not model prefill. DESIGN.md
//! decision rule: if the per-launch ratio at past 30,720 does not drop the gap to NInfer's
//! 8,685 us below 1.01, the 32K attention gap is elsewhere and A-3 does not proceed.
use super::{
    driver::{Buffer, Context, Event, Function, Module},
    stream_forward::prompt_attention as production,
};
use crate::{
    attention_v_fp16_reference::bf16_to_fp16,
    entry_reference::round_bf16,
    packages::qwen3_8_27b::attention::{ATTENTION_OUTPUT_WIDTH, KV_CHANNELS},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const ENTRIES: [&str; 2] = [
    "attention_prompt_bf16_tiled",
    "attention_prompt_bf16_tiled_vf16",
];
const ROWS: usize = 2048;
/// The 32K request's first and last chunk pasts, plus two in between (DESIGN.md A1).
const PASTS: [usize; 4] = [0, 2048, 14_336, 30_720];
const WARMUPS: usize = 5;
const TIMED: usize = 50;
/// NInfer `bf16_kv_tiled_mma` per-launch time at chunk 15 (past 30,720), DESIGN.md A1.
const NINFER_US_PAST_30720: f64 = 8685.3;
const KEY_BLOCK: usize = 64;

fn words(count: usize, seed: u32) -> Vec<u16> {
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

fn launch(function: &Function<'_, '_>, pointers: [u64; 4], past: usize) -> Result<()> {
    let [q, k, v, out] = pointers;
    let mut slots = [q, k, v, out, 0];
    let mut dims = [
        u32::try_from(ROWS)?,
        u32::try_from(past)?,
        u32::try_from(past + ROWS)?,
    ];
    let mut scale = 0.0625_f32;
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| std::ptr::from_mut(d).cast()));
    args.push(std::ptr::from_mut(&mut scale).cast());
    // SAFETY: Q covers ROWS x 6144, K/V cover (past + ROWS) x 1024 initialized words, the output
    // is disjoint, the raw plane is null and the shared limit is raised; the caller synchronizes.
    unsafe {
        function.launch(
            production::grid(ROWS)?,
            production::BLOCK,
            production::SHARED_BYTES,
            &mut args,
        )
    }
}

fn median_us(
    ctx: &Context,
    function: &Function<'_, '_>,
    pointers: [u64; 4],
    past: usize,
) -> Result<Value> {
    for _ in 0..WARMUPS {
        launch(function, pointers, past)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = Vec::with_capacity(TIMED);
    for _ in 0..TIMED {
        start.record()?;
        launch(function, pointers, past)?;
        end.record()?;
        end.synchronize()?;
        samples.push(f64::from(end.elapsed_since(&start)?) * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    let median = (samples[TIMED / 2 - 1] + samples[TIMED / 2]) * 0.5;
    Ok(json!({"median_us":median,"p10_us":samples[TIMED / 10],"p90_us":samples[TIMED * 9 / 10]}))
}

/// Key blocks summed over the 32 query tiles of a 2,048-row chunk at `past`.
const fn key_blocks(past: usize) -> usize {
    let mut total = 0;
    let mut tile = 0;
    while tile < ROWS / 64 {
        total += (past + tile * 64 + 63) / KEY_BLOCK + 1;
        tile += 1;
    }
    total
}

fn case(ctx: &Context, functions: &[Function<'_, '_>; 2], past: usize) -> Result<Value> {
    let keys = past + ROWS;
    let q = upload(ctx, &words(ROWS * ATTENTION_OUTPUT_WIDTH, 17))?;
    let k = upload(ctx, &words(keys * KV_CHANNELS, 311))?;
    let v_bf16 = words(keys * KV_CHANNELS, 971);
    let v_fp16: Vec<_> = v_bf16.iter().map(|&w| bf16_to_fp16(w)).collect();
    let v = [upload(ctx, &v_bf16)?, upload(ctx, &v_fp16)?];
    let mut outputs = Vec::new();
    let mut timings = Vec::new();
    for ((function, v), entry) in functions.iter().zip(&v).zip(ENTRIES) {
        let out = Buffer::new(ctx, ROWS * ATTENTION_OUTPUT_WIDTH * 2)?;
        out.upload(&vec![0xff; out.len()])?;
        let pointers = [q.pointer(), k.pointer(), v.pointer(), out.pointer()];
        launch(function, pointers, past)?;
        ctx.synchronize()?;
        let mut bytes = vec![0; out.len()];
        out.download(&mut bytes)?;
        outputs.push(bytes);
        timings.push(
            json!({"entry":entry,"timing":median_us(ctx, function, pointers, past)?,
            "resources":function.resources()?}),
        );
    }
    let mismatches = outputs[0]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(outputs[1].as_chunks::<2>().0)
        .filter(|(a, b)| a != b)
        .count();
    let unwritten = outputs[0]
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|w| **w == [0xff; 2])
        .count();
    let [old, new] = [0, 1].map(|i| {
        timings[i]["timing"]["median_us"]
            .as_f64()
            .unwrap_or(f64::NAN)
    });
    let blocks = key_blocks(past);
    let mut result = json!({"rows":ROWS,"past":past,"capacity":keys,"kernels":timings,
        "bit_mismatch_count":mismatches,"unwritten_words":unwritten,
        "all_passed":mismatches == 0 && unwritten == 0,"vf16_over_bf16":new / old,
        "convert_delta_us":old - new,"key_blocks_per_head":blocks,
        "convert_ns_per_key_block":(old - new) * 1000.0 / blocks as f64});
    if past == 30_720 {
        result["ninfer_us"] = json!(NINFER_US_PAST_30720);
        result["bf16_over_ninfer"] = json!(old / NINFER_US_PAST_30720);
        result["vf16_over_ninfer"] = json!(new / NINFER_US_PAST_30720);
        result["a3_proceeds"] = json!(new / NINFER_US_PAST_30720 < 1.01);
    }
    Ok(result)
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120 GPU"
    );
    let module = Module::load(&ctx, ptx)?;
    let functions = ENTRIES.map(|name| {
        let function = module.function(name)?;
        function.set_max_dynamic_shared(production::SHARED_BYTES)?;
        Ok::<_, anyhow::Error>(function)
    });
    let [a, b] = functions;
    let functions = [a?, b?];
    let mut cases = Vec::new();
    for past in PASTS {
        cases.push(case(&ctx, &functions, past)?);
    }
    Ok(
        json!({"kind":"prompt-v-convert-timing","device":ctx.info(),"warmups":WARMUPS,"timed":TIMED,
        "all_passed":cases.iter().all(|c| c["all_passed"] == true),"cases":cases,
        "v_conversion":"host RNE FP16 (reference/attention_v_fp16.rs) of the identical BF16 V",
        "scope":"synthetic operator timing at 2,048-row chunks; not model prefill"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_blocks_grow_with_past() {
        // 32 query tiles; tile t at past 0 visits t + 1 blocks: 1 + ... + 32.
        assert_eq!(key_blocks(0), 528);
        assert_eq!(key_blocks(30_720), 528 + 32 * 480);
        assert!(
            PASTS
                .windows(2)
                .all(|p| key_blocks(p[0]) < key_blocks(p[1]))
        );
    }
}
