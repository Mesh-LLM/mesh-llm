//! `prefill-wave2-20261114` FP8 section: the FP8 grouped partials (`fp8_kv_grouped_mma_kernel` /
//! `_decode`, rows 1..=5; the MTP draft layer and FP8 M=1 decode) now merge through
//! `MESH_SPECIALIZE_ATTENTION_REDUCE` (default `attention_split_reduce_bf16_v2`). This check
//! merges the same real FP8 workspace with v1 and v2 and requires every BF16 and FP32 output word
//! to be equal (zero tolerance); host FP64 attention on the dequantized cache is the third way.
use super::{
    Cache, allocate, append_prefix, bytes, download, fixture, launch, launch_shared, reference,
    words,
};
use crate::kernels::candidate_checks::attention_split_reduce::{V1, V2};
use crate::kernels::cuda::driver::{Context, Module};
use crate::kernels::kv_dtype::grouped;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const SLOTS: usize = 85;
const POISON: u8 = 0xa5;
const POISON_ALT: u8 = 0x5a;
const PASTS: [usize; 5] = [0, 31, 2047, 8191, 32_767];

fn case(ctx: &Context, module: &Module<'_>, rows: usize, past: usize) -> Result<Value> {
    let live = past + rows;
    let cache = Cache::new(ctx, live + 19)?;
    append_prefix(ctx, module, &cache, past)?;
    let offset = past * 4 * 256;
    let k = allocate(ctx, &bytes(&fixture(live, 311)[offset..]))?;
    let v = allocate(ctx, &bytes(&fixture(live, 971)[offset..]))?;
    let position = allocate(ctx, &u32::try_from(past)?.to_le_bytes())?;
    cache.append(module, [&k, &v], &position, rows, past, false)?;
    ctx.synchronize()?;
    let q = fixture(rows * 6, 17);
    let q_buffer = allocate(ctx, &bytes(&q))?;
    let workspace = allocate(ctx, &vec![0xa5; rows * 24 * SLOTS * 258 * 4])?;
    let mut args = vec![
        q_buffer.pointer(),
        cache.key.pointer(),
        cache.value.pointer(),
        cache.key_scale.pointer(),
        cache.value_scale.pointer(),
        workspace.pointer(),
        u64::try_from(rows)?,
        24,
        4,
        256,
        u64::try_from(past)?,
        u64::try_from(cache.capacity)?,
        u64::try_from(SLOTS)?,
        u64::from(0.0625_f32.to_bits()),
    ];
    let function = module.function(grouped::KERNELS[grouped::kernel_index(rows, false)])?;
    let shared = grouped::shared_bytes(rows);
    function.set_max_dynamic_shared(shared)?;
    launch_shared(
        &function,
        [4, u32::try_from(SLOTS)?, 1],
        grouped::THREADS,
        shared,
        &args,
    )?;
    args.clear();
    let mut merged = Vec::new();
    // v1, v2, then v1 again over the alternate poison: a word is unwritten only if it holds
    // the poison in both v1 runs (0xa5a5 is a valid BF16 output).
    for (name, poison) in [(V1, POISON), (V2, POISON), (V1, POISON_ALT)] {
        let output = allocate(ctx, &vec![poison; rows * 24 * 256 * 2])?;
        let raw = allocate(ctx, &vec![poison; rows * 24 * 256 * 4])?;
        launch(
            &module.function(name)?,
            [u32::try_from(rows * 24)?, 1, 1],
            256,
            &[
                workspace.pointer(),
                output.pointer(),
                raw.pointer(),
                u64::try_from(rows)?,
                u64::try_from(SLOTS)?,
            ],
        )?;
        ctx.synchronize()?;
        merged.push((download(&output)?, download(&raw)?));
    }
    let count = |a: &[u8], b: &[u8], width: usize| {
        a.chunks_exact(width)
            .zip(b.chunks_exact(width))
            .filter(|(x, y)| x != y)
            .count()
    };
    let bf16_mismatches = count(&merged[0].0, &merged[1].0, 2);
    let raw_mismatches = count(&merged[0].1, &merged[1].1, 4);
    let unwritten = merged[0]
        .0
        .as_chunks::<2>()
        .0
        .iter()
        .zip(merged[2].0.as_chunks::<2>().0)
        .filter(|(a, b)| (**a, **b) == ([POISON; 2], [POISON_ALT; 2]))
        .count();
    let rerun_mismatches =
        count(&merged[0].0, &merged[2].0, 2) - unwritten + count(&merged[0].1, &merged[2].1, 4);
    let (key, value) = (download(&cache.key)?, download(&cache.value)?);
    let (key_scale, value_scale) = (
        words(&download(&cache.key_scale)?),
        words(&download(&cache.value_scale)?),
    );
    let (unrotated, values) = reference::decode_cache(&key, &value, &key_scale, &value_scale, live);
    let expected = reference::attention(&q, &unrotated, &values, rows, past);
    let host = reference::errors(
        words(&merged[1].0).iter().map(|x| reference::bf16(*x)),
        expected.iter().copied(),
    );
    let passed = bf16_mismatches == 0
        && raw_mismatches == 0
        && unwritten == 0
        && rerun_mismatches == 0
        && host.0 <= 2e-2
        && host.1 <= 2e-3;
    Ok(
        json!({"rows":rows,"past":past,"slots":SLOTS,"bf16_bit_mismatch_count":bf16_mismatches,
        "raw_bit_mismatch_count":raw_mismatches,"unwritten_words":unwritten,"v1_rerun_mismatches":rerun_mismatches,
        "v2_vs_fp64":{"max_abs":host.0,"mean_abs":host.1},"all_passed":passed}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120a"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut cases = Vec::new();
    for past in PASTS {
        for rows in 1..=5 {
            cases.push(case(&ctx, &module, rows, past)?);
        }
    }
    Ok(
        json!({"kind":"fp8-grouped-reduce-v2-exact-check","arithmetic_class":"EXACT",
        "control":V1,"candidate":V2,"partial":"fp8_kv_grouped_mma_kernel / _decode (real FP8 cache)",
        "all_passed":cases.iter().all(|c| c["all_passed"] == true),"cases":cases,"gpu":ctx.info()}),
    )
}
