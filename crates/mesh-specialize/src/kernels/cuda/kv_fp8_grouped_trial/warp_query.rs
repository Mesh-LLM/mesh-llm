//! Warp-query decode partial (`MESH_SPECIALIZE_MTP_FP8_WARP_QUERY`) operator check. The existing
//! `fp8_kv_grouped_mma_decode[_position]` partial is the bitwise control and host FP64 attention
//! on the dequantized cache the independent oracle; no device output certifies itself.
use super::{
    Cache, allocate, append_prefix, bytes, download, fixture, launch, launch_shared, reference,
    words,
};
use crate::kernels::cuda::driver::{Buffer, Context, Module};
use crate::kernels::kv_dtype::{grouped, grouped_warp};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const SLOTS: usize = 85;
const GUARD: usize = 256;
const POISON: u8 = 0xa5;
const MAX_ABS: f64 = 2e-2;
const MEAN_ABS: f64 = 2e-3;
const PARTIAL_BYTES: usize = 24 * SLOTS * 258 * 4;

/// Complete FP32 partial workspace, BF16 and FP32 reduce outputs, and guard-tail integrity.
struct Outcome {
    partial: Vec<u8>,
    bf16: Vec<u16>,
    raw: Vec<u8>,
    guards_intact: bool,
}

fn poisoned<'ctx>(ctx: &'ctx Context, length: usize) -> Result<Buffer<'ctx>> {
    allocate(ctx, &vec![POISON; length + GUARD])
}

fn split_guard(buffer: &Buffer<'_>, length: usize) -> Result<(Vec<u8>, bool)> {
    let mut data = download(buffer)?;
    let tail = data.split_off(length);
    Ok((data, tail.iter().all(|&byte| byte == POISON)))
}

/// One single-row partial through `entry`, then the unchanged BF16 split reduce.
fn run_entry(
    ctx: &Context,
    module: &Module<'_>,
    cache: &Cache<'_>,
    q: &[u16],
    (past, entry, positional): (usize, &str, bool),
) -> Result<Outcome> {
    let q = allocate(ctx, &bytes(q))?;
    let workspace = poisoned(ctx, PARTIAL_BYTES)?;
    let output = poisoned(ctx, 24 * 256 * 2)?;
    let raw = poisoned(ctx, 24 * 256 * 4)?;
    let position = allocate(ctx, &u32::try_from(past)?.to_le_bytes())?;
    let mut args = vec![
        q.pointer(),
        cache.key.pointer(),
        cache.value.pointer(),
        cache.key_scale.pointer(),
        cache.value_scale.pointer(),
        workspace.pointer(),
    ];
    if positional {
        args.push(position.pointer());
    }
    args.extend([1, 24, 4, 256]);
    if !positional {
        args.push(u64::try_from(past)?);
    }
    args.extend([
        u64::try_from(cache.capacity)?,
        u64::try_from(SLOTS)?,
        u64::from(0.0625_f32.to_bits()),
    ]);
    let function = module.function(entry)?;
    let shared = grouped::shared_bytes(1);
    function.set_max_dynamic_shared(shared)?;
    let grid = [4, u32::try_from(SLOTS)?, 1];
    launch_shared(&function, grid, grouped::THREADS, shared, &args)?;
    let reduce = [
        workspace.pointer(),
        output.pointer(),
        raw.pointer(),
        1,
        u64::try_from(SLOTS)?,
    ];
    launch(
        &module.function("attention_split_reduce_bf16")?,
        [24, 1, 1],
        256,
        &reduce,
    )?;
    ctx.synchronize()?;
    let (partial, partial_guard) = split_guard(&workspace, PARTIAL_BYTES)?;
    let (bf16, bf16_guard) = split_guard(&output, 24 * 256 * 2)?;
    let (raw, raw_guard) = split_guard(&raw, 24 * 256 * 4)?;
    Ok(Outcome {
        partial,
        bf16: words(&bf16),
        raw,
        guards_intact: partial_guard && bf16_guard && raw_guard,
    })
}

fn case(ctx: &Context, module: &Module<'_>, past: usize) -> Result<Value> {
    let live = past + 1;
    let cache = Cache::new(ctx, live + 19)?;
    append_prefix(ctx, module, &cache, past)?;
    let offset = past * 4 * 256;
    let k = allocate(ctx, &bytes(&fixture(live, 311)[offset..]))?;
    let v = allocate(ctx, &bytes(&fixture(live, 971)[offset..]))?;
    let position = allocate(ctx, &u32::try_from(past)?.to_le_bytes())?;
    cache.append(module, [&k, &v], &position, 1, past, false)?;
    ctx.synchronize()?;
    let (key, value) = (download(&cache.key)?, download(&cache.value)?);
    let (key_scale, value_scale) = (
        words(&download(&cache.key_scale)?),
        words(&download(&cache.value_scale)?),
    );
    let (unrotated, values) = reference::decode_cache(&key, &value, &key_scale, &value_scale, live);
    let q = fixture(6, 17);
    let expected = reference::attention(&q, &unrotated, &values, 1, past);
    let mut variants = Vec::new();
    let mut passed = true;
    for positional in [false, true] {
        let existing = grouped::KERNELS[grouped::kernel_index(1, positional)];
        let warp_entry = grouped_warp::KERNELS[usize::from(positional)];
        let control = run_entry(ctx, module, &cache, &q, (past, existing, positional))?;
        let warp = run_entry(ctx, module, &cache, &q, (past, warp_entry, positional))?;
        let repeat = run_entry(ctx, module, &cache, &q, (past, warp_entry, positional))?;
        let mismatched_words = warp
            .partial
            .as_chunks::<4>()
            .0
            .iter()
            .zip(control.partial.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        let exact = mismatched_words == 0 && warp.bf16 == control.bf16 && warp.raw == control.raw;
        let repeatable = repeat.partial == warp.partial && repeat.bf16 == warp.bf16;
        let host = reference::errors(
            warp.bf16.iter().map(|x| reference::bf16(*x)),
            expected.iter().copied(),
        );
        let guards = control.guards_intact && warp.guards_intact && repeat.guards_intact;
        let ok = exact && repeatable && guards && host.0 <= MAX_ABS && host.1 <= MEAN_ABS;
        passed &= ok;
        variants.push(
            json!({"positional":positional,"control":existing,"candidate":warp_entry,
            "partial_word_mismatches":mismatched_words,"bitwise_equal":exact,
            "repeat_equal":repeatable,"guards_intact":guards,
            "vs_fp64":{"max_abs":host.0,"mean_abs":host.1},"passed":ok}),
        );
    }
    Ok(json!({"rows":1,"past":past,"variants":variants,"all_passed":passed}))
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "warp-query check requires SM120a"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut resources = Vec::new();
    let names = grouped_warp::KERNELS
        .into_iter()
        .chain([grouped::KERNELS[2], grouped::KERNELS[3]]);
    for name in names {
        let r = module.function(name)?.resources()?;
        resources.push(
            json!({"entry":name,"registers":r.registers,"local_bytes":r.local_bytes,
            "max_threads_per_block":r.max_threads_per_block}),
        );
    }
    // Only the candidate entries are gated; the existing decode entries are reported as found.
    let spill_free = resources[..2].iter().all(|r| r["local_bytes"] == 0);
    let mut cases = Vec::new();
    for past in [0, 31, 2047, 8191, 8192, 32767] {
        cases.push(case(&ctx, &module, past)?);
    }
    let all_passed = spill_free && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"mtp-fp8-warp-query","class":"EXACT","env":grouped_warp::ENV,
        "control":"fp8_kv_grouped_mma_decode[_position] + attention_split_reduce_bf16, bitwise",
        "reference":"host FP64 on the dequantized unrotated cache; unquantized BF16 query",
        "tolerance":{"max_abs":MAX_ABS,"mean_abs":MEAN_ABS},"resources":resources,
        "candidate_spill_free":spill_free,"cases":cases,"all_passed":all_passed}),
    )
}
