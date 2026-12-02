//! Verify v2 operator check: v2 partial + natural merge against the F1b grouped partial +
//! BF16 split-reduce and against host FP64 attention on the dequantized cache. Rows 2 through 5 run
//! v2; rows 1 only prove the F1b decode path is unchanged (the flag never selects it).
use super::{
    Cache, allocate, append_prefix, bytes, download, fixture, launch_shared, partial_reduce,
    reference, words,
};
use crate::kernels::cuda::driver::{Buffer, Context, Module};
use crate::kernels::kv_fp8_verify_v2 as v2;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const GUARD: usize = 256;
const POISON: u8 = 0xa5;
const MAX_ABS: f64 = 2e-2;
const MEAN_ABS: f64 = 2e-3;

/// Outputs of one v2 launch and the integrity of their guard tails.
struct Outcome {
    partial: Vec<u8>,
    bf16: Vec<u16>,
    unrounded: Vec<f32>,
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

fn run_v2(
    ctx: &Context,
    module: &Module<'_>,
    cache: &Cache<'_>,
    q: &[u16],
    shape: (usize, usize, bool, bool),
) -> Result<Outcome> {
    let (rows, past, positional, vector) = shape;
    let slots = v2::slots(cache.capacity, v2::SM_COUNT);
    let workspace_bytes = rows * 24 * slots * 258 * 4;
    let q = allocate(ctx, &bytes(q))?;
    let workspace = poisoned(ctx, workspace_bytes)?;
    let output = poisoned(ctx, rows * 24 * 256 * 2)?;
    let raw = poisoned(ctx, rows * 24 * 256 * 4)?;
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
    args.extend([u64::try_from(rows)?, 24, 4, 256]);
    if !positional {
        args.push(u64::try_from(past)?);
    }
    args.extend([
        u64::try_from(cache.capacity)?,
        u64::try_from(slots)?,
        u64::from(0.0625_f32.to_bits()),
    ]);
    let kernels = if vector {
        *v2::vector_kernels()?
    } else {
        v2::KERNELS
    };
    let partial = module.function(kernels[usize::from(positional)])?;
    partial.set_max_dynamic_shared(v2::shared_bytes())?;
    launch_shared(
        &partial,
        [4, u32::try_from(slots)?, 1],
        v2::THREADS,
        v2::shared_bytes(),
        &args,
    )?;
    let merge_args = [
        workspace.pointer(),
        output.pointer(),
        raw.pointer(),
        u64::try_from(rows)?,
        u64::try_from(slots)?,
    ];
    launch_shared(
        &module.function(v2::MERGE)?,
        [u32::try_from(rows * 24)?, 1, 1],
        256,
        0,
        &merge_args,
    )?;
    ctx.synchronize()?;
    let (bf16, bf16_guard) = split_guard(&output, rows * 24 * 256 * 2)?;
    let (f32_bytes, f32_guard) = split_guard(&raw, rows * 24 * 256 * 4)?;
    let (partial, workspace_guard) = split_guard(&workspace, workspace_bytes)?;
    Ok(Outcome {
        partial,
        bf16: words(&bf16),
        unrounded: f32_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect(),
        guards_intact: bf16_guard && f32_guard && workspace_guard,
    })
}

fn compare(actual: &[u16], expected: &[f64]) -> (f64, f64) {
    reference::errors(
        actual.iter().map(|x| reference::bf16(*x)),
        expected.iter().copied(),
    )
}

fn case(ctx: &Context, module: &Module<'_>, rows: usize, past: usize) -> Result<Value> {
    let live = past + rows;
    let cache = Cache::new(ctx, live + 19)?;
    append_prefix(ctx, module, &cache, past)?;
    let (k, v) = (fixture(live, 311), fixture(live, 971));
    let offset = past * 4 * 256;
    let (k, v) = (
        allocate(ctx, &bytes(&k[offset..]))?,
        allocate(ctx, &bytes(&v[offset..]))?,
    );
    let position = allocate(ctx, &u32::try_from(past)?.to_le_bytes())?;
    cache.append(module, [&k, &v], &position, rows, past, false)?;
    ctx.synchronize()?;
    let (key, value) = (download(&cache.key)?, download(&cache.value)?);
    let (key_scale, value_scale) = (
        words(&download(&cache.key_scale)?),
        words(&download(&cache.value_scale)?),
    );
    let (unrotated, values) = reference::decode_cache(&key, &value, &key_scale, &value_scale, live);
    let q = fixture(rows * 6, 17);
    let expected = reference::attention(&q, &unrotated, &values, rows, past);
    let control = partial_reduce(ctx, module, &cache, &q, (rows, past), false)?;
    let control_error = compare(&control, &expected);
    let mut variants = Vec::new();
    let mut passed = control_error.0 <= MAX_ABS && control_error.1 <= MEAN_ABS;
    if v2::uses(rows) {
        let vector = v2::vector_from_env()?;
        let eager = run_v2(ctx, module, &cache, &q, (rows, past, false, vector))?;
        let graph = run_v2(ctx, module, &cache, &q, (rows, past, true, vector))?;
        if vector {
            let baseline = run_v2(ctx, module, &cache, &q, (rows, past, false, false))?;
            let exact = baseline.guards_intact
                && eager.bf16 == baseline.bf16
                && eager
                    .unrounded
                    .iter()
                    .zip(&baseline.unrounded)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            passed &= exact;
            variants.push(json!({"vector_equals_v2_bits":exact}));
        }
        for (positional, out) in [(false, &eager), (true, &graph)] {
            let host = compare(&out.bf16, &expected);
            let (dmax, dmean) = reference::errors(
                out.bf16.iter().map(|x| reference::bf16(*x)),
                control.iter().map(|x| reference::bf16(*x)),
            );
            let mismatches = out
                .bf16
                .iter()
                .zip(&control)
                .filter(|(a, b)| a != b)
                .count();
            let finite = out.unrounded.iter().all(|x| x.is_finite());
            let ok = host.0 <= MAX_ABS
                && host.1 <= MEAN_ABS
                && dmax <= MAX_ABS
                && dmean <= MEAN_ABS
                && finite
                && out.guards_intact;
            passed &= ok;
            variants.push(
                json!({"positional":positional,"vs_fp64":{"max_abs":host.0,"mean_abs":host.1},
                "vs_f1b":{"max_abs":dmax,"mean_abs":dmean,"bit_mismatches":mismatches},
                "finite":finite,"guards_intact":out.guards_intact,"passed":ok}),
            );
        }
        let identical = eager.partial == graph.partial
            && eager.bf16 == graph.bf16
            && eager
                .unrounded
                .iter()
                .zip(&graph.unrounded)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        passed &= identical;
        variants.push(json!({"eager_equals_position_bits":identical}));
    }
    Ok(
        json!({"rows":rows,"past":past,"f1b_vs_fp64":{"max_abs":control_error.0,"mean_abs":control_error.1},
        "v2":variants,"all_passed":passed}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "verify v2 requires SM120a"
    );
    let ptx = v2::launch_bounds(ptx)?;
    let module = Module::load(&ctx, &ptx)?;
    let mut resources = Vec::new();
    let kernels = v2::selected_kernels()?;
    for name in [kernels[0], kernels[1], v2::MERGE] {
        let r = module.function(name)?.resources()?;
        resources.push(json!({"entry":name,"registers":r.registers,"local_bytes":r.local_bytes,
            "static_shared_bytes":r.static_shared_bytes,"max_threads_per_block":r.max_threads_per_block}));
    }
    let spill_free = resources.iter().all(|r| r["local_bytes"] == 0);
    let registers_ok = resources[..2].iter().all(|r| {
        r["registers"]
            .as_i64()
            .is_some_and(|n| n <= i64::from(v2::MAX_REGISTERS))
    });
    let mut cases = Vec::new();
    for past in [0, 2047, 8191, 32766] {
        for rows in 1..=v2::MAX_ROWS {
            cases.push(case(&ctx, &module, rows, past)?);
        }
    }
    for live in [512, 8192, 32767] {
        cases.push(case(&ctx, &module, 5, live - 5)?);
    }
    let all_passed = spill_free && registers_ok && cases.iter().all(|c| c["all_passed"] == true);
    Ok(json!({"kind":"kv-fp8-verify-v2","class":"CHANGED",
        "vector_selected":v2::vector_from_env()?,
        "reference":"F1b grouped partial + attention_split_reduce_bf16, and host FP64 on the dequantized unrotated cache",
        "tolerance":{"max_abs":MAX_ABS,"mean_abs":MEAN_ABS},
        "resources":resources,"spill_free":spill_free,"registers_within_budget":registers_ok,
        "cases":cases,"all_passed":all_passed}))
}
