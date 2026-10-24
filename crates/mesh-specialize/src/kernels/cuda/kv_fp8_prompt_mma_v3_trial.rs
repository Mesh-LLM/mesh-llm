//! V3 against v1, v2, and the independent sampled host FP64 oracle.
use super::*;
use crate::kernels::{
    kv_fp8_prompt_mma_v2 as v2, kv_fp8_prompt_mma_v3 as v3, kv_fp8_prompt_mma_v3_check::comparison,
};

fn output(b: &Buffers<'_>) -> Result<([Vec<f32>; 2], bool)> {
    let (raw, rg) = guarded(&b.raw)?;
    let (bits, bg) = guarded(&b.output)?;
    let raw = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect();
    let rounded = bits
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| f32::from_bits(u32::from(u16::from_le_bytes(*x)) << 16))
        .collect();
    Ok(([raw, rounded], rg && bg))
}

fn compare(
    ctx: &Context,
    kernels: [&Kernels<'_, '_>; 2],
    b: &Buffers<'_>,
    f: &Fixture,
    splits: [usize; 2],
) -> Result<Value> {
    // Re-poison before each launch: a preceding control must not hide missed writes.
    b.output.upload(&vec![0xa5; b.output.len()])?;
    b.raw.upload(&vec![0xa5; b.raw.len()])?;
    kernels[0].candidate(b, f, splits[0], true)?;
    ctx.synchronize()?;
    let (control, cg) = output(b)?;
    b.output.upload(&vec![0xa5; b.output.len()])?;
    b.raw.upload(&vec![0xa5; b.raw.len()])?;
    kernels[1].candidate(b, f, splits[1], true)?;
    ctx.synchronize()?;
    let (candidate, ng) = output(b)?;
    let raw = comparison(&candidate[0], &control[0]);
    let bf16 = comparison(&candidate[1], &control[1]);
    Ok(
        json!({"control_splits":splits[0],"v3_splits":splits[1],"raw":raw,"bf16":bf16,
        "guards_intact":cg&&ng,"all_passed":cg&&ng&&raw["all_passed"]==true&&bf16["all_passed"]==true}),
    )
}

fn check_case(ctx: &Context, kernels: [&Kernels<'_, '_>; 3], f: &Fixture) -> Result<Value> {
    let b = Buffers::new(ctx, f)?;
    kernels[0].append(&b, f)?;
    ctx.synchronize()?;
    let live = (f.rows + f.past) * 4;
    let append_ok = download(&b.status)?[..live * 4].iter().all(|&x| x == 0);
    let key = decoded(&download(&b.k)?, &download(&b.ks)?, live, true);
    let value = decoded(&download(&b.v)?, &download(&b.vs)?, live, false);
    let expected = reference::oracle(&f.q, &key, &value, f.rows, f.past);
    let chosen = v2::splits(f.rows, f.rows + f.past);
    let old = plan::splits(f.rows, f.rows + f.past);
    let mut partitions = vec![1, chosen, old, 8];
    partitions.sort_unstable();
    partitions.dedup();
    let mut checks = Vec::new();
    for splits in partitions {
        b.work.upload(&vec![0xa5; b.work.len()])?;
        b.output.upload(&vec![0xa5; b.output.len()])?;
        b.raw.upload(&vec![0xa5; b.raw.len()])?;
        let host = partition(ctx, kernels[2], &b, f, splits, &expected)?;
        let v1 = compare(ctx, [kernels[0], kernels[2]], &b, f, [splits; 2])?;
        let v2 = compare(ctx, [kernels[1], kernels[2]], &b, f, [splits; 2])?;
        checks.push(json!({"splits":splits,"host_fp64":host,"v1":v1,"v2":v2,
            "all_passed":host["all_passed"]==true&&v1["all_passed"]==true&&v2["all_passed"]==true}));
    }
    let schedules = compare(ctx, [kernels[0], kernels[2]], &b, f, [old, chosen])?;
    let mut timings = Vec::new();
    for (kernel, splits) in kernels.into_iter().zip([old, chosen, chosen]) {
        timings.push(timed(ctx, || kernel.candidate(&b, f, splits, false))?);
    }
    let mut guards = true;
    for buffer in [&b.k, &b.ks, &b.status, &b.work, &b.output, &b.raw] {
        guards &= guarded(buffer)?.1;
    }
    Ok(
        json!({"rows":f.rows,"past":f.past,"oracle_query_rows":reference::rows(f.rows),
        "partitions":checks,"selected_schedules":schedules,"append_status_ok":append_ok,
        "guards_intact":guards,"v1_v2_v3_ms":timings,
        "all_passed":append_ok&&guards&&schedules["all_passed"]==true&&checks.iter().all(|v|v["all_passed"]==true)}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "FP8 prompt MMA v3 requires SM120a"
    );
    let module = Module::load(&ctx, ptx)?;
    let control = Kernels::new(&module)?;
    let partial = module.function(v2::KERNEL)?;
    partial.set_max_dynamic_shared(v2::SHARED)?;
    let second = Kernels {
        v2: true,
        partial,
        merge: module.function(v2::MERGE)?,
        ..Kernels::new(&module)?
    };
    let partial = module.function(v3::KERNEL)?;
    partial.set_max_dynamic_shared(v3::SHARED)?;
    let candidate = Kernels {
        v2: true,
        partial,
        merge: module.function(v3::MERGE)?,
        ..Kernels::new(&module)?
    };
    let mut resources = Vec::new();
    let mut spill_free = true;
    for (name, function) in [
        (plan::KERNEL, &control.partial),
        (plan::MERGE, &control.merge),
        (v2::KERNEL, &second.partial),
        (v2::MERGE, &second.merge),
        (v3::KERNEL, &candidate.partial),
        (v3::MERGE, &candidate.merge),
        (plan::APPEND, &candidate.append),
    ] {
        let resource = function.resources()?;
        if name == v3::KERNEL || name == v3::MERGE {
            spill_free &= resource.local_bytes == 0;
        }
        resources.push(json!({"kernel":name,"resources":resource}));
    }
    let mut cases = Vec::new();
    for rows in [9, 64, 2048] {
        for past in [0, 2047, 8191, 30719] {
            cases.push(check_case(
                &ctx,
                [&control, &second, &candidate],
                &Fixture::new(rows, past),
            )?);
        }
    }
    Ok(
        json!({"kind":"kv-fp8-prompt-mma-v3","arithmetic_class":"CHANGED","device":info,
        "all_passed":spill_free&&cases.iter().all(|v|v["all_passed"]==true),"cases":cases,
        "spill_free":spill_free,"spill_gate":[v3::KERNEL,v3::MERGE],"resources":resources,"dynamic_shared_bytes":v3::SHARED,
        "reference":"v1/v2 all outputs, independent FP64 inverse-H256 dequantized cache oracle sampled rows",
        "limits":{"max_abs":2e-2,"mean_abs":2e-3},
        "timing_scope":"synthetic CUDA events, producer plus merge; not model prefill"}),
    )
}
