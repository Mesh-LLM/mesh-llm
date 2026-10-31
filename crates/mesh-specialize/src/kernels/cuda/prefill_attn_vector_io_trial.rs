//! Vector-I/O producer against v3 (byte-exact work/output/raw) and the FP64 host oracle.
use super::*;
use crate::kernels::{
    kv_fp8_prompt_mma_v2 as v2, kv_fp8_prompt_mma_v3 as v3, prefill_attn_vector_io as vio,
    prefill_attn_vector_io_check::identical,
};

/// Run one kernel from identical poison and return (work, output, raw, guards).
fn launch_all(
    ctx: &Context,
    kernels: &Kernels<'_, '_>,
    b: &Buffers<'_>,
    f: &Fixture,
    splits: usize,
) -> Result<([Vec<u8>; 3], bool)> {
    for buffer in [&b.work, &b.output, &b.raw] {
        buffer.upload(&vec![0xa5; buffer.len()])?;
    }
    kernels.candidate(b, f, splits, true)?;
    ctx.synchronize()?;
    let (work, wg) = guarded(&b.work)?;
    let (output, og) = guarded(&b.output)?;
    let (raw, rg) = guarded(&b.raw)?;
    Ok(([work, output, raw], wg && og && rg))
}

fn check_case(ctx: &Context, kernels: [&Kernels<'_, '_>; 2], f: &Fixture) -> Result<Value> {
    let b = Buffers::new(ctx, f)?;
    kernels[0].append(&b, f)?;
    ctx.synchronize()?;
    let live = (f.rows + f.past) * 4;
    let append_ok = download(&b.status)?[..live * 4].iter().all(|&x| x == 0);
    let key = decoded(&download(&b.k)?, &download(&b.ks)?, live, true);
    let value = decoded(&download(&b.v)?, &download(&b.vs)?, live, false);
    let expected = reference::oracle(&f.q, &key, &value, f.rows, f.past);
    let chosen = v2::splits(f.rows, f.rows + f.past);
    let mut partitions = vec![1, chosen, 8];
    partitions.sort_unstable();
    partitions.dedup();
    let mut checks = Vec::new();
    for splits in partitions {
        let (control, cg) = launch_all(ctx, kernels[0], &b, f, splits)?;
        let (candidate, ng) = launch_all(ctx, kernels[1], &b, f, splits)?;
        let [work, output, raw] = [0, 1, 2].map(|i| identical(&candidate[i], &control[i]));
        let host = partition(ctx, kernels[1], &b, f, splits, &expected)?;
        let pass = cg
            && ng
            && [&work, &output, &raw, &host]
                .iter()
                .all(|v| v["all_passed"] == true);
        checks.push(
            json!({"splits":splits,"work":work,"output":output,"raw":raw,
            "host_fp64":host,"guards_intact":cg&&ng,"all_passed":pass}),
        );
    }
    let timings = [
        timed(ctx, || kernels[0].candidate(&b, f, chosen, false))?,
        timed(ctx, || kernels[1].candidate(&b, f, chosen, false))?,
    ];
    Ok(
        json!({"rows":f.rows,"past":f.past,"selected_splits":chosen,"partitions":checks,
        "append_status_ok":append_ok,"v3_vio_ms":timings,
        "all_passed":append_ok&&checks.iter().all(|v|v["all_passed"]==true)}),
    )
}

fn producer<'m, 'a>(module: &'m Module<'a>, entry: &str) -> Result<Kernels<'m, 'a>> {
    let partial = module.function(entry)?;
    partial.set_max_dynamic_shared(v3::SHARED)?;
    Ok(Kernels {
        v2: true,
        partial,
        merge: module.function(v3::MERGE)?,
        ..Kernels::new(module)?
    })
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "prefill attention vector I/O requires SM120a"
    );
    let module = Module::load(&ctx, ptx)?;
    let control = producer(&module, v3::KERNEL)?;
    let candidate = producer(&module, vio::KERNEL)?;
    let mut resources = Vec::new();
    let mut spill_free = true;
    for (name, function) in [
        (v3::KERNEL, &control.partial),
        (vio::KERNEL, &candidate.partial),
    ] {
        let resource = function.resources()?;
        spill_free &= resource.local_bytes == 0;
        resources.push(json!({"kernel":name,"resources":resource}));
    }
    let mut cases = Vec::new();
    for rows in [9, 64, 513, 2048] {
        for past in [0, 2047, 8191, 30719] {
            cases.push(check_case(
                &ctx,
                [&control, &candidate],
                &Fixture::new(rows, past),
            )?);
        }
    }
    Ok(
        json!({"kind":"prefill-attn-vector-io","arithmetic_class":"EXACT vs v3","device":info,
        "env":vio::ENV,"control":v3::KERNEL,"candidate":vio::KERNEL,
        "all_passed":spill_free&&cases.iter().all(|v|v["all_passed"]==true),"cases":cases,
        "spill_free":spill_free,"resources":resources,"dynamic_shared_bytes":v3::SHARED,
        "reference":"v3 byte-exact work/output/raw per split; independent FP64 oracle sampled rows",
        "timing_scope":"synthetic CUDA events, producer plus merge; not model prefill"}),
    )
}
