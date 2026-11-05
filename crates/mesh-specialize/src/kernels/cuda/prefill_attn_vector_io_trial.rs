//! Vector-I/O producer against v3 (byte-exact work/output/raw) and the FP64 host oracle.
use super::*;
use crate::kernels::{
    kv_fp8_prompt_mma_v2 as v2, kv_fp8_prompt_mma_v3 as v3, prefill_attn_split_loop as split,
    prefill_attn_vector_io as vio,
    prefill_attn_vector_io_check::{active_exact, identical, poison_intact},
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

fn check_case(
    ctx: &Context,
    kernels: [&Kernels<'_, '_>; 2],
    f: &Fixture,
    timing_key: &str,
) -> Result<Value> {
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
    let mut report = json!({"rows":f.rows,"past":f.past,"selected_splits":chosen,
        "partitions":checks,"append_status_ok":append_ok,
        "all_passed":append_ok&&checks.iter().all(|v|v["all_passed"]==true)});
    report[timing_key] = json!(timings);
    Ok(report)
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
                "v3_vio_ms",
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

/// Split-loop producer against vio, byte-exact, with the FP64 oracle. Rows 127/128/129 and
/// 2048 put CTAs on both sides of the full-row condition; every past exercises fringe tiles.
pub(crate) fn run_split_loop(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "prefill attention split loop requires SM120a"
    );
    let module = Module::load(&ctx, ptx)?;
    let control = producer(&module, vio::KERNEL)?;
    let candidate = producer(&module, split::KERNEL)?;
    let mut resources = Vec::new();
    let mut spill_free = true;
    for (name, function) in [
        (vio::KERNEL, &control.partial),
        (split::KERNEL, &candidate.partial),
    ] {
        let resource = function.resources()?;
        spill_free &= resource.local_bytes == 0;
        resources.push(json!({"kernel":name,"resources":resource}));
    }
    let mut cases = Vec::new();
    for rows in [9, 64, 127, 128, 129, 513, 2048] {
        for past in [0, 2047, 8191, 30719] {
            let fixture = Fixture::new(rows, past);
            let case = check_case(&ctx, [&control, &candidate], &fixture, "vio_split_ms")?;
            cases.push(case);
        }
    }
    Ok(
        json!({"kind":"prefill-attn-split-loop","arithmetic_class":"EXACT vs vio","device":info,
        "env":split::ENV,"control":vio::KERNEL,"candidate":split::KERNEL,
        "all_passed":spill_free&&cases.iter().all(|v|v["all_passed"]==true),"cases":cases,
        "spill_free":spill_free,"resources":resources,"dynamic_shared_bytes":v3::SHARED,
        "reference":"vio byte-exact work/output/raw per split; independent FP64 oracle sampled rows",
        "timing_scope":"synthetic CUDA events, producer plus merge; not model prefill"}),
    )
}

/// Immutable input bytes, including poisoned capacity tails where allocated.
/// Outputs are deliberately excluded: launch_all resets their poison per arm.
fn input_snapshot(b: &Buffers<'_>) -> Result<Vec<Vec<u8>>> {
    [&b.q, &b.input, &b.k, &b.v, &b.ks, &b.vs, &b.status]
        .into_iter()
        .map(download)
        .collect()
}

struct DualCapture {
    planes: [Vec<u8>; 3],
    guards: bool,
    inactive_work: bool,
    null_raw: bool,
    immutable: bool,
}

/// Reset every allocation, including guards, before EVERY dual-specific launch.
fn dual_capture(
    ctx: &Context,
    kernels: &Kernels<'_, '_>,
    b: &Buffers<'_>,
    f: &Fixture,
    splits: usize,
    mode: (u8, bool),
) -> Result<DualCapture> {
    let (poison, raw) = mode;
    let before = input_snapshot(b)?;
    for buffer in [&b.work, &b.output, &b.raw] {
        buffer.upload(&vec![poison; buffer.len()])?;
    }
    kernels.candidate(b, f, splits, raw)?;
    ctx.synchronize()?;
    let mut planes = [download(&b.work)?, download(&b.output)?, download(&b.raw)?];
    let guards = planes
        .iter()
        .all(|p| poison_intact(&p[p.len() - GUARD..], poison));
    for plane in &mut planes {
        plane.truncate(plane.len() - GUARD);
    }
    let active_work = splits * f.rows * 24 * 258 * 4;
    ensure!(
        active_work <= planes[0].len(),
        "active work exceeds allocation"
    );
    let inactive_work = poison_intact(&planes[0][active_work..], poison);
    planes[0].truncate(active_work);
    let null_raw = raw || poison_intact(&planes[2], poison);
    Ok(DualCapture {
        planes,
        guards,
        inactive_work,
        null_raw,
        immutable: input_snapshot(b)? == before,
    })
}

/// Both raw and null-raw modes run twice from distinct initial poison bytes.
/// This verifies writes in each mode, not just equality against another module.
fn dual_host(
    ctx: &Context,
    kernels: &Kernels<'_, '_>,
    b: &Buffers<'_>,
    f: &Fixture,
    splits: usize,
    expected: &[f64],
    poison: u8,
) -> Result<([Vec<u8>; 3], Value)> {
    let first = dual_capture(ctx, kernels, b, f, splits, (poison, true))?;
    let second = dual_capture(ctx, kernels, b, f, splits, (poison ^ 0xff, true))?;
    let null_first = dual_capture(ctx, kernels, b, f, splits, (poison, false))?;
    let null_second = dual_capture(ctx, kernels, b, f, splits, (poison ^ 0xff, false))?;
    let captures = [&first, &second, &null_first, &null_second];
    let guards = captures.iter().all(|c| c.guards);
    let inactive = captures.iter().all(|c| c.inactive_work);
    let immutable = captures.iter().all(|c| c.immutable);
    let write_complete = active_exact(&first.planes, &second.planes)
        && [0, 1].into_iter().all(|i| {
            [&null_first, &null_second]
                .into_iter()
                .all(|c| identical(&first.planes[i], &c.planes[i])["all_passed"] == true)
        });
    let repeat = write_complete && null_first.null_raw && null_second.null_raw;
    let (maximum, mean, finite, worst_row) = errors(&first.planes[2], expected, f);
    let rounded: Vec<_> = first.planes[1]
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|x| f32::from_bits(u32::from(u16::from_le_bytes(*x)) << 16).to_le_bytes())
        .collect();
    let (bf16_maximum, bf16_mean, bf16_finite, bf16_worst_row) = errors(&rounded, expected, f);
    // Exact existing independent FP64 limits, without changing common partition.
    let pass = maximum <= 2e-2
        && mean <= 2e-3
        && finite
        && bf16_maximum <= 2e-2
        && bf16_mean <= 2e-3
        && bf16_finite
        && guards
        && inactive
        && immutable
        && repeat;
    let report = json!({"splits":splits,"max_abs":maximum,"mean_abs":mean,
        "finite":finite,"worst_row":worst_row,"bf16_worst_row":bf16_worst_row,
        "bf16_max_abs":bf16_maximum,"bf16_mean_abs":bf16_mean,
        "guards_intact":guards,"inactive_work_untouched":inactive,
        "inputs_immutable":immutable,"write_complete":write_complete,
        "repeat_and_null_raw":repeat,"all_passed":pass,
        "launches":[{"poison":poison,"raw":true},
            {"poison":poison^0xff,"raw":true},{"poison":poison,"raw":false},
            {"poison":poison^0xff,"raw":false}]});
    Ok((first.planes, report))
}

fn dual_partition(
    ctx: &Context,
    kernels: [&Kernels<'_, '_>; 2],
    b: &Buffers<'_>,
    f: &Fixture,
    splits: usize,
    expected: &[f64],
) -> Result<Value> {
    let before = input_snapshot(b)?;
    let (control, control_host) = dual_host(ctx, kernels[0], b, f, splits, expected, 0xa5)?;
    let control_inputs = input_snapshot(b)? == before;
    let (candidate, candidate_host) = dual_host(ctx, kernels[1], b, f, splits, expected, 0x5a)?;
    let candidate_inputs = input_snapshot(b)? == before;
    let [work, output, raw] = [0, 1, 2].map(|i| identical(&candidate[i], &control[i]));
    let hosts = [&control_host, &candidate_host];
    let guards = hosts.iter().all(|h| h["guards_intact"] == true);
    let inactive = hosts.iter().all(|h| h["inactive_work_untouched"] == true);
    let write_complete = hosts.iter().all(|h| h["write_complete"] == true);
    let immutable =
        control_inputs && candidate_inputs && hosts.iter().all(|h| h["inputs_immutable"] == true);
    let pass = guards
        && inactive
        && write_complete
        && immutable
        && [&work, &output, &raw, &control_host, &candidate_host]
            .iter()
            .all(|v| v["all_passed"] == true);
    Ok(
        json!({"splits":splits,"work":work,"output":output,"raw":raw,
        "control_host_fp64":control_host,"candidate_host_fp64":candidate_host,
        "guards_intact":guards,"inputs_immutable":immutable,
        "inactive_work_untouched":inactive,"write_complete":write_complete,"all_passed":pass}),
    )
}

fn dual_case(ctx: &Context, kernels: [&Kernels<'_, '_>; 2], f: &Fixture) -> Result<Value> {
    let b = Buffers::new(ctx, f)?;
    // Encode once with the frozen append kernel; both arms consume the same bytes.
    kernels[0].append(&b, f)?;
    ctx.synchronize()?;
    let live = (f.rows + f.past) * 4;
    let status = download(&b.status)?;
    let append_ok = status[..live * 4].iter().all(|&x| x == 0);
    let key = decoded(&download(&b.k)?, &download(&b.ks)?, live, true);
    let value = decoded(&download(&b.v)?, &download(&b.vs)?, live, false);
    let expected = reference::oracle(&f.q, &key, &value, f.rows, f.past);
    let chosen = v2::splits(f.rows, f.rows + f.past);
    let mut splits = vec![1, chosen, 8];
    splits.sort_unstable();
    splits.dedup();
    let mut checks = Vec::new();
    for count in splits {
        checks.push(dual_partition(ctx, kernels, &b, f, count, &expected)?);
    }
    Ok(json!({"rows":f.rows,"past":f.past,"selected_splits":chosen,
        "zero_queries":f.q.iter().all(|&v| v == 0),"append_status_ok":append_ok,
        "partitions":checks,"all_passed":append_ok&&checks.iter().all(|v|v["all_passed"]==true)}))
}

fn dual_producer<'m, 'a>(
    module: &'m Module<'a>,
    entry: &str,
    merge: &str,
) -> Result<Kernels<'m, 'a>> {
    let partial = module.function(entry)?;
    partial.set_max_dynamic_shared(v3::SHARED)?;
    Ok(Kernels {
        v2: true,
        partial,
        merge: module.function(merge)?,
        ..Kernels::new(module)?
    })
}

pub(crate) fn run_dual(ptx: &str, control_ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "dual-module check requires SM120a"
    );
    let old_module = Module::load(&ctx, control_ptx)?;
    let new_module = Module::load(&ctx, ptx)?;
    let mut entries = Vec::new();
    for (entry, merge) in [
        (v2::KERNEL, v2::MERGE),
        (v3::KERNEL, v3::MERGE),
        (vio::KERNEL, v3::MERGE),
    ] {
        let control = dual_producer(&old_module, entry, merge)?;
        let candidate = dual_producer(&new_module, entry, merge)?;
        let mut resources = Vec::new();
        let mut spill_free = true;
        for (arm, kernels) in [("frozen_old", &control), ("candidate", &candidate)] {
            for (name, function) in [(entry, &kernels.partial), (merge, &kernels.merge)] {
                let resource = function.resources()?;
                spill_free &= resource.local_bytes == 0;
                resources.push(json!({"module":arm,"kernel":name,"resources":resource}));
            }
        }
        let mut cases = Vec::new();
        for rows in [9, 64, 127, 128, 129, 513, 2048] {
            for past in [0, 2047, 8191, 30719] {
                let mut fixture = Fixture::new(rows, past);
                cases.push(dual_case(&ctx, [&control, &candidate], &fixture)?);
                // Fixture fields are owned and support an explicit all-zero Q case.
                fixture.q.fill(0);
                cases.push(dual_case(&ctx, [&control, &candidate], &fixture)?);
            }
        }
        entries.push(json!({"kernel":entry,"merge":merge,"resources":resources,
            "spill_free":spill_free,"cases":cases,
            "all_passed":spill_free&&cases.iter().all(|v|v["all_passed"]==true)}));
    }
    Ok(json!({"kind":"prefill-attn-dual-module","device":info,
        "arithmetic_class":"EXACT matching entries across frozen/candidate modules",
        "entries":entries,"all_passed":entries.iter().all(|v|v["all_passed"]==true),
        "dynamic_shared_bytes":v3::SHARED,
        "reference":"byte-exact work/output/raw; independent FP64 oracle in both arms",
        "scope":"operator only; no timing or model-performance claim"}))
}
