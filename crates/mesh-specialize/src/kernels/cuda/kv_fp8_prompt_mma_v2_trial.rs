//! V2 comparison over the complete output, plus the independently sampled FP64 oracle.
use super::*;
use crate::kernels::kv_fp8_prompt_mma_v2 as v2;

fn comparison(actual: &[u8], expected: &[u8], bf16: bool, strict: bool) -> Value {
    let decode = |bytes: &[u8]| {
        if bf16 {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|x| f32::from_bits(u32::from(u16::from_le_bytes(*x)) << 16))
                .collect::<Vec<_>>()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x))
                .collect::<Vec<_>>()
        }
    };
    let (actual, expected) = (decode(actual), decode(expected));
    let (mut maximum, mut sum, mut finite) = (0.0_f64, 0.0, true);
    for (&a, &b) in actual.iter().zip(&expected) {
        let error = (f64::from(a) - f64::from(b)).abs();
        finite &= a.is_finite() && b.is_finite();
        maximum = maximum.max(error);
        sum += error;
    }
    let mean = sum / actual.len() as f64;
    let (max_limit, mean_limit) = if strict && !bf16 {
        (1e-6, 1e-7)
    } else {
        (2e-2, 2e-3)
    };
    json!({"max_abs":maximum,"mean_abs":mean,"finite":finite,
        "max_limit":max_limit,"mean_limit":mean_limit,
        "bit_equal":actual.iter().zip(&expected).all(|(a,b)|a.to_bits()==b.to_bits()),
        "all_passed":!actual.is_empty() && actual.len()==expected.len() && finite && maximum<=max_limit && mean<=mean_limit})
}

fn compare_partition(
    ctx: &Context,
    kernels: [&Kernels<'_, '_>; 2],
    b: &Buffers<'_>,
    f: &Fixture,
    splits: usize,
    expected: &[f64],
) -> Result<Value> {
    let host = partition(ctx, kernels[1], b, f, splits, expected)?;
    kernels[0].candidate(b, f, splits, true)?;
    ctx.synchronize()?;
    let control_raw = guarded(&b.raw)?;
    let control_bf16 = guarded(&b.output)?;
    kernels[1].candidate(b, f, splits, true)?;
    ctx.synchronize()?;
    let candidate_raw = guarded(&b.raw)?;
    let candidate_bf16 = guarded(&b.output)?;
    let raw = comparison(&candidate_raw.0, &control_raw.0, false, true);
    let bf16 = comparison(&candidate_bf16.0, &control_bf16.0, true, true);
    let guards = control_raw.1 && control_bf16.1 && candidate_raw.1 && candidate_bf16.1;
    Ok(
        json!({"splits":splits,"host_reference":host,"v1_raw":raw,"v1_bf16":bf16,
        "guards_intact":guards,"all_passed":guards && host["all_passed"]==true && raw["all_passed"]==true && bf16["all_passed"]==true}),
    )
}

fn selected_schedules(
    ctx: &Context,
    kernels: [&Kernels<'_, '_>; 2],
    b: &Buffers<'_>,
    f: &Fixture,
) -> Result<Value> {
    let selected = [
        plan::splits(f.rows, f.rows + f.past),
        v2::splits(f.rows, f.rows + f.past),
    ];
    kernels[0].candidate(b, f, selected[0], true)?;
    ctx.synchronize()?;
    let control_raw = guarded(&b.raw)?;
    let control_bf16 = guarded(&b.output)?;
    kernels[1].candidate(b, f, selected[1], true)?;
    ctx.synchronize()?;
    let candidate_raw = guarded(&b.raw)?;
    let candidate_bf16 = guarded(&b.output)?;
    let raw = comparison(&candidate_raw.0, &control_raw.0, false, false);
    let bf16 = comparison(&candidate_bf16.0, &control_bf16.0, true, false);
    let guards = control_raw.1 && control_bf16.1 && candidate_raw.1 && candidate_bf16.1;
    Ok(
        json!({"v1_splits":selected[0],"v2_splits":selected[1],"raw":raw,"bf16":bf16,
        "all_passed":guards && raw["all_passed"]==true && bf16["all_passed"]==true}),
    )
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
    let mut partitions = vec![1, chosen, plan::splits(f.rows, f.rows + f.past), 8];
    partitions.sort_unstable();
    partitions.dedup();
    let mut checks = Vec::new();
    for splits in partitions {
        checks.push(compare_partition(ctx, kernels, &b, f, splits, &expected)?);
    }
    let schedules = selected_schedules(ctx, kernels, &b, f)?;
    let v1_ms = timed(ctx, || {
        kernels[0].candidate(&b, f, plan::splits(f.rows, f.rows + f.past), false)
    })?;
    let v2_ms = timed(ctx, || kernels[1].candidate(&b, f, chosen, false))?;
    let mut guards = true;
    for buffer in [&b.k, &b.ks, &b.status, &b.work, &b.output, &b.raw] {
        guards &= guarded(buffer)?.1;
    }
    Ok(
        json!({"rows":f.rows,"past":f.past,"oracle_query_rows":reference::rows(f.rows),
        "partitions":checks,"selected_schedules":schedules,"append_status_ok":append_ok,
        "guards_intact":guards,"v1_ms":v1_ms,"v2_ms":v2_ms,
        "all_passed":append_ok && guards && schedules["all_passed"]==true && checks.iter().all(|v|v["all_passed"]==true)}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "FP8 prompt MMA v2 requires SM120a"
    );
    let module = Module::load(&ctx, ptx)?;
    let control = Kernels::new(&module)?;
    let partial = module.function(v2::KERNEL)?;
    partial.set_max_dynamic_shared(v2::SHARED)?;
    let candidate = Kernels {
        v2: true,
        partial,
        merge: module.function(v2::MERGE)?,
        ..Kernels::new(&module)?
    };
    let resources = candidate.partial.resources()?;
    let spill_free = resources.local_bytes == 0 && resources.registers <= 249;
    let mut cases = Vec::new();
    for rows in [9, 64, 2048] {
        for past in [0, 2047, 8191, 30719] {
            cases.push(check_case(
                &ctx,
                [&control, &candidate],
                &Fixture::new(rows, past),
            )?);
        }
    }
    Ok(json!({"kind":"kv-fp8-prompt-mma-v2","device":info,
        "all_passed":spill_free && cases.iter().all(|v|v["all_passed"]==true),"cases":cases,
        "spill_free_register_budget_passed":spill_free,
        "reference":"qualified v1 raw/BF16 all rows/heads/channels at matched and selected splits; unchanged FP64 host oracle at v1 sampled rows",
        "limits":{"host_max_abs":2e-2,"host_mean_abs":2e-3,"matched_v1_raw_max_abs":1e-6,"matched_v1_raw_mean_abs":1e-7},
        "timing_scope":"informational synthetic CUDA events; append excluded; not model prefill",
        "resources":{"partial":resources,"merge":candidate.merge.resources()?,"dynamic_shared_bytes":v2::SHARED,"register_budget":v2::MAX_REGISTERS}}))
}
