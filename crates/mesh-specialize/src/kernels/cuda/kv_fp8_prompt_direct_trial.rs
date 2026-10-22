//! Exact scratch-decode/tiled comparison plus independent FP64 and AB/BA event timing.
mod execution;

use super::driver::{Context, Event, Module};
use crate::{
    attention_prompt_reference as oracle,
    kernels::kv_fp8_prompt_direct_check::fixture::{self, Fixture},
};
use anyhow::{Result, ensure};
use execution::{Buffers, Kernels, guarded};
use serde_json::{Value, json};

/// Query rows the FP64 oracle scores: every row up to `ORACLE_FULL_ROWS`; beyond that,
/// the first and last 16 rows, both rows at every 64-row tile boundary and a stride-97
/// sweep. Exactness against the scratch control still covers every output bit.
const ORACLE_FULL_ROWS: usize = 512;

fn oracle_row_indices(rows: usize) -> Vec<usize> {
    if rows <= ORACLE_FULL_ROWS {
        return (0..rows).collect();
    }
    let mut picked: Vec<usize> = (0..16).chain(rows - 16..rows).collect();
    picked.extend((64..rows).step_by(64).flat_map(|edge| [edge - 1, edge]));
    picked.extend((0..rows).step_by(97));
    picked.sort_unstable();
    picked.dedup();
    picked
}

fn oracle_rows(f: &Fixture, raw: &[u8], bits: &[u8]) -> Result<Vec<Value>> {
    let mut results = Vec::new();
    // Each scored query row, head and channel uses the independent complete FP64 dot,
    // softmax and weighted sum. Row-wise execution bounds oracle working memory.
    for row in oracle_row_indices(f.rows) {
        let start = row * 24 * 256;
        let end = start + 24 * 256;
        let expected = oracle::run(
            &f.q[start..end],
            &f.decoded_k,
            &f.decoded_v,
            1,
            f.past + row,
            f.capacity,
        )?;
        let raw: Vec<_> = raw[start * 4..end * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        let bits: Vec<_> = bits[start * 2..end * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| u16::from_le_bytes(*x))
            .collect();
        let mut result = oracle::compare(&raw, &bits, &expected)?;
        result["row"] = json!(row);
        results.push(result);
    }
    Ok(results)
}

fn correctness(ctx: &Context, k: &Kernels<'_, '_>, f: Fixture) -> Result<Value> {
    let b = Buffers::new(ctx, &f)?;
    k.launch(&b, &f, false, true)?;
    ctx.synchronize()?;
    let control = (guarded(&b.output)?, guarded(&b.raw)?);
    let decoded_match = b.decoded_match(&f)?;
    b.poison_outputs()?;
    k.launch(&b, &f, true, true)?;
    ctx.synchronize()?;
    let candidate = (guarded(&b.output)?, guarded(&b.raw)?);
    let exact = control.0.0 == candidate.0.0 && control.1.0 == candidate.1.0;
    let oracle = oracle_rows(&f, &candidate.1.0, &candidate.0.0)?;
    // Exercise the production null raw-plane ABI and repeat determinism.
    k.launch(&b, &f, true, false)?;
    ctx.synchronize()?;
    let repeated = (guarded(&b.output)?, guarded(&b.raw)?);
    let raw_off = repeated.0.0 == candidate.0.0 && repeated.1.0 == candidate.1.0;
    let guards = control.0.1
        && control.1.1
        && candidate.0.1
        && candidate.1.1
        && repeated.0.1
        && repeated.1.1
        && b.scratch_guards()?;
    Ok(
        json!({"rows": f.rows, "past": f.past, "keys": f.past + f.rows,
        "capacity": f.capacity, "exact_bf16_and_raw": exact, "decode_matches_host": decoded_match,
        "null_raw_and_repeat_exact": raw_off, "guards_intact": guards, "oracle": oracle,
        "all_passed": exact && decoded_match && raw_off && guards && oracle.iter().all(|x| x["all_passed"] == true)}),
    )
}

fn samples(
    ctx: &Context,
    k: &Kernels<'_, '_>,
    b: &Buffers<'_>,
    f: &Fixture,
    direct: bool,
) -> Result<Vec<f32>> {
    for _ in 0..3 {
        k.launch(b, f, direct, false)?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut times = Vec::new();
    for _ in 0..20 {
        start.record()?;
        k.launch(b, f, direct, false)?;
        end.record()?;
        end.synchronize()?;
        times.push(end.elapsed_since(&start)?);
    }
    Ok(times)
}

fn median(values: &[f32]) -> f32 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted[sorted.len() / 2]
}

fn timing(ctx: &Context, k: &Kernels<'_, '_>, f: Fixture) -> Result<Value> {
    let b = Buffers::new(ctx, &f)?;
    let (mut control, mut direct) = (Vec::new(), Vec::new());
    for order in [[false, true], [true, false], [false, true], [true, false]] {
        for selected in order {
            let times = samples(ctx, k, &b, &f, selected)?;
            if selected {
                direct.extend(times);
            } else {
                control.extend(times);
            }
        }
    }
    k.launch(&b, &f, false, false)?;
    ctx.synchronize()?;
    let control_output = guarded(&b.output)?;
    k.launch(&b, &f, true, false)?;
    ctx.synchronize()?;
    let candidate_output = guarded(&b.output)?;
    let exact = control_output.0 == candidate_output.0;
    Ok(
        json!({"rows": f.rows, "keys": f.past + f.rows, "past": f.past,
        "scratch_decode_plus_tiled_ms": control, "direct_ms": direct,
        "control_median_ms": median(&control), "direct_median_ms": median(&direct),
        "direct_over_scratch": median(&direct) / median(&control), "exact_bf16": exact,
        "all_passed": exact && control_output.1 && candidate_output.1 && b.scratch_guards()?,
        "scope": "AB/BA synthetic CUDA events; control includes both prefix decodes; encode excluded from both; not model prefill"}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "FP8 prompt direct check requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let kernels = Kernels::new(&module)?;
    let mut correctness_cases = Vec::new();
    for rows in fixture::ROWS {
        for past in fixture::PAST {
            correctness_cases.push(correctness(&ctx, &kernels, fixture::new(rows, past)?)?);
        }
    }
    // Non-multiple-of-64 query and key tails, in addition to the 30719-past cases.
    for (rows, past) in [(9, 0), (65, 2048), (513, 30719)] {
        correctness_cases.push(correctness(&ctx, &kernels, fixture::new(rows, past)?)?);
    }
    let mut timing_cases = Vec::new();
    for keys in [8192, 32767] {
        for rows in fixture::ROWS {
            timing_cases.push(timing(&ctx, &kernels, fixture::new(rows, keys - rows)?)?);
        }
    }
    Ok(
        json!({"kind": "kv-fp8-prompt-direct", "device": info, "arithmetic_class": "EXACT",
        "all_passed": correctness_cases.iter().chain(&timing_cases).all(|x| x["all_passed"] == true),
        "correctness": correctness_cases, "timing": timing_cases,
        "oracle_scope": "independent FP64 logical attention on every head and channel of every query row for rows <= 512; for 2048 rows the first/last 16, both rows at each 64-row tile boundary and a stride-97 sweep; every output bit checked against scratch control",
        "resources": {"control": kernels.control.resources()?, "direct": kernels.direct.resources()?}}),
    )
}
