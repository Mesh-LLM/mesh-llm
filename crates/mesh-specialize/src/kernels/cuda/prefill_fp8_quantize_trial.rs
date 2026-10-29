//! Strict codes/scales check against logical reciprocal and exact host oracles.
use super::{
    driver::{Buffer, Context, Module},
    projections,
    resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
};
use crate::projection_reference;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

#[path = "prefill_fp8_quantize_oracle.rs"]
mod oracle;

const ENTRY: &str = "fp8_quantize_bf16_rows_reciprocal";
const GUARD: usize = 64;

fn fixture(rows: usize, width: usize, pattern: usize) -> Vec<u16> {
    let boundaries = [
        0, 0x8000, 1, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x7f7f, 0xff7f, 0x3f80, 0xbf80,
        0x3f81, 0x4000, 0x3800,
    ];
    (0..rows * width)
        .map(|i| {
            let column = i % width;
            match pattern {
                0 => {
                    if column.is_multiple_of(2) {
                        0
                    } else {
                        0x8000
                    }
                }
                1 => {
                    if column.is_multiple_of(2) {
                        1
                    } else {
                        0x8001
                    }
                }
                2 => boundaries[(i * 7 + i / width) % boundaries.len()],
                3 => {
                    if column + 1 == width {
                        0x7f7f
                    } else {
                        0x8001
                    }
                }
                4 => {
                    if column + 1 == width {
                        0x0080
                    } else {
                        0x007f
                    }
                }
                _ => {
                    let bytes = (i * 7919 + 17).to_le_bytes();
                    let word = u16::from_le_bytes([bytes[0], bytes[1]]);
                    if word & 0x7f80 == 0x7f80 {
                        0x3f80
                    } else {
                        word
                    }
                }
            }
        })
        .collect()
}

fn run_case(
    ctx: &Context,
    module: &Module<'_>,
    rows: usize,
    width: usize,
    pattern: usize,
) -> Result<Value> {
    let words = fixture(rows, width, pattern);
    let expected = oracle::quantize(&words, rows, width)?;
    let exact = projection_reference::quantize(&words, rows, width)?;
    let expected_scales: Vec<_> = expected
        .scales
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let input_bytes: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut padded_input = input_bytes.clone();
    padded_input.extend([0xa5; GUARD]);
    let input = Buffer::new(ctx, padded_input.len())?;
    let codes = Buffer::new(ctx, words.len() + GUARD)?;
    let scales = Buffer::new(ctx, rows * 4 + GUARD)?;
    let candidate = module.function(ENTRY)?;
    let control = module.function("fp8_quantize_bf16_rows")?;
    // All device owners precede the guard, so every error drains the whole
    // context before Rust drops allocations that an in-flight launch can use.
    let completion = ChainCompletion::new(|| drain_chain_context(ctx));
    input.upload(&padded_input)?;
    let mut repeats = Vec::new();
    for poison in [0xa5, 0x5a, 0xa5] {
        for (function, reference) in [(&candidate, &expected), (&control, &exact)] {
            codes.upload(&vec![poison; words.len() + GUARD])?;
            scales.upload(&vec![poison; rows * 4 + GUARD])?;
            projections::quantize(function, &input, &codes, &scales, rows, width)?;
            ctx.synchronize()?;
            let mut code_bytes = vec![0; words.len() + GUARD];
            let mut scale_bytes = vec![0; rows * 4 + GUARD];
            codes.download(&mut code_bytes)?;
            scales.download(&mut scale_bytes)?;
            let scale_reference: Vec<_> = reference
                .scales
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            ensure!(
                code_bytes[..words.len()] == reference.codes
                    && scale_bytes[..rows * 4] == scale_reference,
                "codes/scales oracle mismatch rows={rows} width={width} pattern={pattern}"
            );
            ensure!(
                code_bytes[words.len()..]
                    .iter()
                    .chain(&scale_bytes[rows * 4..])
                    .all(|&v| v == poison),
                "output tail guard changed"
            );
            ensure!(
                code_bytes[..words.len()]
                    .iter()
                    .all(|&v| projection_reference::decode(v).is_finite()),
                "nonfinite FP8 code"
            );
            ensure!(
                reference.scales.iter().all(|v| v.is_finite() && *v > 0.0),
                "nonfinite scale"
            );
        }
        repeats.push(json!({"poison":poison,"codes_exact":true,"scales_exact":true,"guards":true}));
    }
    let mut after = vec![0; padded_input.len()];
    input.download(&mut after)?;
    ensure!(after == padded_input, "input or input guard changed");
    ensure!(
        expected_scales
            == exact
                .scales
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        "candidate changed output scales"
    );
    let mismatches = expected
        .codes
        .iter()
        .zip(&exact.codes)
        .filter(|(a, b)| a != b)
        .count();
    let max_abs_diff = expected
        .codes
        .iter()
        .zip(&exact.codes)
        .map(|(&a, &b)| (projection_reference::decode(a) - projection_reference::decode(b)).abs())
        .fold(0.0_f32, f32::max);
    ctx.synchronize()?;
    completion.complete();
    Ok(
        json!({"rows":rows,"width":width,"pattern":pattern,"entry":ENTRY,
        "resources":candidate.resources()?,"repeats":repeats,"input_unchanged":true,
        "finite":true,"max_code_magnitude":expected.codes.iter().map(|v| v & 127).max(),
        "versus_exact_code_mismatches":mismatches,"versus_exact_max_abs_diff":max_abs_diff,
        "candidate_oracle_code_mismatches":0,"candidate_oracle_scale_mismatches":0,"all_passed":true}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    ensure!(
        ptx.contains(".target sm_120a"),
        "candidate check requires SM120a PTX"
    );
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "candidate check requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut cases = Vec::new();
    for rows in [1, 7, 33] {
        for width in [5120, 6144, 17408] {
            for pattern in 0..6 {
                cases.push(run_case(&ctx, &module, rows, width, pattern)?);
            }
        }
    }
    Ok(
        json!({"entry":ENTRY,"arithmetic":"CHANGED","cases":cases,"all_passed":true,
        "scope":"bounded operator codes/scales; not model quality or performance qualification"}),
    )
}
