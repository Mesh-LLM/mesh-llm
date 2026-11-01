//! Current SIMT versus sliced-K FP8 down projection. No inference selector.
use super::{
    driver::{Context, Module},
    verify_small_t_trial::{
        fixture::Stream,
        launch::{self, Launch, Planes},
    },
};
use crate::{
    entry_reference::round_bf16,
    stream_verify_small_t_reference::{self as reference, Fp8Projection, Shape},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

mod timing;

const N: usize = 5120;
const K: usize = 17408;
const SLICED: &str = "fp8_a16_small_t_w8s2";
const SIMT: [&str; 3] = [
    "fp8_a16_simt_r1v16p_t2",
    "fp8_a16_simt_r1v16p_t3",
    "fp8_a16_simt_r1v16p_t4",
];
const ROWS: [usize; 8] = [0, 1, 7, 15, 16, 2559, 5103, 5119];

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    ensure!(
        (context.info().major, context.info().minor) == (12, 0),
        "SM120 required"
    );
    let module = Module::load(&context, ptx)?;
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let mut stream = Stream::new(0x17408);
    let weight = stream.e4m3_weights(N * K);
    let scales = stream.bf16_scales(N);
    let scale_bytes = bytes(&scales);
    let mut cases = Vec::new();
    for tokens in 2..=4 {
        let activations = stream.activations(tokens * K);
        let input = bytes(&activations);
        let sampled_weight: Vec<_> = ROWS
            .iter()
            .flat_map(|&row| weight[row * K..(row + 1) * K].iter().copied())
            .collect();
        let sampled_scale: Vec<_> = ROWS.iter().map(|&row| scales[row]).collect();
        let expected = reference::fp8_projection(&Fp8Projection {
            input: &activations,
            weight: &sampled_weight,
            scale: &sampled_scale,
            shape: Shape {
                n: ROWS.len(),
                k: K,
                tokens,
            },
        })?;
        let inputs = [&input[..], &weight[..], &scale_bytes[..]];
        let dims = [u32::try_from(N)?, u32::try_from(K)?, u32::try_from(tokens)?];
        let names = [SIMT[tokens - 2], SLICED];
        let mut snapshots = Vec::new();
        let mut comparisons = Vec::new();
        for (index, name) in names.into_iter().enumerate() {
            let launch = Launch {
                kernel: name,
                grid: u32::try_from(N / if index == 0 { 8 } else { 16 })?,
                threads: 256,
                inputs: &inputs,
                outputs: tokens * N,
                raw: true,
                scalars: &dims,
                shared: 0,
            };
            let first = launch::run(&context, &module, &launch)?;
            let second = launch::run(&context, &module, &launch)?;
            let depth = if index == 0 { K / 32 + 7 } else { K / 8 + 5 };
            let eps = 1.0 / 8_388_608.0;
            let relative =
                depth as f64 * eps / (1.0 - depth as f64 * eps) + K as f64 * f64::EPSILON;
            judge(&first, &second)?;
            let mut worst = 0.0_f64;
            for token in 0..tokens {
                for (sample, &row) in ROWS.iter().enumerate() {
                    let dot = expected[token * ROWS.len() + sample];
                    let error = (f64::from(first.raw[token * N + row]) - dot.value).abs();
                    let bound = relative * dot.absolute;
                    ensure!(
                        error <= bound,
                        "FP8 down {name} oracle failed T{tokens} row{row}"
                    );
                    if bound > 0.0 {
                        worst = worst.max(error / bound);
                    }
                }
            }
            comparisons.push(
                json!({"entry":name,"resources":module.function(name)?.resources()?,
                "all_outputs_finite_repeatable_rne":true,"guards_intact":true,
                "independent_rows":ROWS,"relative_bound":relative,"worst_error_over_bound":worst}),
            );
            snapshots.push(first);
        }
        let bf16_differences = snapshots[0]
            .values
            .iter()
            .zip(&snapshots[1].values)
            .filter(|(a, b)| a != b)
            .count();
        let raw_differences = snapshots[0]
            .raw
            .iter()
            .zip(&snapshots[1].raw)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let timing = if safety {
            None
        } else {
            Some(timing::run(&context, &module, names, &inputs, tokens)?)
        };
        cases.push(json!({"tokens":tokens,"n":N,"k":K,"all_passed":true,
            "comparisons":comparisons,"bf16_differences":bf16_differences,
            "raw_fp32_differences":raw_differences,"timing":timing}));
    }
    Ok(
        json!({"kind":"verify-fp8-down-family-comparison-v1","all_passed":true,
        "device":context.info(),"jit_log":module.jit_log(),"safety_scope":safety,"cases":cases,
        "scope":"Full synthetic N5120/K17408 projection-only comparison; sampled independent FP64 oracle; not residual fusion, actual weights, model quality or NInfer timing",
        "classification":"CHANGED accumulation order; differing bits are retained, not declared exact",
        "defaults_changed":false}),
    )
}

fn judge(first: &Planes, second: &Planes) -> Result<()> {
    ensure!(
        first.guard_intact && second.guard_intact,
        "FP8 down guard changed"
    );
    ensure!(
        first.unwritten() == 0 && second.unwritten() == 0,
        "FP8 down output unwritten"
    );
    ensure!(
        first.values == second.values
            && first
                .raw
                .iter()
                .zip(&second.raw)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "FP8 down repeat differs"
    );
    ensure!(
        first
            .values
            .iter()
            .zip(&first.raw)
            .all(|(&word, &raw)| raw.is_finite() && word == round_bf16(raw)),
        "FP8 down finite/RNE failed"
    );
    Ok(())
}
