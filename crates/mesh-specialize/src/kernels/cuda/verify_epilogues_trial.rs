//! Independent decoded FP64 projection oracle plus analytic error propagation.
//! Checks actual candidate entries, not their control kernels. Synthetic only.
use super::driver::{Context, Module};
use super::verify_small_t_trial::{fixture, launch};
use crate::{
    entry_reference::bf16_to_f32,
    kernels::verify_epilogues as selector,
    nvfp4_linear_reference::swizzle_weight_scales,
    stream_verify_small_t_reference::{self as oracle, Fp8Projection, Shape},
    verify_epilogues_reference::{relative, residual_bound, swiglu_bound},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    ensure!(
        (context.info().major, context.info().minor) == (12, 0),
        "verify epilogues require SM120"
    );
    let module = Module::load(&context, ptx)?;
    let mut cases = Vec::new();
    for tokens in 2..=5 {
        for n in [8, 24, 128] {
            cases.push(down(
                &context,
                &module,
                Shape {
                    n,
                    k: 17408,
                    tokens,
                },
            )?);
            cases.push(swiglu(&context, &module, Shape { n, k: 5120, tokens })?);
        }
    }
    Ok(json!({"all_passed":cases.iter().all(|v| v["passed"]==true),
        "arithmetic":"CHANGED","cases":cases,
        "scope":"synthetic FP64 decoded oracle, signed operands, multiple CTAs, poisoned guarded outputs, repeated launches; no model or speed qualification"}))
}

fn down(context: &Context, module: &Module<'_>, shape: Shape) -> Result<Value> {
    let Shape { n, k, tokens } = shape;
    let mut stream = fixture::Stream::new(u64::try_from(tokens * n)?);
    let input = stream.activations(tokens * k);
    let residual = stream.activations(tokens * n);
    let weight = stream.nvfp4_matrix([n, k], 1.0 / 128.0);
    let expected = oracle::nvfp4_projection(&weight.projection(&input, shape))?;
    let scales = swizzle_weight_scales(n, k, &weight.scales)?;
    let input_bytes = bytes(&input);
    let residual_bytes = bytes(&residual);
    let inputs = [
        &input_bytes[..],
        &weight.codes[..],
        &scales[..],
        &residual_bytes[..],
    ];
    let scalars = [
        u32::try_from(n)?,
        u32::try_from(tokens)?,
        weight.alpha.to_bits(),
    ];
    let launch = launch::Launch {
        kernel: selector::DOWN_KERNEL,
        grid: u32::try_from(n / 8)?,
        threads: 128,
        inputs: &inputs,
        outputs: tokens * n,
        raw: false,
        scalars: &scalars,
        shared: 0,
    };
    let rel = relative(k, 32)?;
    let bounds = expected
        .into_iter()
        .zip(residual)
        .map(|(dot, r)| residual_bound(dot, r, rel))
        .collect::<Vec<_>>();
    check(context, module, &launch, &bounds)
}

fn swiglu(context: &Context, module: &Module<'_>, shape: Shape) -> Result<Value> {
    let Shape { n, k, tokens } = shape;
    let mut stream = fixture::Stream::new(u64::try_from(tokens * n + 19)?);
    let input = stream.activations(tokens * k);
    let g = stream.e4m3_weights(n * k);
    let u = stream.e4m3_weights(n * k);
    let gs = stream.bf16_scales(n);
    let us = stream.bf16_scales(n);
    let gate = oracle::fp8_projection(&Fp8Projection {
        input: &input,
        weight: &g,
        scale: &gs,
        shape,
    })?;
    let up = oracle::fp8_projection(&Fp8Projection {
        input: &input,
        weight: &u,
        scale: &us,
        shape,
    })?;
    let (ib, gb, ub) = (bytes(&input), bytes(&gs), bytes(&us));
    let inputs = [&ib[..], &g[..], &gb[..], &u[..], &ub[..]];
    let scalars = [u32::try_from(n)?, u32::try_from(tokens)?];
    let launch = launch::Launch {
        kernel: selector::SWIGLU_KERNEL,
        grid: u32::try_from(n / 8)?,
        threads: 128,
        inputs: &inputs,
        outputs: tokens * n,
        raw: false,
        scalars: &scalars,
        shared: 0,
    };
    let rel = relative(k, 4)?;
    let bounds = gate
        .into_iter()
        .zip(up)
        .map(|(g, u)| swiglu_bound(g, u, rel))
        .collect::<Vec<_>>();
    check(context, module, &launch, &bounds)
}

fn check(
    context: &Context,
    module: &Module<'_>,
    launch: &launch::Launch<'_>,
    bounds: &[(f64, f64)],
) -> Result<Value> {
    let a = launch::run(context, module, launch)?;
    let b = launch::run(context, module, launch)?;
    let mut worst = 0.0_f64;
    let mut within = true;
    for (&bits, &(value, bound)) in a.values.iter().zip(bounds) {
        let error = (f64::from(bf16_to_f32(bits)) - value).abs();
        within &= error.is_finite() && error <= bound;
        worst = worst.max(if error == 0.0 { 0.0 } else { error / bound });
    }
    let passed = within
        && a.guard_intact
        && b.guard_intact
        && a.unwritten() == 0
        && b.unwritten() == 0
        && a.values == b.values;
    ensure!(
        passed,
        "{} failed oracle/guard/repeat check (worst ratio {worst})",
        launch.kernel
    );
    Ok(
        json!({"kernel":launch.kernel,"elements":launch.outputs,"passed":passed,
        "worst_bound_ratio":worst,"resources":module.function(launch.kernel)?.resources()?}),
    )
}
