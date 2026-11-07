//! Operator check for `nvfp4_verify_down_add_v2`: the reference is the existing
//! `nvfp4_verify_down_add` kernel (bitwise) plus the independent decoded FP64 oracle.
use super::driver::{Buffer, Context, Event, Function, Module};
use super::resident_native_mtp_forward::{ChainCompletion, drain_chain_context};
use super::verify_small_t_trial::{fixture, launch};
use crate::{
    entry_reference::bf16_to_f32,
    kernels::{verify_down_v2 as candidate, verify_epilogues as control},
    nvfp4_linear_reference::swizzle_weight_scales,
    stream_verify_small_t_reference::{self as oracle, Shape},
    verify_epilogues_reference::{relative, residual_bound},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const K: usize = 17408;
const WARMUPS: usize = 5;
const SAMPLES: usize = 20;
const ROUNDS: usize = 3;
/// `(tokens, n)`; one token is outside both kernels' range and must leave outputs untouched.
const CASES: [(usize, usize); 12] = [
    (1, 128),
    (2, 128),
    (3, 128),
    (4, 128),
    (5, 128),
    (2, 384),
    (3, 384),
    (4, 384),
    (5, 384),
    (2, 5120),
    (4, 5120),
    (5, 5120),
];

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    ensure!(
        (context.info().major, context.info().minor) == (12, 0),
        "verify down v2 requires SM120"
    );
    let module = Module::load(&context, ptx)?;
    let cases = CASES
        .iter()
        .map(|&(tokens, n)| case(&context, &module, Shape { n, k: K, tokens }))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"all_passed":cases.iter().all(|v| v["passed"]==true),
        "arithmetic":"EXACT versus nvfp4_verify_down_add (bitwise required)",
        "cases":cases,
        "verify_timer":{"t5":{"down":{"T":5,"median_us":timing(&context, &module)?}}},
        "resources":{
            "control":module.function(control::DOWN_KERNEL)?.resources()?,
            "candidate":module.function(candidate::KERNEL)?.resources()?},
        "scope":"synthetic operands, control-kernel bitwise reference, FP64 decoded oracle, poisoned guards, repeated launches; eager down-only CUDA event timing at T=5, N=5120, K=17408"}))
}

fn timing(context: &Context, module: &Module<'_>) -> Result<f64> {
    let (tokens, n) = (5, 5120);
    let mut stream = fixture::Stream::new(u64::try_from(tokens * n + 7)?);
    let input = stream.activations(tokens * K);
    let residual = stream.activations(tokens * n);
    let weight = stream.nvfp4_matrix([n, K], 1.0 / 128.0);
    let scales = swizzle_weight_scales(n, K, &weight.scales)?;
    let data = [
        bytes(&input),
        weight.codes,
        scales,
        bytes(&residual),
        vec![0; tokens * n * 2],
    ];
    let buffers = data
        .iter()
        .map(|data| {
            let buffer = Buffer::new(context, data.len())?;
            buffer.upload(data)?;
            Ok(buffer)
        })
        .collect::<Result<Vec<_>>>()?;
    let completion = ChainCompletion::new(|| drain_chain_context(context));
    let mut pointers: Vec<_> = buffers.iter().map(Buffer::pointer).collect();
    let mut scalars = [
        u32::try_from(n)?,
        u32::try_from(tokens)?,
        weight.alpha.to_bits(),
    ];
    let mut args: Vec<_> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .chain(scalars.iter_mut().map(|s| std::ptr::from_mut(s).cast()))
        .collect();
    let functions = [
        module.function(control::DOWN_KERNEL)?,
        module.function(candidate::KERNEL)?,
    ];
    let grid = u32::try_from(candidate::grid(n).unwrap_or(0))?;
    let median = interleaved_timing(context, &functions, grid, &mut args)?;
    completion.complete();
    Ok(median)
}

fn interleaved_timing(
    context: &Context,
    functions: &[Function<'_, '_>; 2],
    grid: u32,
    args: &mut [*mut std::ffi::c_void],
) -> Result<f64> {
    // SAFETY: timing owns full T=5 input/residual planes, swizzled N=5120 weights,
    // and a BF16 output. The eight arguments match both down-add ABIs; its armed
    // completion guard drains the context before any device allocation is dropped.
    let mut launch =
        |index: usize| unsafe { functions[index].launch([grid, 1, 1], [128, 1, 1], 0, args) };
    for index in 0..2 {
        for _ in 0..WARMUPS {
            launch(index)?;
        }
    }
    context.synchronize()?;
    let (start, end) = (Event::new(context)?, Event::new(context)?);
    let mut samples = Vec::with_capacity(ROUNDS * 2 * SAMPLES);
    for _ in 0..ROUNDS {
        for order in [[0, 1], [1, 0]] {
            for index in order {
                for _ in 0..SAMPLES {
                    start.record()?;
                    launch(index)?;
                    end.record()?;
                    end.synchronize()?;
                    let us = f64::from(end.elapsed_since(&start)?) * 1000.0;
                    if index == 1 {
                        samples.push(us);
                    }
                }
            }
        }
    }
    samples.sort_by(f64::total_cmp);
    Ok((samples[(samples.len() - 1) / 2] + samples[samples.len() / 2]) * 0.5)
}

fn case(context: &Context, module: &Module<'_>, shape: Shape) -> Result<Value> {
    let Shape { n, k, tokens } = shape;
    let mut stream = fixture::Stream::new(u64::try_from(tokens * n + 7)?);
    let input = stream.activations(tokens * k);
    let residual = stream.activations(tokens * n);
    let weight = stream.nvfp4_matrix([n, k], 1.0 / 128.0);
    let expected = oracle::nvfp4_projection(&weight.projection(&input, shape))?;
    let scales = swizzle_weight_scales(n, k, &weight.scales)?;
    let (input_bytes, residual_bytes) = (bytes(&input), bytes(&residual));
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
    let launch_of = |kernel| launch::Launch {
        kernel,
        grid: 0,
        threads: 128,
        inputs: &inputs,
        outputs: tokens * n,
        raw: false,
        scalars: &scalars,
        shared: 0,
    };
    let grid = u32::try_from(candidate::grid(n).unwrap_or(0))?;
    ensure!(grid != 0, "check shape n={n} is not a complete scale tile");
    let run_of = |kernel| {
        launch::run(
            context,
            module,
            &launch::Launch {
                grid,
                ..launch_of(kernel)
            },
        )
    };
    let reference = run_of(control::DOWN_KERNEL)?;
    let first = run_of(candidate::KERNEL)?;
    let second = run_of(candidate::KERNEL)?;
    let guards = reference.guard_intact && first.guard_intact && second.guard_intact;
    let (mismatches, max_abs) = candidate::compare(&first.values, &reference.values, bf16_to_f32);
    let rel = relative(k, 32)?;
    let within = first
        .values
        .iter()
        .zip(expected.into_iter().zip(residual))
        .all(|(&bits, (dot, r))| {
            let (value, bound) = residual_bound(dot, r, rel);
            let error = (f64::from(bf16_to_f32(bits)) - value).abs();
            error.is_finite() && error <= bound
        });
    let noop = tokens == 1;
    let passed = guards
        && mismatches == 0
        && first.values == second.values
        && if noop {
            first.unwritten() == tokens * n && reference.unwritten() == tokens * n
        } else {
            within && first.unwritten() == 0 && second.unwritten() == 0
        };
    ensure!(
        passed,
        "v2 tokens={tokens} n={n} failed: guards={guards} mismatches={mismatches} max_abs={max_abs} within_oracle={within}"
    );
    Ok(
        json!({"tokens":tokens,"n":n,"passed":passed,"unsupported_noop":noop,
        "bit_mismatches_vs_control":mismatches,"max_abs_diff_vs_control":max_abs,
        "within_fp64_oracle_bound":within || noop,"guards_intact":guards}),
    )
}
