//! Independent decoded-FP64 oracle check of the pinned GDN T16 candidate.
//!
//! Reuses the small-T fixture and its unchanged Higham bound: c=K/W+W/2+1,
//! epsilon=2^-23, with W=4, plus K*2^-52 for the FP64 oracle.
use super::driver::{Buffer, Context, Module};
use super::verify_small_t_trial::{fixture, launch};
use crate::{
    entry_reference::{bf16_to_f32, round_bf16},
    kernels::verify_gdn_projection as candidate,
    stream_verify_small_t_reference::{self as oracle, Fp8Projection, Shape},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    ensure!(
        (context.info().major, context.info().minor) == (12, 0),
        "GDN T16 check requires SM120"
    );
    let module = Module::load(&context, ptx)?;
    let function = module.function(candidate::KERNEL)?;
    function.set_max_dynamic_shared(candidate::SHARED_BYTES)?;
    let mut cases = Vec::new();
    for n in [48, 6144, 10240] {
        for tokens in [1, 2, 3, 5, 8, 9, 15, 16] {
            cases.push(case(&context, &module, Shape { n, k: 5120, tokens })?);
        }
    }
    Ok(
        json!({"all_passed":cases.iter().all(|v| v["passed"] == true),
        "kind":"gdn-t5-projection-check", "classification":"CHANGED",
        "device":context.info(), "kernel":candidate::KERNEL,
        "geometry":{"block":[128,1,1],"grid":"[N/16,1,1]","dynamic_shared_bytes":candidate::SHARED_BYTES,
            "max_dynamic_shared_attribute_set":true,"k_warps":4,"token_fragments":2,"pipeline_groups":7},
        "resources":function.resources()?, "cases":cases,
        "bound":"unchanged verify_small_t_trial bound: gamma(K/4+4/2+1)+K*2^-52, epsilon=2^-23",
        "scope":"decoded FP64 oracle, arbitrary nonzero activations, finite/RNE/raw, poison/guards/repeat; old control diagnostic only; no timing or model-quality claim"}),
    )
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn bits(raw: &[f32]) -> Vec<u32> {
    raw.iter().map(|v| v.to_bits()).collect()
}

fn case(context: &Context, module: &Module<'_>, shape: Shape) -> Result<Value> {
    let Shape { n, k, tokens } = shape;
    let mut fixture = fixture::Stream::new(u64::try_from(n * 17 + tokens)?);
    let activations = fixture.activations(tokens * k);
    let weight = fixture.e4m3_weights(n * k);
    let scales = fixture.bf16_scales(n);
    let expected = oracle::fp8_projection(&Fp8Projection {
        input: &activations,
        weight: &weight,
        scale: &scales,
        shape,
    })?;
    let input = bytes(&activations);
    let scale = bytes(&scales);
    let inputs = [&input[..], &weight[..], &scale[..]];
    let scalars = [u32::try_from(n)?, u32::try_from(k)?, u32::try_from(tokens)?];
    let first = launch_candidate(context, module, &inputs, &scalars, tokens * n)?;
    let second = launch_candidate(context, module, &inputs, &scalars, tokens * n)?;
    let relative = candidate::relative_bound(k, 4)?;
    let mut within = true;
    let (mut max_error, mut max_bound, mut worst_ratio) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (dot, &raw) in expected.iter().zip(&first.raw) {
        let error = (f64::from(raw) - dot.value).abs();
        let limit = relative * dot.absolute;
        within &= error.is_finite() && error <= limit;
        max_error = max_error.max(error);
        max_bound = max_bound.max(limit);
        worst_ratio = worst_ratio.max(if error == 0.0 { 0.0 } else { error / limit });
    }
    let finite = first.raw.iter().all(|v| v.is_finite())
        && first.values.iter().all(|&v| bf16_to_f32(v).is_finite());
    let rne = first
        .values
        .iter()
        .zip(&first.raw)
        .all(|(&v, &raw)| v == round_bf16(raw));
    let repeat = first.values == second.values && bits(&first.raw) == bits(&second.raw);
    let unwritten = first.unwritten() + second.unwritten();
    let guards = first.guard_intact && second.guard_intact;
    let passed = within && finite && rne && repeat && guards && unwritten == 0;
    // Legacy's device contract only admits up to eight tokens. This comparison never
    // contributes to `passed` and uses exactly the same operands.
    let old = if tokens <= 8 {
        let old = launch::run(
            context,
            module,
            &launch::Launch {
                kernel: "fp8_a16_small_t_w16s1",
                grid: u32::try_from(n / 16)?,
                threads: 512,
                inputs: &inputs,
                outputs: tokens * n,
                raw: true,
                scalars: &scalars,
                shared: 0,
            },
        )?;
        Some(
            json!({"bf16_mismatches":first.values.iter().zip(&old.values).filter(|(a,b)|a!=b).count(),
            "raw_mismatches":bits(&first.raw).iter().zip(bits(&old.raw)).filter(|(a,b)|**a!=*b).count(),
            "control_relative_bound":candidate::relative_bound(k, 16)?,
            "diagnostic_only":true}),
        )
    } else {
        None
    };
    Ok(
        json!({"n":n,"k":k,"tokens":tokens,"ctas":n/16,"passed":passed,
        "within_fp64_bound":within,"relative_bound":relative,"c":k/4+4/2+1,
        "max_error":max_error,"max_bound":max_bound,"worst_error_over_bound":worst_ratio,
        "finite":finite,"bf16_matches_raw_rne":rne,"repeat_bit_identical":repeat,"guards_intact":guards,
        "unwritten_words":unwritten,"legacy_diagnostic":old}),
    )
}

fn launch_candidate(
    context: &Context,
    module: &Module<'_>,
    inputs: &[&[u8]],
    scalars: &[u32; 3],
    outputs: usize,
) -> Result<launch::Planes> {
    let upload = |bytes: &[u8]| -> Result<Buffer<'_>> {
        let b = Buffer::new(context, bytes.len())?;
        b.upload(bytes)?;
        Ok(b)
    };
    let buffers = inputs
        .iter()
        .map(|b| upload(b))
        .collect::<Result<Vec<_>>>()?;
    let values = upload(&vec![0xff; (outputs + 64) * 2])?;
    let raw = upload(&vec![0xff; (outputs + 64) * 4])?;
    let mut pointers = buffers
        .iter()
        .chain([&values, &raw])
        .map(Buffer::pointer)
        .collect::<Vec<_>>();
    let mut dims = *scalars;
    let mut args = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast::<c_void>())
        .chain(
            dims.iter_mut()
                .map(|p| std::ptr::from_mut(p).cast::<c_void>()),
        )
        .collect::<Vec<_>>();
    let function = module.function(candidate::KERNEL)?;
    function.set_max_dynamic_shared(candidate::SHARED_BYTES)?;
    // SAFETY: Uploaded inputs cover the dimensions, disjoint poisoned output buffers
    // include guards, ABI is five u64 pointers then n/k/tokens u32; all live until sync.
    unsafe {
        function.launch(
            [scalars[0] / 16, 1, 1],
            [128, 1, 1],
            candidate::SHARED_BYTES,
            &mut args,
        )?;
    }
    context.synchronize()?;
    let mut vb = vec![0; (outputs + 64) * 2];
    values.download(&mut vb)?;
    let mut rb = vec![0; (outputs + 64) * 4];
    raw.download(&mut rb)?;
    let guards = vb[outputs * 2..]
        .iter()
        .chain(&rb[outputs * 4..])
        .all(|&v| v == 0xff);
    Ok(launch::Planes {
        values: vb[..outputs * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect(),
        raw: rb[..outputs * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        guard_intact: guards,
    })
}
