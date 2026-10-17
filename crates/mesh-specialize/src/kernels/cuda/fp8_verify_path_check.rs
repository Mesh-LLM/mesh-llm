use super::driver::{Context, Module};
use crate::{
    attention_split_fp8_v2_reference as oracle,
    kernels::fp8_verify_path_fixture::{Fixture, validate_partial},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::panic::{AssertUnwindSafe, catch_unwind};

mod buffers;
mod launch;
mod timing;
use buffers::{Buffers, Output, floats, halves, read};
use launch::{Arm, Kernels};

struct Completion<'ctx>(&'ctx Context);
impl Drop for Completion<'_> {
    fn drop(&mut self) {
        match catch_unwind(AssertUnwindSafe(|| self.0.synchronize())) {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => std::process::abort(),
        }
    }
}

fn outputs(
    buffers: &Buffers<'_>,
    fixture: &Fixture,
    expected: &crate::attention_online_reference::Attention,
) -> Result<Value> {
    let mut checks = Vec::with_capacity(2);
    for (out, tile) in buffers.outputs.iter().zip([16, 32]) {
        checks.push(output_check(out, (fixture, tile), expected)?);
    }
    buffers.unchanged(fixture)?;
    Ok(
        json!({"direct": checks[0], "predecoded": checks[1], "inputs_and_guards_unchanged": true,
        "partial_finite_and_neutral": true, "all_passed": checks.iter().all(|check| check["all_passed"] == true)}),
    )
}

fn output_check(
    out: &Output<'_>,
    (fixture, tile): (&Fixture, usize),
    expected: &crate::attention_online_reference::Attention,
) -> Result<Value> {
    validate_partial(&floats(&read(&out.partial)?), fixture.shape, tile)?;
    let check = oracle::compare(
        &floats(&read(&out.raw)?),
        &halves(&read(&out.bits)?),
        expected,
    )?;
    ensure!(check["all_passed"] == true, "attention output check failed");
    Ok(check)
}

fn correctness(ctx: &Context, kernels: &Kernels<'_, '_>, mut fixture: Fixture) -> Result<Value> {
    let staged = oracle::stage(fixture.input(), fixture.shape)?;
    let expected = oracle::run(fixture.input(), fixture.shape)?;
    let hashes = fixture.hashes();
    let buffers = Buffers::new(ctx, &fixture)?;
    let _completion = Completion(ctx);
    kernels.run(Arm::Decode, (&buffers, &fixture))?;
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    kernels.run(Arm::Direct, (&buffers, &fixture))?;
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    kernels.run(Arm::Predecoded, (&buffers, &fixture))?;
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    let original = outputs(&buffers, &fixture, &expected)?;
    let raw = [
        read(&buffers.outputs[0].raw)?,
        read(&buffers.outputs[1].raw)?,
    ];
    fixture.change_poison();
    let alternate_hashes = fixture.hashes();
    buffers.ingress(&fixture)?;
    buffers.outputs[0].rearm()?;
    kernels.run(Arm::Direct, (&buffers, &fixture))?;
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    output_check(&buffers.outputs[0], (&fixture, 16), &expected)?;
    buffers.rearm_decode(&fixture)?;
    kernels.run(Arm::Decode, (&buffers, &fixture))?;
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    buffers.outputs[1].rearm()?;
    kernels.run(Arm::Predecoded, (&buffers, &fixture))?;
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    output_check(&buffers.outputs[1], (&fixture, 32), &expected)?;
    ensure!(
        read(&buffers.outputs[1].raw)? == raw[1],
        "predecoded output depends on unused poison"
    );
    buffers.rearm_decode(&fixture)?;
    buffers.outputs[1].rearm()?;
    kernels.run(Arm::DecodeAttention, (&buffers, &fixture))?;
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    let alternate = outputs(&buffers, &fixture, &expected)?;
    let poison_independent = raw
        == [
            read(&buffers.outputs[0].raw)?,
            read(&buffers.outputs[1].raw)?,
        ];
    Ok(
        json!({"rows": fixture.shape.rows, "past": fixture.shape.past, "capacity": fixture.shape.capacity,
        "fixture_sha256": hashes, "alternate_poison_sha256": alternate_hashes,
        "decoded_k_v_exact_cpu_bits": true, "all_decode_status_zero": true,
        "original_poison": original, "alternate_poison": alternate,
        "unused_capacity_does_not_affect_outputs": poison_independent,
        "all_passed": original["all_passed"] == true && alternate["all_passed"] == true && poison_independent}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let info = ctx.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "diagnostic requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let kernels = Kernels::load(&module)?;
    let mut report = json!({"kind": "fp8-verify-path-check", "device": info,
        "shape": {"rows":5,"past":32767,"capacity":40960,"query_heads":24,"kv_heads":4,
            "width":256,"scale":0.0625,"slots":85,"partial_bytes":10526400,
            "partial_grid":[4,85,1],"partial_block":[192,1,1],"reduce_grid":[120,1,1],"reduce_block":[256,1,1]},
        "all_passed":false,"correctness":[],"timing":null,
        "scope":"synthetic same-input operator diagnostic, not model speed, inference, graph, or GPU qualification"});
    let result = (|| -> Result<()> {
        for (rows, past) in [(2, 15), (5, 28), (2, 31), (5, 63), (5, 32767)] {
            let check = correctness(&ctx, &kernels, Fixture::new(rows, past)?)?;
            let passed = check["all_passed"] == true;
            report["correctness"]
                .as_array_mut()
                .ok_or_else(|| anyhow::anyhow!("report array"))?
                .push(check);
            ensure!(passed, "attention correctness failed; timing skipped");
        }
        report["timing"] = timing::run(&ctx, &kernels)?;
        report["all_passed"] = json!(report["timing"]["all_passed"] == true);
        Ok(())
    })();
    if let Err(error) = result {
        report["error"] = json!(error.to_string());
    }
    Ok(report)
}
