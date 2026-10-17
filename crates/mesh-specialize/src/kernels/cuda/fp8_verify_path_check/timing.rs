use super::super::driver::{Context, Event};
use super::{
    Completion,
    buffers::Buffers,
    launch::{Arm, Kernels},
    output_check, outputs,
};
use crate::{
    attention_split_fp8_v2_reference as oracle, kernels::fp8_verify_path_fixture::Fixture,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const SAMPLES: usize = 20;
const ROUNDS: usize = 3;
const WARMUPS: usize = 5;

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) * 0.5
}

fn sample(events: (&Event<'_>, &Event<'_>), launch: impl FnOnce() -> Result<()>) -> Result<f64> {
    let (start, end) = events;
    start.record()?;
    launch()?;
    end.record()?;
    end.synchronize()?;
    let us = f64::from(end.elapsed_since(start)?) * 1000.0;
    ensure!(us.is_finite() && us > 0.0, "invalid event timing");
    Ok(us)
}

pub(super) fn run(ctx: &Context, kernels: &Kernels<'_, '_>) -> Result<Value> {
    let fixture = Fixture::new(5, 32767)?;
    let staged = oracle::stage(fixture.input(), fixture.shape)?;
    let expected = oracle::run(fixture.input(), fixture.shape)?;
    let buffers = Buffers::new(ctx, &fixture)?;
    let start = Event::new(ctx)?;
    let end = Event::new(ctx)?;
    let _completion = Completion(ctx);
    let state = (&buffers, &fixture);
    kernels.run(Arm::Decode, state)?;
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    let arms = [
        Arm::Direct,
        Arm::Predecoded,
        Arm::Decode,
        Arm::DecodeAttention,
    ];
    for arm in arms {
        match arm {
            Arm::Direct => buffers.outputs[0].rearm()?,
            Arm::Predecoded => buffers.outputs[1].rearm()?,
            Arm::Decode => buffers.rearm_decode(&fixture)?,
            Arm::DecodeAttention => {
                buffers.rearm_decode(&fixture)?;
                buffers.outputs[1].rearm()?;
            }
        }
        kernels.run(arm, state)?;
        ctx.synchronize()?;
        buffers.decoded_check(&staged)?;
        buffers.unchanged(&fixture)?;
        match arm {
            Arm::Direct => {
                output_check(&buffers.outputs[0], (&fixture, 16), &expected)?;
            }
            Arm::Predecoded | Arm::DecodeAttention => {
                output_check(&buffers.outputs[1], (&fixture, 32), &expected)?;
            }
            Arm::Decode => {}
        }
    }
    for arm in arms {
        for _ in 0..WARMUPS {
            kernels.run(arm, state)?;
            ctx.synchronize()?;
            buffers.decoded_check(&staged)?;
        }
    }
    ctx.synchronize()?;
    let mut samples = [[[[0.0; SAMPLES]; 4]; 2]; ROUNDS];
    for round in &mut samples {
        for (order, block) in round.iter_mut().enumerate() {
            let indices = if order == 0 {
                [0, 1, 2, 3]
            } else {
                [3, 2, 1, 0]
            };
            for index in indices {
                for value in &mut block[index] {
                    *value = sample((&start, &end), || kernels.run(arms[index], state))?;
                    buffers.decoded_check(&staged)?;
                }
            }
        }
    }
    ctx.synchronize()?;
    buffers.decoded_check(&staged)?;
    let checks = outputs(&buffers, &fixture, &expected)?;
    let mut summary = serde_json::Map::new();
    for (index, arm) in arms.into_iter().enumerate() {
        let ab: Vec<_> = samples.iter().flat_map(|round| round[0][index]).collect();
        let ba: Vec<_> = samples.iter().flat_map(|round| round[1][index]).collect();
        let pooled = [ab.as_slice(), ba.as_slice()].concat();
        summary.insert(
            arm.name().to_owned(),
            json!({"ab_us":ab,"ba_us":ba,
            "ab_median_us":median(&ab),"ba_median_us":median(&ba),"median_us":median(&pooled)}),
        );
    }
    Ok(
        json!({"warmups_per_scope":WARMUPS,"rounds":ROUNDS,"samples_per_scope_per_order_per_round":SAMPLES,
        "fixture_sha256":fixture.hashes(), "scopes": summary, "raw_rounds_us":samples,
        "ab_order":arms.map(Arm::name),"ba_order":[arms[3].name(),arms[2].name(),arms[1].name(),arms[0].name()],
        "post_timing_correctness":checks,"decoded_k_v_exact_cpu_bits":true,"all_decode_status_zero":true,
        "untimed_poisoned_write_coverage":arms.map(Arm::name),"individual_timed_sample_write_coverage":false,
        "event_scope":"default-stream CUDA events around exactly the named launches; decode writes status on every sample",
        "excluded":"allocation, upload, oracle, function lookup, host readback, status validation, poisoned write-coverage executions; not full-request time",
        "predecoded_setup":"K and V decoded once before attention-only arm; decode-inclusive arm decodes both every sample",
        "all_passed":checks["all_passed"] == true}),
    )
}
