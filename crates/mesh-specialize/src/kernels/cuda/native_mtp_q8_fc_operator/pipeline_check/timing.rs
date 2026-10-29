//! Alternating CUDA-event pairs after the complete exact operator matrix passes.
use super::{
    Context, Function, GUARD, GUARD_BITS, K, Pattern, ROWS, Result, Value, bytes, filled,
    input_words, json, make_fixture, read_output,
};
use crate::kernels::cuda::{
    driver::{Buffer, Event},
    resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
};
use anyhow::ensure;

pub(super) fn run(context: &Context, functions: [&Function<'_, '_>; 2]) -> Result<Value> {
    let fixture = make_fixture(Pattern::Random)?;
    let words = input_words(&fixture, Pattern::Random, 2048)?;
    let input_bytes = bytes(&words);
    let codes = Buffer::new(context, fixture.code_bytes)?;
    let scales = Buffer::new(context, fixture.object.len() - fixture.code_bytes)?;
    let input = Buffer::new(context, 2048 * K * 2)?;
    let output = Buffer::new(context, (2048 * ROWS + GUARD * 2) * 2)?;
    let completion = ChainCompletion::new(|| drain_chain_context(context));
    codes.upload(&fixture.object[..fixture.code_bytes])?;
    scales.upload(&fixture.object[fixture.code_bytes..])?;
    input.upload(&input_bytes)?;
    output.upload(&bytes(&filled(2048 * ROWS + GUARD * 2, GUARD_BITS)?))?;
    let buffers = [&codes, &scales, &input, &output];
    let mut pairs = Vec::new();
    for pair in 0..7 {
        let order = if pair % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut times = [0.0; 2];
        let mut snapshot = None;
        for index in order {
            super::launch(context, functions[index], buffers, 2048, 0)?;
            let start = Event::new(context)?;
            let end = Event::new(context)?;
            start.record()?;
            for _ in 0..4 {
                super::enqueue(functions[index], buffers, 2048, 0)?;
            }
            end.record()?;
            end.synchronize()?;
            times[index] = f64::from(end.elapsed_since(&start)?) * 1000.0 / 4.0;
            let actual = read_output(&output, 2048 * ROWS)?;
            if let Some(expected) = &snapshot {
                ensure!(
                    actual == *expected,
                    "timed FC pipeline output differs from current C8"
                );
            } else {
                snapshot = Some(actual);
            }
        }
        pairs.push(json!({
            "pair":pair,"order":order,"control_us":times[0],"candidate_us":times[1],
            "ratio":times[1]/times[0],"exact_outputs":true,
        }));
    }
    super::check_immutable(&codes, &fixture.object[..fixture.code_bytes])?;
    super::check_immutable(&scales, &fixture.object[fixture.code_bytes..])?;
    super::check_immutable(&input, &input_bytes)?;
    context.synchronize()?;
    completion.complete();
    Ok(json!({
        "scope":"seeded synthetic current-C8 exact FC CUDA events; not model throughput",
        "tokens":2048,"iterations_per_arm":4,"pairs":pairs,
        "gate":"early performance rejection requires paired 95% upper ratio below 1; parent adjudicates",
    }))
}
