//! Independent FP64 logical Q8 gate, retaining the established exact-dyadic budget.
use super::super::{
    driver::{Buffer, Context, Event, Function, Module},
    resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
};
use crate::{
    kernels::mtp_q8_prefill_schedule::FC_MMA,
    native_mtp_q8_fc_r64t128_reference::{GROUPS, K, N, Parent, run as reference},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 128;
const GUARD_BITS: u16 = 0x5a93;
const SELECTED: [usize; 16] = [
    0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 2559, 2560, 5103, 5118, 5119,
];
const PATTERNS: usize = 8;
const WARMUPS: usize = 5;
const REPETITIONS: usize = 30;

pub(super) fn run(ptx: &str, device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    ensure!(context.info().major >= 8, "FC MMA requires SM80+");
    let module = Module::load(&context, ptx)?;
    let function = module.function(FC_MMA)?;
    let resources = function.resources()?;
    ensure!(
        resources.static_shared_bytes >= 46080,
        "FC MMA shared tile too small"
    );
    ensure!(
        resources.max_threads_per_block >= 256,
        "FC MMA block exceeds limit"
    );
    let (codes, scales, inputs) = fixture()?;
    let oracle = reference(&Parent::new(&codes, &scales)?, &inputs, &SELECTED)?;
    // These signed, scaled dyadic terms and every partial sum are FP32-exact.
    // FP64 independently computes their logical dot; zero tolerance is the
    // existing FC fixture gate, not the FP64 summation bound used as a budget.
    let expected: Vec<u16> = oracle
        .mathematical_f64
        .iter()
        .map(|&value| crate::entry_reference::round_bf16(value as f32))
        .collect();
    ensure!(
        expected == oracle.output_bf16,
        "FC fixture exactness crosscheck failed"
    );
    let codes_device = Buffer::new(&context, codes.len())?;
    let scales_device = Buffer::new(&context, scales.len() * 2)?;
    codes_device.upload(&codes)?;
    scales_device.upload(&bytes(&scales))?;
    let mut cases = Vec::new();
    for tokens in [2048, 1, 2047] {
        cases.push(check_case(
            &context,
            &function,
            [&codes_device, &scales_device],
            &inputs,
            &expected,
            tokens,
        )?);
    }
    let mut after = vec![0; codes.len()];
    codes_device.download(&mut after)?;
    ensure!(after == codes, "FC code plane changed");
    after.resize(scales.len() * 2, 0);
    scales_device.download(&mut after)?;
    ensure!(after == bytes(&scales), "FC scale plane changed");
    Ok(json!({
        "kind":"native-mtp-q8-fc-mma-fp64-v1", "candidate":FC_MMA,
        "class":"CHANGED", "device":context.info(), "kernel_resources":resources,
        "all_passed":true, "cases":cases, "selected_channels":SELECTED,
        "oracle":"independent logical signed-Q8 FP64 reference; no device fragment mapping",
        "tolerance":"exact BF16 on established exact-dyadic FC fixtures; zero mismatches",
        "mathematical_error_bound_max":oracle.mathematical_error_bound.iter().copied().fold(0.0_f64, f64::max),
        "bound_is_gpu_tolerance":false,
        "scope":"operator fixture only; real-weight numerical, sanitizer, NLL and acceptance gates remain required"
    }))
}

fn fixture() -> Result<(Vec<u8>, Vec<u16>, Vec<u16>)> {
    let codes = (0..N * K)
        .map(|index| {
            Ok(
                (i8::try_from((index / K * 3 + index % K * 5 + index % K / 32) % 15)? - 7)
                    .to_ne_bytes()[0],
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let scales = (0..N * GROUPS)
        .map(|index| [0, 0x3400, 0xb800, 0x3c00, 0xc000][(index / GROUPS + index % GROUPS) % 5])
        .collect();
    let inputs = (0..PATTERNS * K)
        .map(|index| {
            [0, 0x3f00, 0xbf80, 0x4000, 0xc000][(index / K * 3 + index % K + index % K / 32) % 5]
        })
        .collect();
    Ok((codes, scales, inputs))
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn check_case(
    context: &Context,
    function: &Function<'_, '_>,
    weights: [&Buffer<'_>; 2],
    patterns: &[u16],
    expected: &[u16],
    tokens: usize,
) -> Result<Value> {
    let input_words: Vec<u16> = (0..tokens * K)
        .map(|index| patterns[index % patterns.len()])
        .collect();
    let input_bytes = bytes(&input_words);
    let input = Buffer::new(context, input_bytes.len())?;
    let count = tokens * N;
    let output = Buffer::new(context, (count + GUARD * 2) * 2)?;
    let completion = ChainCompletion::new(|| drain_chain_context(context));
    input.upload(&input_bytes)?;
    let mut baseline = Vec::new();
    for poison in [0x7fc1, 0xffc2] {
        let mut initial = vec![GUARD_BITS; count + GUARD * 2];
        initial[GUARD..GUARD + count].fill(poison);
        output.upload(&bytes(&initial))?;
        launch(function, [weights[0], weights[1], &input, &output], tokens)?;
        context.synchronize()?;
        let mut actual = vec![0; output.len()];
        output.download(&mut actual)?;
        let words: Vec<u16> = actual
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| u16::from_le_bytes(*word))
            .collect();
        ensure!(
            words[..GUARD]
                .iter()
                .chain(&words[GUARD + count..])
                .all(|&word| word == GUARD_BITS),
            "FC MMA output guard changed"
        );
        ensure!(
            words[GUARD..GUARD + count]
                .iter()
                .all(|&word| word & 0x7f80 != 0x7f80),
            "FC MMA nonfinite or unwritten output"
        );
        for token in 0..tokens {
            for (selected, &channel) in SELECTED.iter().enumerate() {
                ensure!(
                    words[GUARD + token * N + channel]
                        == expected[token % PATTERNS * SELECTED.len() + selected],
                    "FC MMA FP64 mismatch at token {token}, channel {channel}"
                );
            }
        }
        if baseline.is_empty() {
            baseline = actual;
        } else {
            ensure!(baseline == actual, "FC MMA repeated output differs");
        }
    }
    let mut after = vec![0; input.len()];
    input.download(&mut after)?;
    ensure!(after == input_bytes, "FC MMA input changed");
    let median_event_us = timing(
        context,
        function,
        [weights[0], weights[1], &input, &output],
        tokens,
    )?;
    completion.complete();
    Ok(
        json!({"tokens":tokens, "all_passed":true, "oracle_values":tokens * SELECTED.len(),
        "finite_values_per_run":count, "repeats":2, "guards":GUARD * 2, "exact_mismatches":0,
        "median_event_us":median_event_us}),
    )
}

fn timing(
    context: &Context,
    function: &Function<'_, '_>,
    buffers: [&Buffer<'_>; 4],
    tokens: usize,
) -> Result<f64> {
    for _ in 0..WARMUPS {
        launch(function, buffers, tokens)?;
    }
    context.synchronize()?;
    let (start, end) = (Event::new(context)?, Event::new(context)?);
    let mut samples = [0.0; REPETITIONS];
    for sample in &mut samples {
        start.record()?;
        launch(function, buffers, tokens)?;
        end.record()?;
        end.synchronize()?;
        *sample = f64::from(end.elapsed_since(&start)?) * 1000.0;
    }
    samples.sort_by(f64::total_cmp);
    Ok((samples[(REPETITIONS - 1) / 2] + samples[REPETITIONS / 2]) * 0.5)
}

fn launch(function: &Function<'_, '_>, buffers: [&Buffer<'_>; 4], tokens: usize) -> Result<()> {
    let mut pointers = buffers.map(Buffer::pointer);
    pointers[3] += u64::try_from(GUARD * 2)?;
    let mut tokens = u32::try_from(tokens)?;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|pointer| std::ptr::from_mut(pointer).cast())
        .collect();
    args.push(std::ptr::from_mut(&mut tokens).cast());
    // SAFETY: Full parent planes, exact input extent, aligned guarded output and
    // an armed completion drain uphold the candidate's five-argument ABI.
    unsafe { function.launch([80, tokens.div_ceil(128), 1], [256, 1, 1], 0, &mut args) }
}
