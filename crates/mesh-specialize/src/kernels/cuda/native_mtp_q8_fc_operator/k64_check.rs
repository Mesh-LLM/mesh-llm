use super::super::{
    driver::{Buffer, Context, Event, Function, Module},
    resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
};
use crate::kernels::mtp_q8_prefill_schedule::{FC_K64, FC_WIDE};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const WIDTH: usize = 10_240;
const ROWS: usize = 5_120;
const GROUPS: usize = WIDTH / 32;
const GUARD: usize = 128;
const GUARD_BITS: u16 = 0x5a93;

pub(super) fn run(ptx: &str, device: i32) -> Result<Value> {
    run_entry(ptx, device, FC_K64)
}

pub(super) fn run_entry(ptx: &str, device: i32, entry: &str) -> Result<Value> {
    let context = Context::new(device)?;
    ensure!(context.info().major >= 8, "FC K64 requires BF16 MMA");
    let module = Module::load(&context, ptx)?;
    let baseline = module.function(FC_WIDE)?;
    let window = module.function("native_mtp_q8_sliced_k_fc_c8")?;
    let candidate = module.function(entry)?;
    let resources = candidate.resources()?;
    ensure!(
        resources.static_shared_bytes >= 20_992,
        "FC K64 shared extent too small"
    );
    ensure!(
        resources.max_threads_per_block >= 256,
        "FC K64 block exceeds limit"
    );
    let mut cases = Vec::new();
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    for tokens in [6, 127, 128, 129, 2048] {
        cases.push(compare(
            &context,
            [&baseline, &candidate, &window],
            tokens,
            entry == "native_mtp_q8_fc_vector_k64" && !safety,
        )?);
    }
    Ok(json!({
        "kind": "native-mtp-q8-fc-k64-focused-v1",
        "device": context.info(), "kernel_resources": resources,
        "baseline": FC_WIDE, "candidate": entry,
        "current_default_control": "native_mtp_q8_sliced_k_fc_c8",
        "current_default_resources": window.resources()?,
        "all_passed": cases.iter().all(|case| case["all_passed"] == true),
        "cases": cases,
        "timing_disabled_for_safety": safety,
        "scope": "dense signed dyadic FC operator fixtures, guarded exact outputs and baseline bit identity; not model quality or throughput",
    }))
}

fn words(bytes: &[u16]) -> Vec<u8> {
    bytes.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn compare(
    context: &Context,
    functions: [&Function<'_, '_>; 3],
    tokens: usize,
    measure: bool,
) -> Result<Value> {
    let codes = Buffer::new(context, ROWS * WIDTH)?;
    let scales = Buffer::new(context, ROWS * GROUPS * 2)?;
    let input = Buffer::new(context, tokens * WIDTH * 2)?;
    let count = tokens * ROWS;
    let extent = (count + GUARD * 2) * 2;
    let output = Buffer::new(context, extent)?;
    let completion = ChainCompletion::new(|| drain_chain_context(context));
    let code_bytes: Vec<u8> = (0..ROWS * WIDTH)
        .map(|index| {
            let magnitude = [1_i8, 2, 3, 4, 5, 6, 7][index / WIDTH % 7];
            if (index % WIDTH).is_multiple_of(2) {
                magnitude
            } else {
                -magnitude
            }
            .to_ne_bytes()[0]
        })
        .collect();
    let scale_words: Vec<u16> = (0..ROWS * GROUPS)
        .map(|index| {
            let sign = if (index / GROUPS).is_multiple_of(2) {
                0
            } else {
                0x8000
            };
            sign | if (index % GROUPS).is_multiple_of(2) {
                0x3c00
            } else {
                0x3800
            }
        })
        .collect();
    let input_words: Vec<u16> = (0..tokens * WIDTH)
        .map(|index| {
            let positive = ((index % WIDTH) + index / WIDTH).is_multiple_of(2);
            let magnitude = [0x3f00, 0x3f80, 0x3fc0][index / WIDTH % 3];
            magnitude | if positive { 0 } else { 0x8000 }
        })
        .collect();
    codes.upload(&code_bytes)?;
    scales.upload(&words(&scale_words))?;
    input.upload(&words(&input_words))?;
    let mut input_check = vec![0; input_words.len() * 2];
    let mut snapshots = Vec::new();
    for poison in [0x7fc1, 0xffc2] {
        for (kind, function) in functions.iter().enumerate() {
            let mut initial = vec![GUARD_BITS; count + GUARD * 2];
            initial[GUARD..GUARD + count].fill(poison);
            output.upload(&words(&initial))?;
            for _ in 0..2 {
                launch(
                    function,
                    [&codes, &scales, &input, &output],
                    tokens,
                    kind == 2,
                )?;
                context.synchronize()?;
                let mut actual = vec![0; extent];
                output.download(&mut actual)?;
                let actual: Vec<u16> = actual
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| u16::from_le_bytes(*pair))
                    .collect();
                ensure!(
                    actual[..GUARD]
                        .iter()
                        .chain(&actual[GUARD + count..])
                        .all(|&word| word == GUARD_BITS),
                    "FC guard changed"
                );
                for (index, &word) in actual[GUARD..GUARD + count].iter().enumerate() {
                    let positive = ((index / ROWS) + index % ROWS).is_multiple_of(2);
                    let magnitude = 3840.0
                        * f32::from(u8::try_from(index % ROWS % 7 + 1)?)
                        * f32::from(u8::try_from(index / ROWS % 3 + 1)?);
                    let expected = crate::entry_reference::round_bf16(if positive {
                        magnitude
                    } else {
                        -magnitude
                    });
                    ensure!(
                        word == expected,
                        "FC exact dyadic output mismatch at {index}"
                    );
                }
                snapshots.push(actual);
            }
        }
    }
    ensure!(
        snapshots.windows(2).all(|pair| pair[0] == pair[1]),
        "FC K64 differs from baseline or repeated run"
    );
    input.download(&mut input_check)?;
    ensure!(input_check == words(&input_words), "FC input changed");
    let timing = if measure {
        Some(paired_timing(
            context,
            functions,
            [&codes, &scales, &input, &output],
            tokens,
        )?)
    } else {
        None
    };
    context.synchronize()?;
    completion.complete();
    Ok(
        json!({"tokens":tokens,"all_passed":true,"runs":snapshots.len(),
        "live_words_per_run":count,"guard_words_per_run":GUARD*2,"timing":timing}),
    )
}

fn paired_timing(
    context: &Context,
    functions: [&Function<'_, '_>; 3],
    buffers: [&Buffer<'_>; 4],
    tokens: usize,
) -> Result<Value> {
    let mut pairs = Vec::new();
    for pair in 0..7 {
        let order = if pair % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
        let mut times = [0.0; 3];
        for index in order {
            launch(functions[index], buffers, tokens, index == 2)?;
            context.synchronize()?;
            let start = Event::new(context)?;
            let end = Event::new(context)?;
            start.record()?;
            for _ in 0..4 {
                launch(functions[index], buffers, tokens, index == 2)?;
            }
            end.record()?;
            end.synchronize()?;
            times[index] = f64::from(end.elapsed_since(&start)?) * 1000.0 / 4.0;
        }
        pairs.push(
            json!({"pair":pair,"order":order,"baseline_us":times[0],"candidate_us":times[1],
                "current_window_us":times[2]}),
        );
    }
    Ok(
        json!({"scope":"synthetic exact dyadic FC CUDA events; not model throughput","iterations":4,"pairs":pairs}),
    )
}

fn launch(
    function: &Function<'_, '_>,
    buffers: [&Buffer<'_>; 4],
    tokens: usize,
    window: bool,
) -> Result<()> {
    let mut pointers = buffers.map(Buffer::pointer);
    pointers[3] += u64::try_from(GUARD * 2)?;
    let mut tokens = u32::try_from(tokens)?;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|value| std::ptr::from_mut(value).cast())
        .collect();
    args.push(std::ptr::from_mut(&mut tokens).cast());
    // SAFETY: Full parent planes, exact token input and guarded output remain owned
    // through the caller's armed whole-context drain. The five-argument ABI is shared.
    let grid = if window {
        [320, tokens.div_ceil(5), 1]
    } else {
        [80, tokens.div_ceil(128), 1]
    };
    unsafe { function.launch(grid, [256, 1, 1], 0, &mut args) }
}
