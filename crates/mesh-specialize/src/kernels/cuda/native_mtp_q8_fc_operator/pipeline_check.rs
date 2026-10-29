//! Exact current-C8 control for the inactive two-slot FC candidate.
//! This direct-launch check does not qualify production dispatch or real weights.

use super::super::{
    driver::{Buffer, Context, Function, Module},
    resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
};
use super::fixture::{Candidate, Fixture, GROUPS, K, Kind, ROWS, filled};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

mod timing;

const CONTROL: &str = "native_mtp_q8_sliced_k_fc_c8";
const PIPELINE: &str = "native_mtp_q8_sliced_k_fc_c8_pipeline";
const GUARD: usize = 128;
const GUARD_BITS: u16 = 0x5a93;
const SHAPES: [usize; 11] = [1, 2, 4, 5, 6, 7, 11, 127, 128, 129, 2048];

#[derive(Clone, Copy)]
enum Pattern {
    Signed,
    Random,
    Cancellation,
    Rounding,
}

impl Pattern {
    const fn name(self) -> &'static str {
        match self {
            Self::Signed => "signed-dense-dyadic",
            Self::Random => "seeded-random-finite-bf16-zero-scale-groups",
            Self::Cancellation => "dense-pair-cancellation",
            Self::Rounding => "dense-bf16-tie-and-neighbor",
        }
    }
}

pub(super) fn run(ptx: &str, device: i32) -> Result<Value> {
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let context = Context::new(device)?;
    ensure!(context.info().major >= 8, "FC pipeline requires SM80+");
    let module = Module::load(&context, ptx)?;
    let control = module.function(CONTROL)?;
    let pipeline = module.function(PIPELINE)?;
    let resources = [control.resources()?, pipeline.resources()?];
    ensure!(
        resources
            .iter()
            .all(|item| item.max_threads_per_block >= 256),
        "FC C8 block exceeds JIT function limit"
    );
    ensure!(
        resources[1].static_shared_bytes >= 33_792,
        "FC pipeline JIT shared storage is smaller than two staging slots"
    );
    let mut cases = Vec::new();
    for pattern in [
        Pattern::Signed,
        Pattern::Random,
        Pattern::Cancellation,
        Pattern::Rounding,
    ] {
        let fixture = make_fixture(pattern)?;
        for tokens in SHAPES {
            cases.push(run_case(
                &context,
                [&control, &pipeline],
                &fixture,
                pattern,
                tokens,
            )?);
        }
    }
    let timing = if safety {
        None
    } else {
        Some(timing::run(&context, [&control, &pipeline])?)
    };
    Ok(json!({
        "kind": "native-mtp-q8-fc-c8-pipeline-focused-v1",
        "device": context.info(), "jit_log": module.jit_log(),
        "control": CONTROL, "candidate": PIPELINE,
        "control_resources": resources[0], "candidate_resources": resources[1],
        "shape": [ROWS, K], "block": [256, 1, 1], "dynamic_shared_bytes": 0,
        "all_passed": cases.iter().all(|case| case["all_passed"] == true),
        "cases": cases, "safety_scope": safety,
        "timing": timing, "timing_omitted": safety,
        "safety_omits_numerical_checks": false,
        "gate": "every live BF16 bit equals current C8; any mismatch rejects, never CHANGED",
        "limitations": [
            "synthetic operands only; actual FC weights and captured real stem inputs NOT CHECKED",
            "proposal shapes 3/9/10/255/256/257/2047 NOT CHECKED",
            "scalar reference cannot certify tensor-core internal accumulation",
            "strict memcheck/synccheck/racecheck and model qualification are separate parent gates"
        ],
    }))
}

fn make_fixture(pattern: Pattern) -> Result<Fixture> {
    let kind = match pattern {
        Pattern::Signed | Pattern::Random | Pattern::Rounding => Kind::Dense,
        Pattern::Cancellation => Kind::Cancellation,
    };
    let mut fixture = Fixture::new(Candidate::C8, kind)?;
    match pattern {
        Pattern::Signed | Pattern::Cancellation => {}
        Pattern::Random => random_planes(&mut fixture)?,
        Pattern::Rounding => rounding_planes(&mut fixture),
    }
    Ok(fixture)
}

// Fixed integer mixing makes fixtures independent of RNG libraries and run order.
fn mix(mut word: u32) -> u32 {
    word ^= word >> 16;
    word = word.wrapping_mul(0x7feb_352d);
    word ^= word >> 15;
    word = word.wrapping_mul(0x846c_a68b);
    word ^ (word >> 16)
}

fn random_planes(fixture: &mut Fixture) -> Result<()> {
    for row in 0..ROWS {
        for group in 0..GROUPS {
            let index = row * GROUPS + group;
            let seed = mix(u32::try_from(index)? ^ 0x6d74_7038);
            let zero = index.is_multiple_of(29);
            let scale = if zero {
                0
            } else {
                0x3000_u16 + u16::try_from(seed % 0xc00)?
            };
            let offset = fixture.code_bytes + index * 2;
            fixture.object[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
            for lane in 0..32 {
                let code = if zero {
                    0
                } else {
                    mix(seed ^ u32::try_from(lane)?).to_le_bytes()[0]
                };
                fixture.object[row * K + group * 32 + lane] = code;
            }
        }
    }
    Ok(())
}

fn rounding_planes(fixture: &mut Fixture) {
    for row in 0..ROWS {
        let positive = row.is_multiple_of(2);
        for column in 0..K {
            let sign = if column >= K - 2 || column.is_multiple_of(2) {
                positive
            } else {
                !positive
            };
            fixture.object[row * K + column] = if sign { 1 } else { 255 };
        }
    }
    for scale in fixture.object[fixture.code_bytes..].as_chunks_mut::<2>().0 {
        *scale = 0x3c00_u16.to_le_bytes();
    }
}

fn input_words(fixture: &Fixture, pattern: Pattern, tokens: usize) -> Result<Vec<u16>> {
    let mut input = filled(tokens * K, 0_u16)?;
    for (token, row) in input.as_chunks_mut::<K>().0.iter_mut().enumerate() {
        match pattern {
            Pattern::Signed | Pattern::Cancellation => {
                row.copy_from_slice(&fixture.input[token % 5 * K..(token % 5 + 1) * K]);
            }
            Pattern::Random => {
                for (column, word) in row.iter_mut().enumerate() {
                    let seed = mix(u32::try_from(token * K + column)? ^ 0x1428_5319);
                    *word = 0x3d80 + u16::try_from(seed % 0x300)?;
                    *word |= u16::try_from((seed >> 16) & 0x8000)?;
                }
            }
            Pattern::Rounding => {
                row.fill(0x3f80);
                row[K - 2] = [0x3f80, 0x3f81][token % 2];
                row[K - 1] = [0x3b7f, 0x3b80, 0x3b81][token % 3];
            }
        }
    }
    Ok(input)
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn run_case(
    context: &Context,
    functions: [&Function<'_, '_>; 2],
    fixture: &Fixture,
    pattern: Pattern,
    tokens: usize,
) -> Result<Value> {
    let input_words = input_words(fixture, pattern, tokens)?;
    let input_bytes = bytes(&input_words);
    let codes = Buffer::new(context, fixture.code_bytes)?;
    let scales = Buffer::new(context, fixture.object.len() - fixture.code_bytes)?;
    let input = Buffer::new(context, input_bytes.len())?;
    let count = tokens * ROWS;
    let output = Buffer::new(context, (count + GUARD * 2) * 2)?;
    let completion = ChainCompletion::new(|| drain_chain_context(context));
    codes.upload(&fixture.object[..fixture.code_bytes])?;
    scales.upload(&fixture.object[fixture.code_bytes..])?;
    input.upload(&input_bytes)?;
    let buffers = [&codes, &scales, &input, &output];
    ensure!(
        buffers
            .iter()
            .all(|buffer| buffer.belongs_to(context) && buffer.pointer() % 16 == 0),
        "FC pipeline operand context/alignment mismatch"
    );
    let mut baseline = None;
    let mut runs = 0;
    for excess in [0, 1] {
        for poison in [0x7fc1, 0xffc2] {
            for (kind, function) in functions.iter().enumerate() {
                let mut initial = filled(count + GUARD * 2, GUARD_BITS)?;
                initial[GUARD..GUARD + count].fill(poison);
                output.upload(&bytes(&initial))?;
                for repeat in 0..2 {
                    launch(context, function, buffers, tokens, excess)?;
                    let actual = read_output(&output, count)?;
                    compare_bits(&mut baseline, &actual, tokens, kind, repeat, excess)?;
                    check_immutable(&codes, &fixture.object[..fixture.code_bytes])?;
                    check_immutable(&scales, &fixture.object[fixture.code_bytes..])?;
                    check_immutable(&input, &input_bytes)?;
                    runs += 1;
                }
            }
        }
    }
    let reference = independent(fixture, &input_words, baseline.as_deref(), pattern, tokens)?;
    let analytic = analytic_check(fixture, &input_words, baseline.as_deref(), pattern)?;
    context.synchronize()?;
    completion.complete();
    Ok(json!({
        "tokens": tokens, "fixture": pattern.name(), "all_passed": true,
        "grid": [320, tokens.div_ceil(5), 1],
        "excess_grid": [320, tokens.div_ceil(5) + 1, 1], "block": [256, 1, 1],
        "runs": runs, "live_words_per_run": count, "exact_mismatches": 0,
        "guard_words_per_run": GUARD * 2, "guard_mismatches": 0,
        "immutable_planes": ["codes", "scales", "input"], "reference": reference,
        "all_row_analytic_gate": analytic,
        "tail_tokens": tokens % 5, "input_padding_bytes": 0,
    }))
}

fn launch(
    context: &Context,
    function: &Function<'_, '_>,
    buffers: [&Buffer<'_>; 4],
    tokens: usize,
    excess: u32,
) -> Result<()> {
    enqueue(function, buffers, tokens, excess)?;
    context.synchronize()
}

fn enqueue(
    function: &Function<'_, '_>,
    buffers: [&Buffer<'_>; 4],
    tokens: usize,
    excess: u32,
) -> Result<()> {
    let mut pointers = buffers.map(Buffer::pointer);
    pointers[3] += u64::try_from(GUARD * 2)?;
    let mut tokens = u32::try_from(tokens)?;
    let grid = [320, tokens.div_ceil(5) + excess, 1];
    let mut arguments = [std::ptr::null_mut(); 5];
    for (argument, pointer) in arguments[..4].iter_mut().zip(&mut pointers) {
        *argument = std::ptr::from_mut(pointer).cast::<c_void>();
    }
    arguments[4] = std::ptr::from_mut(&mut tokens).cast::<c_void>();
    // SAFETY: [Category 8 - FFI boundary] The caller owns aligned disjoint full
    // planes and exact token input, with guarded output. Both entries share this
    // five-argument ABI, mask absent tokens and return for excess y windows.
    // The caller's armed ChainCompletion retains every buffer through drain.
    unsafe { function.launch(grid, [256, 1, 1], 0, &mut arguments) }
}

fn read_output(output: &Buffer<'_>, count: usize) -> Result<Vec<u16>> {
    let mut actual = filled((count + GUARD * 2) * 2, 0_u8)?;
    output.download(&mut actual)?;
    let words: Vec<u16> = actual
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect();
    ensure!(
        words[..GUARD]
            .iter()
            .chain(&words[GUARD + count..])
            .all(|&word| word == GUARD_BITS),
        "FC pipeline output guard changed"
    );
    Ok(words[GUARD..GUARD + count].to_vec())
}

fn compare_bits(
    baseline: &mut Option<Vec<u16>>,
    actual: &[u16],
    tokens: usize,
    kind: usize,
    repeat: usize,
    excess: u32,
) -> Result<()> {
    ensure!(
        actual.iter().all(|word| word & 0x7f80 != 0x7f80),
        "FC nonfinite output at T{tokens}"
    );
    match baseline {
        Some(expected) => {
            let mismatch = actual.iter().zip(expected.iter()).position(|(a, b)| a != b);
            if let Some(index) = mismatch {
                anyhow::bail!(
                    "FC pipeline EXACT rejected: T{tokens} entry {kind} repeat {repeat} excess {excess} token {} row {} currentC8={:#06x} actual={:#06x}",
                    index / ROWS,
                    index % ROWS,
                    expected[index],
                    actual[index]
                );
            }
        }
        None => *baseline = Some(actual.to_vec()),
    }
    Ok(())
}

fn check_immutable(buffer: &Buffer<'_>, expected: &[u8]) -> Result<()> {
    let mut actual = filled(expected.len(), 0_u8)?;
    buffer.download(&mut actual)?;
    ensure!(actual == expected, "FC pipeline read-only plane changed");
    Ok(())
}

fn analytic_check(
    fixture: &Fixture,
    input: &[u16],
    actual: Option<&[u16]>,
    pattern: Pattern,
) -> Result<bool> {
    let actual = actual.ok_or_else(|| anyhow::anyhow!("FC control snapshot absent"))?;
    for (index, &word) in actual.iter().enumerate() {
        let token = index / ROWS;
        let row = index % ROWS;
        let expected = match pattern {
            Pattern::Signed | Pattern::Random => return Ok(false),
            Pattern::Cancellation => fixture.simple_expected(token % 5, row)?,
            Pattern::Rounding => {
                let start = token * K;
                let value = f32::from_bits(u32::from(input[start + K - 2]) << 16)
                    + f32::from_bits(u32::from(input[start + K - 1]) << 16);
                Some(super::fixture::round_bf16(if row.is_multiple_of(2) {
                    value
                } else {
                    -value
                }))
            }
        };
        ensure!(
            expected == Some(word),
            "FC all-row analytic fixture rejected at output {index}"
        );
    }
    Ok(true)
}

fn independent(
    fixture: &Fixture,
    input: &[u16],
    actual: Option<&[u16]>,
    pattern: Pattern,
    tokens: usize,
) -> Result<Value> {
    if tokens != 1 && tokens != 5 {
        return Ok(json!({"checked": false, "reason": "sliced reference admits only T1/T5"}));
    }
    let expected =
        crate::native_mtp_q8_sliced_k_fc_reference::run(&fixture.object, &fixture.view, input)?;
    let actual = actual.ok_or_else(|| anyhow::anyhow!("FC control snapshot absent"))?;
    let exact = match pattern {
        Pattern::Signed | Pattern::Cancellation | Pattern::Rounding => true,
        Pattern::Random => false,
    };
    let mut mismatches = 0;
    for token in 0..tokens {
        for (selected, &row) in fixture.view.source_rows.iter().enumerate() {
            mismatches += usize::from(
                actual[token * ROWS + row]
                    != expected.output_bf16[token * fixture.view.shape[0] + selected],
            );
        }
    }
    ensure!(
        !exact || mismatches == 0,
        "FC independent exact fixture rejected at T{tokens}"
    );
    Ok(json!({
        "checked": true, "selected_rows": fixture.view.source_rows,
        "exact_fixture_gate": exact, "selected_scalar_bf16_mismatches": mismatches,
        "scheduled_f32": expected.scheduled_f32, "mathematical_f64": expected.mathematical_f64,
        "mathematical_error_bound": expected.mathematical_error_bound,
        "bound_is_gpu_tolerance": false,
        "scope": "independent scalar sliced schedule; random non-dyadic inputs diagnostic only; GPU currentC8 bit gate always exact",
    }))
}
