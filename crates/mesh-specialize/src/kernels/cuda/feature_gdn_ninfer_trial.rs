//! Small standalone check of the Ninfer-port GDN decode recurrence.
//!
//! One single-row forward at width 128 against the independent FP64-dot
//! reference, plus a repeat launch for determinism. The kernel's warp-reduced
//! dots are not bit-identical to the reference, so this checks bounded error.
//! Sized for compute-sanitizer racecheck, which cannot fit the whole model.
use super::driver::{Buffer, Context, Module};
use crate::{
    entry_reference::round_bf16,
    gdn_recurrent_reference::{self as reference, Input, Reduction, Shape},
    kernels::gdn_decode_schedule::{NINFER_BLOCK, NINFER_BLOCK_DV, NINFER_KERNEL, NINFER_WIDTH},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const STATE_TOLERANCE: f64 = 1e-5;
const OUTPUT_TOLERANCE: f64 = 1e-4;

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    let info = context.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "GDN Ninfer probe requires SM120"
    );
    let module = Module::load(&context, ptx)?;
    let cases = [(1, 1), (2, 4)]
        .into_iter()
        .map(|(key_heads, value_heads)| check_case(&context, &module, key_heads, value_heads))
        .collect::<Result<Vec<_>>>()?;
    let all_passed = cases.iter().all(|case| case["passed"] == true);
    Ok(json!({
        "all_passed": all_passed,
        "kind": "gdn-ninfer-decode-probe",
        "device": info,
        "kernel": NINFER_KERNEL,
        "resources": module.function(NINFER_KERNEL)?.resources()?,
        "tolerances": {"state_abs": STATE_TOLERANCE, "unrounded_abs": OUTPUT_TOLERANCE},
        "cases": cases,
        "scope": "synthetic single-row recurrence; bounded error against FP64-dot reference, repeat determinism",
    }))
}

struct Fixture {
    shape: Shape,
    q: Vec<f32>,
    k: Vec<f32>,
    qkv: Vec<u16>,
    beta: Vec<u16>,
    decay: Vec<f32>,
    state: Vec<f32>,
}

impl Fixture {
    fn new(key_heads: usize, value_heads: usize) -> Self {
        let width = NINFER_WIDTH;
        let channels = (2 * key_heads + value_heads) * width;
        let keys = key_heads * width;
        Self {
            shape: Shape {
                rows: 1,
                key_heads,
                value_heads,
                width,
            },
            q: (0..keys)
                .map(|i| ((i * 7 % 23) as f32 - 11.0) / 64.0)
                .collect(),
            k: (0..keys)
                .map(|i| ((i * 11 % 19) as f32 - 9.0) / 32.0)
                .collect(),
            qkv: (0..channels)
                .map(|i| round_bf16(((i * 3 % 29) as f32 - 14.0) / 8.0))
                .collect(),
            beta: (0..value_heads)
                .map(|i| round_bf16((i % 5) as f32 / 4.0))
                .collect(),
            decay: (0..value_heads).map(|i| (i % 7) as f32 / 6.0).collect(),
            state: (0..value_heads * width * width)
                .map(|i| ((i * 13 % 31) as f32 - 15.0) / 16.0)
                .collect(),
        }
    }

    fn input(&self) -> Input<'_> {
        Input {
            q: &self.q,
            k: &self.k,
            qkv: &self.qkv,
            beta: &self.beta,
            decay: &self.decay,
        }
    }
}

struct Result3 {
    output: Vec<u16>,
    unrounded: Vec<f32>,
    state: Vec<f32>,
}

fn check_case(
    context: &Context,
    module: &Module<'_>,
    key_heads: usize,
    value_heads: usize,
) -> Result<Value> {
    let fixture = Fixture::new(key_heads, value_heads);
    let expected = reference::run(
        &fixture.input(),
        &fixture.state,
        &fixture.shape,
        Reduction::WideF64,
    )?;
    let first = launch(context, module, &fixture)?;
    let second = launch(context, module, &fixture)?;
    let state_error = max_error(&first.state, &expected.state);
    let unrounded_error = max_error(&first.unrounded, &expected.unrounded);
    let finite = first
        .state
        .iter()
        .chain(&first.unrounded)
        .all(|v| v.is_finite());
    let repeat = first.output == second.output
        && bits(&first.unrounded) == bits(&second.unrounded)
        && bits(&first.state) == bits(&second.state);
    let output_words_differing = first
        .output
        .iter()
        .zip(&expected.output)
        .filter(|(a, b)| a != b)
        .count();
    let passed =
        finite && repeat && state_error <= STATE_TOLERANCE && unrounded_error <= OUTPUT_TOLERANCE;
    Ok(json!({
        "key_heads": key_heads,
        "value_heads": value_heads,
        "width": NINFER_WIDTH,
        "passed": passed,
        "finite": finite,
        "repeat_bit_identical": repeat,
        "max_state_abs_error": state_error,
        "max_unrounded_abs_error": unrounded_error,
        "output_words": first.output.len(),
        "output_words_differing_from_reference": output_words_differing,
    }))
}

fn launch(context: &Context, module: &Module<'_>, fixture: &Fixture) -> Result<Result3> {
    let shape = &fixture.shape;
    let outputs = shape.value_heads * shape.width;
    let q = upload(context, &float_bytes(&fixture.q))?;
    let k = upload(context, &float_bytes(&fixture.k))?;
    let qkv = upload(context, &word_bytes(&fixture.qkv))?;
    let beta = upload(context, &word_bytes(&fixture.beta))?;
    let decay = upload(context, &float_bytes(&fixture.decay))?;
    let state = upload(context, &float_bytes(&fixture.state))?;
    let output = upload(context, &vec![0xa5; outputs * 2])?;
    let unrounded = upload(context, &vec![0xff; outputs * 4])?;
    let mut pointers = [
        q.pointer(),
        k.pointer(),
        qkv.pointer(),
        beta.pointer(),
        decay.pointer(),
        state.pointer(),
        output.pointer(),
        unrounded.pointer(),
    ];
    let mut dims = [
        u32::try_from(shape.rows)?,
        u32::try_from(shape.key_heads)?,
        u32::try_from(shape.value_heads)?,
        u32::try_from(shape.width)?,
    ];
    let mut args = pointers
        .iter_mut()
        .map(|pointer| (pointer as *mut u64).cast::<c_void>())
        .chain(
            dims.iter_mut()
                .map(|dim| (dim as *mut u32).cast::<c_void>()),
        )
        .collect::<Vec<_>>();
    let grid = [dims[2], 1, u32::try_from(shape.width / NINFER_BLOCK_DV)?];
    let function = module.function(NINFER_KERNEL)?;
    // SAFETY: args point at live host values matching the kernel's 8 pointer and
    // 4 u32 parameters; every device buffer outlives the synchronize below.
    unsafe {
        function.launch(grid, NINFER_BLOCK, 0, &mut args)?;
    }
    context.synchronize()?;
    Ok(Result3 {
        output: words(&output, outputs)?,
        unrounded: floats(&unrounded, outputs)?,
        state: floats(&state, fixture.state.len())?,
    })
}

fn upload<'ctx>(context: &'ctx Context, bytes: &[u8]) -> Result<Buffer<'ctx>> {
    let buffer = Buffer::new(context, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn word_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(buffer: &Buffer<'_>, count: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0; count * 4];
    buffer.download(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn words(buffer: &Buffer<'_>, count: usize) -> Result<Vec<u16>> {
    let mut bytes = vec![0; count * 2];
    buffer.download(&mut bytes)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect())
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn max_error(actual: &[f32], expected: &[f32]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(f64::NAN, f64::max)
}
