//! Guarded independent arithmetic check, not old/new exact qualification or timing.
use super::driver::{Buffer, Context, Function, Module};
use crate::{
    entry_reference::{bf16_to_f32, round_bf16},
    kernels::verify_gdn_conv_arithmetic::{BLOCK, KERNEL, reference},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
const CHANNELS: usize = 10240;

struct Region<'a> {
    buffer: Buffer<'a>,
    bytes: usize,
}

impl<'a> Region<'a> {
    fn new(context: &'a Context, bytes: &[u8]) -> Result<Self> {
        let mut data = vec![0xa5; GUARD];
        data.extend_from_slice(bytes);
        data.resize(data.len() + GUARD, 0xa5);
        let buffer = Buffer::new(context, data.len())?;
        buffer.upload(&data)?;
        Ok(Self {
            buffer,
            bytes: bytes.len(),
        })
    }

    fn pointer(&self) -> u64 {
        self.buffer.pointer() + GUARD as u64
    }

    fn read(&self) -> Result<Vec<u8>> {
        let mut data = vec![0; self.bytes + 2 * GUARD];
        self.buffer.download(&mut data)?;
        ensure!(
            data[..GUARD]
                .iter()
                .chain(&data[GUARD + self.bytes..])
                .all(|&v| v == 0xa5),
            "FP32-window guard overwritten"
        );
        Ok(data[GUARD..GUARD + self.bytes].to_vec())
    }
}

fn launch(function: &Function<'_, '_>, regions: &[Region<'_>; 8], rows: usize) -> Result<()> {
    let mut words = regions.each_ref().map(Region::pointer);
    let mut scalars = [u32::try_from(rows)?, u32::try_from(CHANNELS)?];
    let mut args: Vec<*mut c_void> = words
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    args.extend(scalars.iter_mut().map(|v| std::ptr::from_mut(v).cast()));
    // SAFETY: Exact ten-argument ABI, disjoint guarded allocations of the declared
    // extents, matching channel grid, and caller synchronizes before reading/dropping.
    unsafe {
        function.launch(
            [u32::try_from(CHANNELS / BLOCK)?, 1, 1],
            [64, 1, 1],
            0,
            &mut args,
        )
    }
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| u16::from_le_bytes([v[0], v[1]]))
        .collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
        .collect()
}

fn case(context: &Context, function: &Function<'_, '_>, name: &str, rows: usize) -> Result<Value> {
    let (input, weight, history) = reference::fixture(name, rows, CHANNELS);
    let expected = reference::run(&input, &weight, &history, rows, CHANNELS)?;
    let input_bytes: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let weight_bytes: Vec<_> = weight.iter().flat_map(|v| v.to_le_bytes()).collect();
    let history_bytes: Vec<_> = history.iter().flat_map(|v| v.to_le_bytes()).collect();
    let output_bytes = rows * CHANNELS * 2;
    let regions = [
        Region::new(context, &input_bytes)?,
        Region::new(context, &weight_bytes)?,
        Region::new(context, &history_bytes)?,
        Region::new(context, &vec![0xa5; history_bytes.len()])?,
        Region::new(context, &vec![0xa5; output_bytes])?,
        Region::new(context, &vec![0xa5; output_bytes])?,
        Region::new(context, &vec![0xa5; output_bytes * 2])?,
        Region::new(context, &vec![0xa5; output_bytes * 2])?,
    ];
    launch(function, &regions, rows)?;
    context.synchronize()?;
    let data: Vec<_> = regions.iter().map(Region::read).collect::<Result<_>>()?;
    ensure!(
        data[0] == input_bytes && data[1] == weight_bytes,
        "FP32-window input modified"
    );
    let history_exact = words(&data[2]) == expected.history;
    let prehistory_exact = data[3] == history_bytes;
    let record_exact = words(&data[4]) == expected.record;
    let (output, convolution, activated) = (words(&data[5]), floats(&data[6]), floats(&data[7]));
    let (mut numerical, mut rounding, mut fma_mismatches) = (0, 0, 0);
    let (mut max_conv, mut max_silu, mut full_activation_error) = (0.0_f64, 0.0_f32, 0.0_f32);
    for i in 0..input.len() {
        let c = convolution[i];
        let a = activated[i];
        let oracle_silu = crate::causal_conv4_reference::silu(c);
        let ce = (f64::from(c) - expected.wide[i]).abs();
        let se = (a - oracle_silu).abs();
        max_conv = max_conv.max(ce);
        max_silu = max_silu.max(se);
        full_activation_error = full_activation_error.max((a - expected.activated[i]).abs());
        numerical += usize::from(
            !c.is_finite()
                || !a.is_finite()
                || !bf16_to_f32(output[i]).is_finite()
                || ce > 1e-6 + 2e-6 * expected.absolute_sums[i]
                || se > 2e-6 + 2e-6 * oracle_silu.abs(),
        );
        rounding += usize::from(output[i] != round_bf16(a));
        fma_mismatches += usize::from(c.to_bits() != expected.convolution[i].to_bits());
    }
    let passed = history_exact
        && prehistory_exact
        && record_exact
        && numerical == 0
        && rounding == 0
        && fma_mismatches == 0;
    Ok(
        json!({"case":name,"rows":rows,"channels":CHANNELS,"all_passed":passed,
        "guards":true,"input_unchanged":true,"history_exact":history_exact,
        "prehistory_exact":prehistory_exact,"record_exact":record_exact,
        "numerical_mismatches":numerical,"rounding_mismatches":rounding,
        "fp32_fma_bit_mismatches":fma_mismatches,"convolution_max_abs_error":max_conv,
        "silu_max_abs_error":max_silu,"full_scalar_activation_max_abs_error":full_activation_error}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    ensure!(
        ptx.contains(".target sm_120a"),
        "FP32-window probe must target sm_120a"
    );
    let context = Context::new(device)?;
    let info = context.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "FP32-window probe requires SM120"
    );
    let module = Module::load(&context, ptx)?;
    let function = module.function(KERNEL)?;
    let mut cases = Vec::new();
    for rows in 2..=3 {
        for name in reference::CASES {
            cases.push(case(&context, &function, name, rows)?);
        }
    }
    let passed = cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"schema_version":1,"kind":"gdn-verify-fp32-window-check","classification":"CHANGED",
        "kernel":KERNEL,"device":info,"resources":function.resources()?,"cases":cases,
        "all_passed":passed,"convolution_tolerance":"1e-6 + 2e-6 * sum(abs(products))",
        "silu_tolerance":"2e-6 + 2e-6 * abs(f64 SiLU of FP32 GPU convolution)",
        "model_correctness":null,"model_performance":null}),
    )
}
