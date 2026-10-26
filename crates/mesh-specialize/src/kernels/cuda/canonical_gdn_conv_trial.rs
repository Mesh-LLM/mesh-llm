//! Synthetic operator qualification only. CPU oracle and actual GPU M1 control are separate.
use super::driver::{Buffer, Context, Function, Module};
use crate::{
    entry_reference::{bf16_to_f32, round_bf16},
    kernels::canonical_gdn_conv::{self as contract, reference},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
mod control;
use control::ordinary_control;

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
        self.buffer.pointer() + 64
    }
    fn read(&self) -> Result<Vec<u8>> {
        let mut data = vec![0; self.bytes + 2 * GUARD];
        self.buffer.download(&mut data)?;
        ensure!(
            data[..GUARD]
                .iter()
                .chain(&data[GUARD + self.bytes..])
                .all(|&v| v == 0xa5),
            "canonical convolution guard overwritten"
        );
        Ok(data[GUARD..GUARD + self.bytes].to_vec())
    }
}

fn bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn words(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|v| u16::from_le_bytes(*v))
        .collect()
}
fn floats(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect()
}
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// # Safety
/// Caller guarantees that ordered device pointers, scalar types, launch dimensions,
/// extents, disjointness and lifetimes satisfy the selected function's documented ABI.
unsafe fn launch(
    function: &Function<'_, '_>,
    pointers: &[u64],
    scalars: &[u32],
    grid: u32,
    threads: u32,
) -> Result<()> {
    let mut pointers = pointers.to_vec();
    let mut scalars = scalars.to_vec();
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .chain(scalars.iter_mut().map(|p| std::ptr::from_mut(p).cast()))
        .collect();
    // SAFETY: Caller guarantees the selected ABI and allocation lifetime contract.
    unsafe { function.launch([grid, 1, 1], [threads, 1, 1], 0, &mut args) }
}

struct Observation {
    data: Vec<Vec<u8>>,
}

fn candidate(
    context: &Context,
    module: &Module<'_>,
    input: &[f32],
    weight: &[u16],
    history: &[u16],
    rows: usize,
    channels: usize,
) -> Result<Observation> {
    let grid = contract::grid(rows, channels)?;
    let raw: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let weights = bytes(weight);
    let old = bytes(history);
    let elements = rows * channels;
    let regions = [
        Region::new(context, &raw)?,
        Region::new(context, &weights)?,
        Region::new(context, &old)?,
        Region::new(context, &vec![0xa5; old.len()])?,
        Region::new(context, &vec![0xa5; elements * 2])?,
        Region::new(context, &vec![0xa5; elements * 2])?,
        Region::new(context, &vec![0xa5; elements * 4])?,
        Region::new(context, &vec![0xa5; elements * 4])?,
    ];
    let function = module.function(contract::KERNEL)?;
    // SAFETY: Eight disjoint guarded buffers cover the validated shape. Exact ABI
    // is eight u64 pointers then rows/channels u32; all remain live through sync.
    unsafe {
        launch(
            &function,
            &regions.each_ref().map(Region::pointer),
            &[u32::try_from(rows)?, u32::try_from(channels)?],
            grid,
            64,
        )?;
    }
    context.synchronize()?;
    let data = regions
        .iter()
        .map(Region::read)
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        data[0] == raw && data[1] == weights,
        "canonical input/weights modified"
    );
    ensure!(data[3] == old, "canonical prehistory not exact");
    Ok(Observation { data })
}

fn oracle_case(
    context: &Context,
    module: &Module<'_>,
    name: &str,
    rows: usize,
    channels: usize,
) -> Result<Value> {
    let (input, weight, history) = reference::fixture(name, rows, channels);
    let expected = reference::run(&input, &weight, &history, rows, channels)?;
    let got = candidate(context, module, &input, &weight, &history, rows, channels)?;
    let repeat = candidate(context, module, &input, &weight, &history, rows, channels)?;
    let convolution = floats(&got.data[6]);
    let activated = floats(&got.data[7]);
    let output = words(&got.data[5]);
    let mut numerical = 0;
    let mut rounding = 0;
    let (mut max_conv, mut max_silu) = (0.0_f64, 0.0_f32);
    for i in 0..input.len() {
        let silu = crate::causal_conv4_reference::silu(convolution[i]);
        let ce = (f64::from(convolution[i]) - expected.wide[i]).abs();
        let se = (activated[i] - silu).abs();
        max_conv = max_conv.max(ce);
        max_silu = max_silu.max(se);
        numerical += usize::from(
            !convolution[i].is_finite()
                || !activated[i].is_finite()
                || !bf16_to_f32(output[i]).is_finite()
                || ce > 1e-6 + 2e-6 * expected.absolute_sums[i]
                || se > 2e-6 + 2e-6 * silu.abs(),
        );
        rounding += usize::from(output[i] != round_bf16(activated[i]));
    }
    let exact = bits(&convolution) == bits(&expected.convolution)
        && words(&got.data[2]) == expected.history
        && words(&got.data[4]) == expected.record;
    let wrong = reference::fp32_window(&input, &weight, &history, rows, channels);
    let differences = bits(&wrong)
        .iter()
        .zip(bits(&convolution))
        .filter(|(a, b)| **a != *b)
        .count();
    let discriminate = name != "lowbits" || rows == 1 || differences > 0;
    Ok(
        json!({"case":name,"rows":rows,"channels":channels,"cpu_exact_fma_and_persistence":exact,
        "numerical_mismatches":numerical,"rounding_mismatches":rounding,"guards":true,
        "input_weight_immutable":true,"prehistory_exact":true,"repeat_exact":got.data == repeat.data,
        "fp32_window_raw_differences":differences,"discriminates_wrong_contract":discriminate,
        "max_convolution_fp64_error":max_conv,"max_silu_error":max_silu,
        "raw_diagnostic_bits_by_row":convolution.chunks_exact(channels).map(|r| bits(&r[..channels.min(8)])).collect::<Vec<_>>(),
        "activated_diagnostic_bits_by_row":activated.chunks_exact(channels).map(|r| bits(&r[..channels.min(8)])).collect::<Vec<_>>(),
        "passed":exact && numerical == 0 && rounding == 0 && discriminate && got.data == repeat.data}),
    )
}

fn prefix_controls(context: &Context, module: &Module<'_>) -> Result<Value> {
    let (input, weights, old) = reference::fixture("random", 5, 65);
    let full = candidate(context, module, &input, &weights, &old, 5, 65)?;
    let joined: Vec<_> = bytes(&old).iter().chain(&full.data[4]).copied().collect();
    let mut prefixes = Vec::new();
    for prefix in 1..=5 {
        let short = candidate(
            context,
            module,
            &input[..prefix * 65],
            &weights,
            &old,
            prefix,
            65,
        )?;
        let history_exact = short.data[2] == joined[prefix * 130..(prefix + 3) * 130];
        let records_exact = short.data[4] == full.data[4][..prefix * 130];
        let outputs_exact = short.data[5] == full.data[5][..prefix * 130]
            && short.data[6] == full.data[6][..prefix * 260]
            && short.data[7] == full.data[7][..prefix * 260];
        prefixes.push(json!({"prefix":prefix,"fold_history_exact":history_exact,
            "records_exact":records_exact,"outputs_and_diagnostics_exact":outputs_exact,
            "passed":history_exact && records_exact && outputs_exact}));
    }
    Ok(json!({"passed":prefixes.iter().all(|p| p["passed"] == true),"prefixes":prefixes}))
}

/// Parent must register this module and both device entries in its PTX unit.
pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    let module = Module::load(&context, ptx)?;
    let prefix_controls = prefix_controls(&context, &module)?;
    let mut cpu_oracle_cases = Vec::new();
    let mut actual_gpu_controls = Vec::new();
    for rows in 1..=5 {
        for channels in [1, 65, 10240] {
            for name in reference::CASES {
                cpu_oracle_cases.push(oracle_case(&context, &module, name, rows, channels)?);
            }
        }
        actual_gpu_controls.push(ordinary_control(&context, &module, rows)?);
    }
    let passed = prefix_controls["passed"] == true
        && cpu_oracle_cases
            .iter()
            .chain(&actual_gpu_controls)
            .all(|c| c["passed"] == true);
    Ok(
        json!({"schema_version":1,"kind":"synthetic-canonical-gdn-conv","device":context.info(),
        "kernel":contract::KERNEL,"resources":module.function(contract::KERNEL)?.resources()?,
        "cpu_oracle_cases":cpu_oracle_cases,"actual_gpu_controls":actual_gpu_controls,"prefix_controls":prefix_controls,
        "all_passed":passed,"convolution_tolerance":"1e-6 + 2e-6 * sum(abs(products))",
        "silu_tolerance":"2e-6 + 2e-6 * abs(f64 SiLU of FP32 GPU convolution)",
        "timing":null,"runtime_identity":null,"model_performance":null}),
    )
}
