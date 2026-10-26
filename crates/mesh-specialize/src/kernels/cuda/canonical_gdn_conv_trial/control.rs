//! Actual ordinary fused GPU convolution control, distinct from the host oracle.
use super::{Context, Module, Region, Value, bf16_to_f32, bytes, candidate, launch, round_bf16};
use anyhow::{Result, ensure};
use serde_json::json;

/// Actual ordinary fused projection, with one nonzero K operand. The raw projection
/// is exactly BF16 activation * BF16 scale, so shared canonical raw inputs need no
/// projection emulation or tolerance. E4M3 0x38 is exactly 1.0. All other K terms
/// are zero. This exercises the real Channel::convolve::<true> through its entry.
pub(super) fn ordinary_control(
    context: &Context,
    module: &Module<'_>,
    rows: usize,
) -> Result<Value> {
    const N: usize = 64;
    const K: usize = 256;
    let scale = 1.0078125_f32;
    let mut raw = Vec::new();
    let mut activations = Vec::new();
    for row in 0..rows {
        let value = 1.0078125 + f32::from(u16::try_from(row)?) / 128.0;
        let mut a = vec![0; K];
        a[0] = round_bf16(value);
        activations.push(bytes(&a));
        raw.extend(std::iter::repeat_n(value * scale, N));
    }
    let mut weight = vec![0; N * K];
    for channel in 0..N {
        weight[channel * K] = 0x38;
    }
    let conv: Vec<_> = (0..4 * N)
        .map(|i| round_bf16([0.5, -1.0, 1.0, 0.5][i / N]))
        .collect();
    let history = vec![0x3e80; 3 * N];
    let candidate = candidate(context, module, &raw, &conv, &history, rows, N)?;
    let fixed = [
        weight,
        bytes(&[round_bf16(scale); N]),
        bytes(&conv),
        bytes(&history),
        vec![0xa5; 2 * N],
        vec![0; 2 * K],
        bytes(&[0x3f80; 2]),
        vec![0xa5; 4],
    ];
    let buffers = fixed
        .iter()
        .map(|v| Region::new(context, v))
        .collect::<Result<Vec<_>>>()?;
    let function = module.function("fp8_a16_gdn_conv_decode_ninfer_silu")?;
    let mut outputs = Vec::new();
    for activation in &activations {
        let input = Region::new(context, activation)?;
        let pointers = [
            input.pointer(),
            buffers[0].pointer(),
            buffers[1].pointer(),
            buffers[2].pointer(),
            buffers[3].pointer(),
            buffers[4].pointer(),
            buffers[5].pointer(),
            buffers[6].pointer(),
            buffers[7].pointer(),
        ];
        // SAFETY: Ordinary ABI has nine pointers then N/K/Z u32. K=256, N=64,
        // Z=2; padded Z weights, input alignment 64, disjoint guarded live buffers.
        unsafe {
            launch(&function, &pointers, &[64, 256, 2], 5, 256)?;
        }
        context.synchronize()?;
        ensure!(input.read()? == *activation, "ordinary input modified");
        outputs.extend(buffers[4].read()?);
    }
    let data = buffers
        .iter()
        .map(Region::read)
        .collect::<Result<Vec<_>>>()?;
    for i in [0, 1, 2, 5, 6] {
        ensure!(data[i] == fixed[i], "ordinary immutable operand modified");
    }
    let output_exact = outputs == candidate.data[5];
    let history_exact = data[3] == candidate.data[2];
    ensure!(
        raw.iter()
            .any(|&v| round_bf16(v) != 0 && bf16_to_f32(round_bf16(v)).to_bits() != v.to_bits()),
        "ordinary control must retain non-BF16 projection lowbits"
    );
    Ok(
        json!({"rows":rows,"control":"actual GPU fp8_a16_gdn_conv_decode_ninfer_silu",
        "raw_operand_construction":"one nonzero K term, exact BF16 activation times BF16 scale",
        "cpu_control":false,"guards":true,"immutable_operands":true,
        "output_bf16_exact":output_exact,"history_bf16_exact":history_exact,
        "passed":output_exact && history_exact}),
    )
}
