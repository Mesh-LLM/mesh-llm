//! Independent CPU arithmetic reference; no device helper imports.

#[path = "fp8_add_k17408_loads_first/codec.rs"]
mod codec;
#[path = "fp8_add_k17408_loads_first/fixtures.rs"]
pub mod fixtures;
#[cfg(test)]
#[path = "fp8_add_k17408_loads_first/tests.rs"]
mod tests;

use codec::{bf16, e4m3, round_bf16};

pub const K: usize = 17408;

#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub input: &'a [u16],
    pub weight: &'a [u8],
    pub scale: &'a [u16],
    pub residual: &'a [u16],
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Nonfinite,
}

#[derive(Debug)]
pub struct Output {
    pub totals: Vec<f32>,
    pub fused: Vec<f32>,
    pub bf16: Vec<u16>,
}

fn validate(inputs: Inputs<'_>) -> Result<(), Error> {
    let n = inputs.scale.len();
    if n == 0
        || inputs.input.len() != K
        || inputs.residual.len() != n
        || n.checked_mul(K) != Some(inputs.weight.len())
    {
        return Err(Error::Shape);
    }
    if inputs
        .input
        .iter()
        .chain(inputs.scale)
        .chain(inputs.residual)
        .any(|&bits| !bf16(bits).is_finite())
        || inputs.weight.iter().any(|code| code & 0x7f == 0x7f)
    {
        return Err(Error::Nonfinite);
    }
    Ok(())
}

/// Exact FP32 schedule model, not a mathematical-dot oracle. Phase order is
/// 0..68; each lane owns eight columns/phase, element modulo four selects a
/// chain. Chain sums start at +0, then simultaneous DOWN levels 16,8,4,2,1.
pub fn exact(inputs: Inputs<'_>) -> Result<Output, Error> {
    validate(inputs)?;
    let mut totals = Vec::with_capacity(inputs.scale.len());
    for row in inputs.weight.as_chunks::<K>().0 {
        let mut chains = [[0.0_f32; 4]; 32];
        for phase in 0..68 {
            for (lane, lane_chains) in chains.iter_mut().enumerate() {
                for element in 0..8 {
                    let column = phase * 256 + lane * 8 + element;
                    let chain = &mut lane_chains[element % 4];
                    *chain = e4m3(row[column]).mul_add(bf16(inputs.input[column]), *chain);
                }
            }
        }
        let mut lanes = chains.map(|values| values.into_iter().fold(0.0_f32, |sum, v| sum + v));
        for offset in [16, 8, 4, 2, 1] {
            let before = lanes;
            for lane in 0..32 {
                let partner = if lane + offset < 32 {
                    lane + offset
                } else {
                    lane
                };
                lanes[lane] = before[lane] + before[partner];
            }
        }
        totals.push(lanes[0]);
    }
    let fused: Vec<_> = totals
        .iter()
        .zip(inputs.scale)
        .zip(inputs.residual)
        .map(|((&total, &scale), &residual)| total.mul_add(bf16(scale), bf16(residual)))
        .collect();
    let output = fused.iter().copied().map(round_bf16).collect();
    Ok(Output {
        totals,
        fused,
        bf16: output,
    })
}

/// Independent sequential FP64 dot, scaled and residual-added in FP64, then
/// rounded to FP32 and BF16. Cancellation may differ from `exact`; that is
/// diagnostic evidence, never a reason to relax exact-control bit checks.
pub fn oracle(inputs: Inputs<'_>) -> Result<Vec<u16>, Error> {
    validate(inputs)?;
    Ok(inputs
        .weight
        .as_chunks::<K>()
        .0
        .iter()
        .zip(inputs.scale)
        .zip(inputs.residual)
        .map(|((row, &scale), &residual)| {
            let dot = row
                .iter()
                .zip(inputs.input)
                .fold(0.0_f64, |sum, (&code, &value)| {
                    sum + f64::from(e4m3(code)) * f64::from(bf16(value))
                });
            let sum = dot.mul_add(f64::from(bf16(scale)), f64::from(bf16(residual)));
            // Required IEEE FP64-to-FP32 rounding, not an integer/unit conversion.
            round_bf16(sum as f32)
        })
        .collect())
}
