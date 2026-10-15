//! Independent native-layout arithmetic checks, not a GPU exp2 bit oracle.

#[path = "nvfp4_swiglu_loads_first/oracle.rs"]
mod oracle;
#[cfg(test)]
#[path = "nvfp4_swiglu_loads_first/tests.rs"]
mod tests;

#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub inverse: f32,
}

pub struct Input<'a> {
    pub activation: &'a [u16],
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub channels: usize,
    pub width: usize,
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Shape,
    Extent,
    Nonfinite,
    Inverse,
}

#[derive(Debug)]
pub struct Channel {
    pub gate_fp32: f32,
    pub up_fp32: f32,
    pub gate_fp64: f64,
    pub up_fp64: f64,
    pub gate_absolute_sum: f64,
    pub up_absolute_sum: f64,
    pub activation_fp64: f64,
}

/// Independent four-chain FP32 schedule plus a serial FP64 accuracy oracle.
/// GPU `ex2.approx.f32` must be checked against the baseline on the same device.
pub fn run(input: &Input<'_>) -> Result<Vec<Channel>, Error> {
    validate(input)?;
    Ok((0..input.channels)
        .map(|channel| {
            let (gate_fp32, gate_fp64, gate_absolute_sum) = oracle::dot(input, input.gate, channel);
            let (up_fp32, up_fp64, up_absolute_sum) = oracle::dot(input, input.up, channel);
            let exponential = (-gate_fp64.abs()).exp();
            let sigmoid = if gate_fp64 >= 0.0 {
                1.0 / (1.0 + exponential)
            } else {
                exponential / (1.0 + exponential)
            };
            Channel {
                gate_fp32,
                up_fp32,
                gate_fp64,
                up_fp64,
                gate_absolute_sum,
                up_absolute_sum,
                activation_fp64: gate_fp64 * sigmoid * up_fp64,
            }
        })
        .collect())
}

fn validate(input: &Input<'_>) -> Result<(), Error> {
    if !(1..=32768).contains(&input.channels)
        || !(64..=32768).contains(&input.width)
        || !input.width.is_multiple_of(64)
    {
        return Err(Error::Shape);
    }
    if input.activation.len() != input.width {
        return Err(Error::Extent);
    }
    if input
        .activation
        .iter()
        .any(|&bits| !f32::from_bits(u32::from(bits) << 16).is_finite())
    {
        return Err(Error::Nonfinite);
    }
    for matrix in [input.gate, input.up] {
        if matrix.codes.len() != input.channels * input.width / 2
            || matrix.scales.len() != input.channels.div_ceil(128) * 128 * input.width / 16
        {
            return Err(Error::Extent);
        }
        if !matrix.inverse.is_finite() || matrix.inverse <= 0.0 {
            return Err(Error::Inverse);
        }
        if matrix.scales.iter().any(|bits| bits & 0x7f == 0x7f) {
            return Err(Error::Nonfinite);
        }
    }
    Ok(())
}
