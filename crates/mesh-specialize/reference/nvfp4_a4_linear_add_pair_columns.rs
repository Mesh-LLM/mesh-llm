//! Logical G16 oracle, independent of device fragments and tensor-core reduction.

#[path = "nvfp4_a4_linear_add_pair_columns/codec.rs"]
mod codec;
#[path = "nvfp4_a4_linear_add_pair_columns/fixtures.rs"]
pub mod fixtures;
#[cfg(test)]
#[path = "nvfp4_a4_linear_add_pair_columns/tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub shape: Shape,
    pub factor: f32,
    pub a: &'a [u8],
    pub w: &'a [u8],
    pub sa: &'a [u8],
    pub sw: &'a [u8],
    pub residual: &'a [u16],
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Extent,
    Nonfinite,
}

fn output_count(shape: Shape) -> Result<usize, Error> {
    if shape.m == 0
        || shape.n == 0
        || !shape.n.is_multiple_of(128)
        || shape.k < 512
        || !shape.k.is_multiple_of(256)
    {
        return Err(Error::Extent);
    }
    shape.m.checked_mul(shape.n).ok_or(Error::Extent)
}

fn validate(inputs: Inputs<'_>) -> Result<(), Error> {
    let shape = inputs.shape;
    let count = output_count(shape)?;
    for (rows, width, actual) in [
        (shape.m, shape.k / 2, inputs.a.len()),
        (shape.n, shape.k / 2, inputs.w.len()),
        (shape.m, shape.k / 16, inputs.sa.len()),
        (shape.n, shape.k / 16, inputs.sw.len()),
    ] {
        if rows.checked_mul(width) != Some(actual) {
            return Err(Error::Extent);
        }
    }
    if inputs.residual.len() != count {
        return Err(Error::Extent);
    }
    if !inputs.factor.is_finite()
        || inputs.factor <= 0.0
        || inputs
            .sa
            .iter()
            .chain(inputs.sw)
            .any(|code| code & 0x7f == 0x7f)
        || inputs
            .residual
            .iter()
            .any(|&bits| !codec::bf16(bits).is_finite())
    {
        return Err(Error::Nonfinite);
    }
    Ok(())
}

pub const fn native_scale_offset(row: usize, group: usize, k: usize) -> usize {
    let block = row / 128;
    let quartet = group / 4;
    let lane_row = row % 32;
    let row_quarter = row % 128 / 32;
    block * (k / 16) * 128 + quartet * 512 + lane_row * 16 + row_quarter * 4 + group % 4
}

pub fn logical(inputs: Inputs<'_>, [token, column]: [usize; 2]) -> Result<f64, Error> {
    validate(inputs)?;
    let shape = inputs.shape;
    if token >= shape.m || column >= shape.n {
        return Err(Error::Extent);
    }
    let mut total = 0.0;
    for group in 0..shape.k / 16 {
        let scale_a = codec::e4m3(inputs.sa[token * (shape.k / 16) + group]);
        let scale_w = codec::e4m3(inputs.sw[native_scale_offset(column, group, shape.k)]);
        for element in 0..16 {
            let inner = group * 16 + element;
            let shift = (inner % 2) * 4;
            let code_a = (inputs.a[token * (shape.k / 2) + inner / 2] >> shift) & 15;
            let code_w = (inputs.w[column * (shape.k / 2) + inner / 2] >> shift) & 15;
            total += codec::e2m1(code_a) * scale_a * codec::e2m1(code_w) * scale_w;
        }
    }
    Ok(total)
}

/// Mathematical dot rounded to FP32, then the separate-rounding residual epilogue.
/// This does not model tensor-core internal reduction rounding.
pub fn output_at(inputs: Inputs<'_>, coordinate: [usize; 2]) -> Result<u16, Error> {
    let total = logical(inputs, coordinate)?;
    let index = coordinate[0] * inputs.shape.n + coordinate[1];
    Ok(epilogue(
        total as f32,
        inputs.factor,
        inputs.residual[index],
    ))
}

/// Each f64 conversion rounds an exact FP32 product/sum separately, preventing FMA.
pub fn epilogue(accumulator: f32, factor: f32, residual: u16) -> u16 {
    let product = (f64::from(accumulator) * f64::from(factor)) as f32;
    let sum = (f64::from(product) + f64::from(codec::bf16(residual))) as f32;
    codec::bf16_rne(sum)
}

/// Snapshot all residuals of each tile before writing it; leave tail canaries intact.
pub fn finish_in_place(
    shape: Shape,
    factor: f32,
    accumulators: &[f32],
    residual: &mut [u16],
) -> Result<(), Error> {
    let count = output_count(shape)?;
    if accumulators.len() != count || residual.len() < count {
        return Err(Error::Extent);
    }
    if !factor.is_finite() || factor <= 0.0 {
        return Err(Error::Nonfinite);
    }
    for tile in (0..shape.m).step_by(128) {
        let start = tile * shape.n;
        let end = (tile + 128).min(shape.m) * shape.n;
        let before = residual[start..end].to_vec();
        for (index, bits) in before.into_iter().enumerate() {
            residual[start + index] = epilogue(accumulators[start + index], factor, bits);
        }
    }
    Ok(())
}
