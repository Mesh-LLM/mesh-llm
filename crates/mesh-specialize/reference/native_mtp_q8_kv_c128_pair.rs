//! Independent logical-byte oracle for the private serial-G32 C128 K/V pair.
#[path = "native_mtp_q8_kv_c128_pair/arithmetic.rs"]
mod arithmetic;
#[cfg(test)]
#[path = "native_mtp_q8_kv_c128_pair/tests.rs"]
mod tests;

pub const K: usize = 5_120;
pub const ROWS: usize = 1_024;
pub const PARENT_ROWS: usize = 14_336;

#[derive(Debug, Eq, PartialEq)]
pub enum ReferenceError {
    ParentExtent,
    InputExtent,
    ActivationDomain,
    ScaleDomain,
    OutputExtent,
    NonfiniteResult,
}

pub struct Request<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u16],
    pub input: &'a [u16],
}

pub struct Plane {
    pub scheduled_f32: Vec<f32>,
    pub output_bf16: Vec<u16>,
    pub mathematical_f64: Vec<f64>,
    pub absolute_sum_f64: Vec<f64>,
}

pub struct Pair {
    pub key: Plane,
    pub value: Plane,
}

struct Validated<'a> {
    codes: &'a [u8],
    scales: &'a [u16],
    input: &'a [u16],
}

impl<'a> TryFrom<Request<'a>> for Validated<'a> {
    type Error = ReferenceError;

    fn try_from(request: Request<'a>) -> Result<Self, Self::Error> {
        if request.codes.len() != PARENT_ROWS * K || request.scales.len() != PARENT_ROWS * (K / 32)
        {
            return Err(ReferenceError::ParentExtent);
        }
        if !request.input.len().is_multiple_of(K) || u32::try_from(request.input.len() / K).is_err()
        {
            return Err(ReferenceError::InputExtent);
        }
        if !request.input.iter().all(|word| {
            matches!(
                word,
                0x0000 | 0x8000 | 0x3f00 | 0xbf00 | 0x3f80 | 0xbf80 | 0x4000 | 0xc000
            )
        }) {
            return Err(ReferenceError::ActivationDomain);
        }
        if request.scales.iter().any(|word| word & 0x7c00 == 0x7c00) {
            return Err(ReferenceError::ScaleDomain);
        }
        Ok(Self {
            codes: request.codes,
            scales: request.scales,
            input: request.input,
        })
    }
}

/// Evaluate all live rows from full parent bases, never pre-offset slices.
///
/// # Errors
/// Rejects malformed extents, nonfinite FP16 scales, inputs outside the exact
/// bounded BF16 fixture domain, or nonfinite scheduled results. Signed finite
/// scales and zero scales with nonzero codes are valid arithmetic fixtures.
pub fn run(request: Request<'_>) -> Result<Pair, ReferenceError> {
    let request = Validated::try_from(request)?;
    Ok(Pair {
        key: plane(&request, 6_144)?,
        value: plane(&request, 13_312)?,
    })
}

fn plane(request: &Validated<'_>, first: usize) -> Result<Plane, ReferenceError> {
    let count = request.input.len() / K * ROWS;
    let mut result = Plane {
        scheduled_f32: Vec::with_capacity(count),
        output_bf16: Vec::with_capacity(count),
        mathematical_f64: Vec::with_capacity(count),
        absolute_sum_f64: Vec::with_capacity(count),
    };
    for token in request.input.as_chunks::<K>().0 {
        for row in first..first + ROWS {
            let dot = arithmetic::row(request, row, token)?;
            result.scheduled_f32.push(dot.scheduled);
            result
                .output_bf16
                .push(arithmetic::round_bf16(dot.scheduled));
            result.mathematical_f64.push(dot.mathematical);
            result.absolute_sum_f64.push(dot.absolute_sum);
        }
    }
    Ok(result)
}

/// Check each disjoint output against its oracle, including poison reruns.
///
/// # Errors
/// Returns `OutputExtent` if either output has the wrong live length.
pub fn mismatch_counts(
    expected: &Pair,
    key: &[u16],
    value: &[u16],
) -> Result<[usize; 2], ReferenceError> {
    if key.len() != expected.key.output_bf16.len()
        || value.len() != expected.value.output_bf16.len()
    {
        return Err(ReferenceError::OutputExtent);
    }
    Ok([
        key.iter()
            .zip(&expected.key.output_bf16)
            .filter(|(a, b)| a != b)
            .count(),
        value
            .iter()
            .zip(&expected.value.output_bf16)
            .filter(|(a, b)| a != b)
            .count(),
    ])
}
