//! Independent oracle for append-time BF16 K / FP16 V storage.
//!
//! Conversion searches the binary16 value lattice in FP64. It does not import
//! device conversion, staging, packing, or indexing helpers.

#[cfg(test)]
#[path = "attention_v_fp16/abi_tests.rs"]
mod abi_tests;
#[path = "attention_v_fp16/cache.rs"]
pub mod cache;
#[path = "attention_v_fp16/fixtures.rs"]
pub mod fixtures;
#[path = "attention_v_fp16/prompt.rs"]
pub mod prompt;

/// Decode a binary16 word without using a device or host half-conversion library.
pub fn fp16_value(bits: u16) -> f64 {
    let exponent = (bits >> 10) & 31;
    let fraction = bits & 1023;
    let magnitude = match exponent {
        0 => f64::from(fraction) * 2.0_f64.powi(-24),
        31 if fraction == 0 => f64::INFINITY,
        31 => f64::NAN,
        _ => f64::from(1024 + fraction) * 2.0_f64.powi(i32::from(exponent) - 25),
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// IEEE RNE conversion, including gradual underflow and overflow to infinity.
/// NaNs use a canonical quiet result here; device NaNs are checked by class.
pub fn bf16_to_fp16(bits: u16) -> u16 {
    let sign = bits & 0x8000;
    let value = f64::from(f32::from_bits(u32::from(bits & 0x7fff) << 16));
    if value.is_nan() {
        return 0x7e00;
    }
    if value >= 65_520.0 {
        return sign | 0x7c00;
    }
    let mut lower = 0_u16;
    let mut upper = 0x7bff_u16;
    while lower < upper {
        let middle = lower + (upper - lower).div_ceil(2);
        if fp16_value(middle) <= value {
            lower = middle;
        } else {
            upper = middle - 1;
        }
    }
    if lower == 0x7bff {
        return sign | lower;
    }
    let midpoint = (fp16_value(lower) + fp16_value(lower + 1)) * 0.5;
    let rounded = if value < midpoint || (value == midpoint && lower & 1 == 0) {
        lower
    } else {
        lower + 1
    };
    sign | rounded
}

#[cfg(test)]
#[path = "attention_v_fp16/tests.rs"]
mod tests;
