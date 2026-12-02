//! Classified append counter slots, shared with the exhaustive host oracle test.

pub const OVERFLOW: usize = 0;
pub const SUBNORMAL: usize = 1;
pub const NAN: usize = 2;

/// `readback` is the FP32 bit image of the stored FP16 word.
pub fn classify(source: u16, readback: u32) -> Option<usize> {
    let magnitude = source & 0x7fff;
    if magnitude > 0x7f80 {
        Some(NAN)
    } else if magnitude >= 0x4780 {
        // BF16 has no word between 65280 and the FP16 overflow midpoint 65520.
        Some(OVERFLOW)
    } else if readback != u32::from(source) << 16 {
        Some(SUBNORMAL)
    } else {
        None
    }
}
