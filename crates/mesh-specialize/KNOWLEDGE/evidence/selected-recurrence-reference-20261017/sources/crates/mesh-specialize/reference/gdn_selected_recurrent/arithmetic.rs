use anyhow::{Result, ensure};

use super::WIDTH;

#[derive(Clone, Copy, Debug)]
pub(super) struct At {
    pub row: usize,
    pub head: usize,
    pub column: usize,
    pub key: usize,
    pub lane: usize,
}

pub(super) struct Dot<'a> {
    pub at: At,
    pub vector: &'a [f32],
}

pub(super) fn finite(value: f32, operation: &str, at: At) -> Result<f32> {
    ensure!(
        value.is_finite(),
        "nonfinite {operation} row={} head={} key={} column={} lane={} bits={:08x}",
        at.row,
        at.head,
        at.key,
        at.column,
        at.lane,
        value.to_bits()
    );
    Ok(value)
}

pub(super) fn decode(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(super) fn selected(lanes: [f32; 32], column: usize) -> f32 {
    lanes[column % 4]
}

pub(super) fn bf16(value: f32, at: At) -> Result<u16> {
    finite(value, "BF16 input", at)?;
    let bits = value.to_bits();
    let rounded = bits + 0x7fff + ((bits >> 16) & 1);
    let bytes = rounded.to_be_bytes();
    let result = u16::from_be_bytes([bytes[0], bytes[1]]);
    finite(decode(result), "BF16 conversion", at)?;
    Ok(result)
}

pub(super) fn dot(state: &[f32], dot: &Dot<'_>, operation: &str) -> Result<[f32; 32]> {
    let mut lanes = [0.0_f32; 32];
    for (lane, partial) in lanes.iter_mut().enumerate() {
        for offset in 0..4 {
            let key = lane * 4 + offset;
            let at = At {
                key,
                lane,
                ..dot.at
            };
            let index = (at.head * WIDTH + key) * WIDTH + at.column;
            *partial = finite(
                state[index].mul_add(dot.vector[key], *partial),
                operation,
                at,
            )?;
        }
    }
    butterfly(lanes, dot.at, operation)
}

pub(super) fn butterfly(mut lanes: [f32; 32], at: At, operation: &str) -> Result<[f32; 32]> {
    for offset in [16, 8, 4, 2, 1] {
        let previous = lanes;
        for (lane, result) in lanes.iter_mut().enumerate() {
            let at = At {
                lane,
                key: lane * 4,
                ..at
            };
            *result = finite(previous[lane] + previous[lane ^ offset], operation, at)
                .map_err(|error| error.context(format!("butterfly XOR stage {offset}")))?;
        }
    }
    Ok(lanes)
}
