//! Fixtures encode the entire live interval, including the new chunk's own rows.
use crate::{entry_reference::round_bf16, kv_fp8_reference as codec};
use anyhow::{Result, ensure};

#[cfg(target_os = "linux")]
pub(crate) const ROWS: [usize; 3] = [64, 512, 2048];
#[cfg(target_os = "linux")]
pub(crate) const PAST: [usize; 3] = [0, 2048, 30719];

pub(crate) struct Fixture {
    pub rows: usize,
    pub past: usize,
    pub capacity: usize,
    pub q: Vec<u16>,
    pub k: codec::EncodedRows,
    pub v: codec::EncodedRows,
    pub decoded_k: Vec<u16>,
    pub decoded_v: Vec<u16>,
}

fn value(index: usize, seed: u32) -> u16 {
    let mut x = (index as u32).wrapping_add(seed);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    let row = index / 256;
    if row.is_multiple_of(97) {
        return if index.is_multiple_of(2) { 0 } else { 0x8000 };
    }
    let magnitude = match row % 5 {
        0 => 0.000_01,
        1 => 0.0625,
        2 => 1.0,
        3 => 8.0,
        _ => 16.0,
    };
    round_bf16(((x % 1025) as f32 - 512.0) * magnitude / 512.0)
}

pub(crate) fn new(rows: usize, past: usize) -> Result<Fixture> {
    let capacity = past + rows + 67;
    let live = (past + rows) * 4;
    let encode = |seed| -> Result<codec::EncodedRows> {
        let values: Vec<_> = (0..live * 256).map(|i| value(i, seed)).collect();
        let encoded = codec::encode_bf16_rows(&values, live)?;
        ensure!(
            encoded.status.iter().all(|s| *s == 0),
            "fixture encode failed"
        );
        Ok(encoded)
    };
    let (k, v) = (encode(311)?, encode(971)?);
    let decode = |encoded: &codec::EncodedRows| -> Result<Vec<u16>> {
        let decoded = codec::decode_bf16_rows(&encoded.codes, &encoded.scales_f16, live)?;
        ensure!(
            decoded.status.iter().all(|s| *s == 0),
            "fixture decode failed"
        );
        let mut values = decoded.values_bf16;
        values.resize(capacity * 4 * 256, 0x7fc0);
        Ok(values)
    };
    Ok(Fixture {
        rows,
        past,
        capacity,
        q: (0..rows * 24 * 256).map(|i| value(i, 17)).collect(),
        decoded_k: decode(&k)?,
        decoded_v: decode(&v)?,
        k,
        v,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_round_trips_new_rows_and_poisons_unused_capacity() {
        let f = new(9, 3).unwrap();
        let live = (f.past + f.rows) * 4;
        assert_eq!(f.q.len(), f.rows * 24 * 256);
        assert_eq!(f.decoded_k.len(), f.capacity * 4 * 256);
        let expected = codec::decode_bf16_rows(&f.k.codes, &f.k.scales_f16, live).unwrap();
        assert_eq!(&f.decoded_k[..live * 256], expected.values_bf16);
        assert!(f.decoded_k[live * 256..].iter().all(|x| *x == 0x7fc0));
        let expected_v = codec::decode_bf16_rows(&f.v.codes, &f.v.scales_f16, live).unwrap();
        assert_eq!(&f.decoded_v[..live * 256], expected_v.values_bf16);
    }
}
