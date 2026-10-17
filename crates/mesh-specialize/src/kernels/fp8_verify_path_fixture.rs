//! Fixed compressed inputs and partition checks for the standalone path diagnostic.
use crate::{attention_split_fp8_v2_reference as oracle, entry_reference::round_bf16};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(super) const SLOTS: usize = 85;
pub(super) const CAPACITY: usize = 40960;

pub(super) struct Fixture {
    pub shape: oracle::Shape,
    pub q: Vec<u16>,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
    pub ks: Vec<u16>,
    pub vs: Vec<u16>,
}

fn hash(index: usize, seed: u32) -> Result<u32> {
    let mut value = u32::try_from(index)?.wrapping_add(seed);
    value = (value ^ (value >> 16)).wrapping_mul(0x7feb_352d);
    value = (value ^ (value >> 15)).wrapping_mul(0x846c_a68b);
    Ok(value ^ (value >> 16))
}

impl Fixture {
    pub fn new(rows: usize, past: usize) -> Result<Self> {
        ensure!(
            [2, 5].contains(&rows) && past > 0 && past + rows < CAPACITY,
            "invalid fixture"
        );
        let q = (0..rows * 24 * 256)
            .map(|index| {
                let signed = i16::try_from(hash(index, 17)? % 1025)? - 512;
                Ok(round_bf16(f32::from(signed) / 2048.0))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut fixture = Self {
            shape: oracle::Shape {
                rows,
                past,
                capacity: CAPACITY,
                scale: 0.0625,
            },
            q,
            k: vec![0x7f; CAPACITY * 1024],
            v: vec![0xff; CAPACITY * 1024],
            ks: vec![0x7c00; CAPACITY * 4],
            vs: vec![0; CAPACITY * 4],
        };
        let scales = [1, 0x03ff, 0x0400, 0x3000, 0x3800, 0x3c00];
        let codes = [
            0, 0x80, 1, 0x81, 7, 0x87, 0x30, 0xb0, 0x38, 0xb8, 0x40, 0xc0,
        ];
        for row in 0..fixture.live_rows() {
            fixture.ks[row] = scales[row % scales.len()];
            fixture.vs[row] = scales[(row + 3) % scales.len()];
            for channel in 0..256 {
                let index = row * 256 + channel;
                fixture.k[index] = codes[usize::try_from(hash(index, 311)? % 12)?];
                fixture.v[index] = codes[usize::try_from(hash(index, 971)? % 12)?];
            }
        }
        Ok(fixture)
    }

    pub fn live_rows(&self) -> usize {
        (self.shape.past + self.shape.rows) * 4
    }

    pub fn input(&self) -> oracle::Inputs<'_> {
        oracle::Inputs {
            q: &self.q,
            k: &self.k,
            v: &self.v,
            k_scale: &self.ks,
            v_scale: &self.vs,
        }
    }

    pub fn planes(&self) -> [Vec<u8>; 5] {
        [
            words(&self.q),
            self.k.clone(),
            self.v.clone(),
            words(&self.ks),
            words(&self.vs),
        ]
    }

    pub fn hashes(&self) -> Value {
        let names = [
            "q_bf16",
            "k_codes",
            "v_codes",
            "k_scales_f16",
            "v_scales_f16",
        ];
        names
            .into_iter()
            .zip(self.planes())
            .map(|(name, data)| (name.to_owned(), json!(hex::encode(Sha256::digest(data)))))
            .collect()
    }

    pub fn change_poison(&mut self) {
        let rows = self.live_rows();
        self.k[rows * 256..].fill(0xff);
        self.v[rows * 256..].fill(0x7f);
        self.ks[rows..].fill(0);
        self.vs[rows..].fill(0x7c00);
    }
}

pub(super) fn words(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(super) fn destination_poison(bytes: usize) -> Vec<u8> {
    vec![0xff; bytes]
}

pub(super) fn validate_decoded(data: &[u8], expected: &[u16]) -> Result<()> {
    ensure!(
        data.len() >= expected.len() * 2 && data.len().is_multiple_of(2),
        "decoded extent"
    );
    let (live, unused) = data.split_at(expected.len() * 2);
    ensure!(
        live == words(expected),
        "GPU decode differs from independent CPU bits"
    );
    ensure!(
        unused
            .as_chunks::<2>()
            .0
            .iter()
            .all(|word| *word == 0x7fc1_u16.to_le_bytes()),
        "decode touched unused capacity"
    );
    Ok(())
}

pub(super) fn validate_status(data: &[u8]) -> Result<()> {
    ensure!(
        data.iter().all(|byte| *byte == 0),
        "nonzero or unwritten decode status"
    );
    Ok(())
}

pub(super) fn validate_partial(partial: &[f32], shape: oracle::Shape, tile: usize) -> Result<()> {
    ensure!(
        partial.len() == shape.rows * 24 * SLOTS * 258,
        "partial extent"
    );
    let tiles = (shape.past + shape.rows).div_ceil(tile);
    let active = tiles.min(SLOTS);
    for (index, record) in partial.as_chunks::<258>().0.iter().enumerate() {
        let row = index / (24 * SLOTS);
        let slot = index % SLOTS;
        let visible = slot < active && tiles * slot / active * tile <= shape.past + row;
        if visible {
            ensure!(
                record.iter().all(|value| value.is_finite()) && record[1] > 0.0,
                "invalid active partial {index}, tile {tile}"
            );
        } else {
            ensure!(
                record[0] == f32::NEG_INFINITY
                    && record[1..].iter().all(|value| value.to_bits() == 0),
                "nonneutral partial {index}, tile {tile}"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "fp8_verify_path_fixture_tests.rs"]
mod tests;
