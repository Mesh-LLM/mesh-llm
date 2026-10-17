use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(super) const STATE: usize = 48 * 128 * 128 * 4;
pub(super) const HISTORY: usize = 3 * 20480;
pub(super) const INPUT_ROWS: [usize; 5] = [8192, 8192, 20480, 96, 192];
pub(super) const TABLE_EXTENTS: [usize; 8] = [
    5 * 8192,
    5 * 192,
    5 * 24576,
    STATE,
    STATE,
    HISTORY,
    5 * 20480,
    HISTORY,
];

pub(super) struct Fixture {
    pub(super) inputs: [Vec<u8>; 5],
    pub(super) state: Vec<u8>,
    pub(super) history: Vec<u8>,
    pub(super) prepared_history: Vec<u8>,
}

pub(super) fn raw(bytes: &[u8]) -> Value {
    json!({"bytes": bytes.len(), "sha256": hex::encode(Sha256::digest(bytes)),
        "little_endian_hex": hex::encode(bytes)})
}

pub(super) fn finite(bytes: &[u8], width: usize) -> Result<()> {
    ensure!(
        matches!(width, 2 | 4) && bytes.len().is_multiple_of(width),
        "invalid float extent"
    );
    for word in bytes.chunks_exact(width) {
        let bits = match width {
            2 => u32::from(u16::from_le_bytes([word[0], word[1]])) << 16,
            4 => u32::from_le_bytes([word[0], word[1], word[2], word[3]]),
            _ => unreachable!(),
        };
        ensure!(
            f32::from_bits(bits).is_finite(),
            "nonfinite diagnostic word"
        );
    }
    Ok(())
}

impl Fixture {
    pub(super) fn check(&self) -> Result<()> {
        for (index, (bytes, stride)) in self.inputs.iter().zip(INPUT_ROWS).enumerate() {
            ensure!(bytes.len() == 2 * stride, "fixture operand extent mismatch");
            finite(bytes, if matches!(index, 2 | 3) { 2 } else { 4 })?;
        }
        ensure!(self.state.len() == STATE, "fixture state extent mismatch");
        ensure!(
            self.history.len() == HISTORY && self.prepared_history.len() == HISTORY,
            "fixture history extent mismatch"
        );
        finite(&self.state, 4)?;
        finite(&self.history, 2)?;
        finite(&self.prepared_history, 2)?;
        ensure!(
            self.history[40960..] == self.prepared_history[..20480],
            "prepared history lost old2"
        );
        Ok(())
    }

    pub(super) fn report(&self) -> Value {
        json!({"Q_fp32": raw(&self.inputs[0]), "K_fp32": raw(&self.inputs[1]),
            "conv_QKV_bf16_stride10240": raw(&self.inputs[2]),
            "beta_bf16": raw(&self.inputs[3]), "decay_fp32": raw(&self.inputs[4]),
            "S0_fp32": raw(&self.state), "H0_bf16": raw(&self.history),
            "B_postprep_history_bf16": raw(&self.prepared_history)})
    }

    pub(super) fn prefix_history(&self, rows: usize) -> Result<Vec<u8>> {
        ensure!((1..=2).contains(&rows), "unsupported fixture prefix");
        ensure!(
            self.history.len() == HISTORY && self.prepared_history.len() == HISTORY,
            "prefix history extent mismatch"
        );
        let mut result = self.history[rows * 20480..].to_vec();
        result.extend_from_slice(&self.prepared_history[20480..(rows + 1) * 20480]);
        Ok(result)
    }
}

pub(super) fn row_offsets(row: usize, rows: usize) -> Result<[usize; 5]> {
    ensure!(
        (1..=2).contains(&rows) && row.checked_add(rows).is_some_and(|end| end <= 2),
        "invalid recurrence row range"
    );
    Ok(INPUT_ROWS.map(|stride| row * stride))
}

pub(super) fn table(ranges: &[(u64, usize)]) -> Result<Vec<u8>> {
    ensure!(ranges.len() == 8, "fold table needs eight addresses");
    for (index, &(address, length)) in ranges.iter().enumerate() {
        ensure!(
            address != 0 && address.is_multiple_of(16),
            "unaligned scratch address"
        );
        ensure!(length == TABLE_EXTENTS[index], "fold table extent mismatch");
        let end = address
            .checked_add(u64::try_from(length)?)
            .ok_or_else(|| anyhow::anyhow!("scratch address overflow"))?;
        for &(other, size) in &ranges[..index] {
            let other_end = other
                .checked_add(u64::try_from(size)?)
                .ok_or_else(|| anyhow::anyhow!("scratch address overflow"))?;
            ensure!(
                end <= other || other_end <= address,
                "aliased scratch table"
            );
        }
    }
    Ok(ranges
        .iter()
        .flat_map(|(address, _)| address.to_le_bytes())
        .collect())
}

#[path = "same_checks.rs"]
pub(super) mod checks;
#[cfg(test)]
#[path = "same_fixture_tests.rs"]
mod tests;

#[path = "same_boundary.rs"]
pub(super) mod boundary;

#[path = "suffix_checks.rs"]
pub(super) mod suffix;
