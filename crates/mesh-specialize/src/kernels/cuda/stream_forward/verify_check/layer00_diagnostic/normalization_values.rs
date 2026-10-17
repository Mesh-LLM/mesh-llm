#[cfg(target_os = "linux")]
use super::{super::layer00_comparison, operands};
#[cfg(not(target_os = "linux"))]
use super::{layer00_comparison, recurrence_operands as operands};
use anyhow::{Result, ensure};
use layer00_comparison::{Encoding, compare, digest, words};
use serde_json::{Value, json};

const ROW_BYTES: usize = 5120 * 2;

pub(super) struct Capture {
    rows: usize,
    hidden: Vec<u8>,
    normalized: Vec<u8>,
}

impl Capture {
    pub(super) fn new(rows: usize, bytes: [Vec<u8>; 2]) -> Result<Self> {
        let [hidden, normalized] = bytes;
        ensure!((1..=2).contains(&rows), "unsupported normalization rows");
        ensure!(
            hidden.len() == rows * ROW_BYTES && normalized.len() == rows * ROW_BYTES,
            "normalization capture extent mismatch"
        );
        Ok(Self {
            rows,
            hidden,
            normalized,
        })
    }

    fn report(&self) -> Result<Value> {
        let raw = |bytes: &[u8]| -> Result<Value> {
            Ok(json!({"digest": digest(bytes), "bf16_bits": words(bytes)?,
                "little_endian_hex": hex::encode(bytes)}))
        };
        Ok(json!({"shape": [self.rows, 5120],
            "carried_input": raw(&self.hidden)?, "normalized": raw(&self.normalized)?}))
    }

    fn compare_rows(&self, other: &Self, rows: [usize; 2]) -> Result<Value> {
        ensure!(
            rows[0] < self.rows && rows[1] < other.rows,
            "normalization row out of range"
        );
        let left = rows[0] * ROW_BYTES..(rows[0] + 1) * ROW_BYTES;
        let right = rows[1] * ROW_BYTES..(rows[1] + 1) * ROW_BYTES;
        Ok(json!({"rows": rows,
            "carried_input": compare(&self.hidden[left.clone()], &other.hidden[right.clone()], Encoding::Bf16)?,
            "normalized": compare(&self.normalized[left], &other.normalized[right], Encoding::Bf16)?}))
    }
}

pub(super) fn observations(
    controls: [&operands::Endpoint; 4],
    paused: [&operands::Endpoint; 4],
    values: [&Capture; 4],
) -> Result<Value> {
    for (index, rows) in [1, 1, 2, 2].into_iter().enumerate() {
        ensure!(
            values[index].rows == rows,
            "normalization trajectory row count mismatch"
        );
        for endpoint in [controls[index], paused[index]] {
            ensure!(
                endpoint.hidden.len() == rows * ROW_BYTES
                    && endpoint.history.len() == 61440
                    && endpoint.recurrent.len() == 3145728,
                "normalization endpoint extent mismatch"
            );
        }
    }
    let endpoints = controls
        .into_iter()
        .zip(paused)
        .map(|(control, actual)| operands::endpoint(control, actual))
        .collect::<Result<Vec<_>>>()?;
    if controls
        .into_iter()
        .zip(paused)
        .any(|(control, actual)| control != actual)
    {
        return Ok(json!({"status": "invalid_observation", "endpoints": endpoints}));
    }
    let [a, a2, b, r] = values;
    Ok(
        json!({"status": "valid_observation", "endpoints": endpoints,
        "boundary": "live BF16 g.norm.out after selected normalization, before projection",
        "row1_state_trajectory": "A2 is M1 from an independently reproduced uninterrupted A endpoint; B/R row1 belongs to M2 from base, a different state trajectory",
        "arithmetic_cause_inferred": false, "timing_claim": false,
        "scheduling_perturbed": true, "observations_are_not_recovery_criteria": true,
        "captures": {"A": a.report()?, "A2": a2.report()?, "B": b.report()?, "R": r.report()?},
        "comparisons": {"A_B_row0": a.compare_rows(b, [0, 0])?,
            "B_R_row0": b.compare_rows(r, [0, 0])?, "B_R_row1": b.compare_rows(r, [1, 1])?,
            "A2_B_row1": a2.compare_rows(b, [0, 1])?}}),
    )
}

#[cfg(test)]
#[path = "normalization_tests.rs"]
mod tests;
