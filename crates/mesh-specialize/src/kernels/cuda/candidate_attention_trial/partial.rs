use super::{SLOTS, fixture::Fixture, Candidate};
use anyhow::{Result, ensure};

pub(super) fn validate(values: &[f32], fixture: &Fixture) -> Result<()> {
    match fixture.spec.candidate {
        Candidate::Fp8 => crate::attention_split_fp8_v2_reference::validate_partial(
            values, fixture.shape(), SLOTS),
        Candidate::M1 => validate_m1(values, fixture.past),
    }
}

pub(super) fn validate_m1(values: &[f32], past: usize) -> Result<()> {
    ensure!(values.len() == 24 * SLOTS * 258, "M1 partial extent");
    let active = (past + 1).div_ceil(32).min(SLOTS);
    for (index, record) in values.chunks_exact(258).enumerate() {
        if index % SLOTS < active {
            ensure!(record[0].is_finite() && record[1].is_finite() && record[1] > 0.0
                && record[2..].iter().all(|value| value.is_finite()), "M1 active partial {index}");
        } else {
            ensure!(record[0] == f32::NEG_INFINITY
                && record[1..].iter().all(|value| value.to_bits() == 0), "M1 neutral partial {index}");
        }
    }
    Ok(())
}
