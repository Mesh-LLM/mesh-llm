use crate::fp8_add_k17408_loads_first_reference::{
    self as reference, fixtures as reference_fixtures,
};
use anyhow::{Result, anyhow};

const K: usize = 17408;
const BASELINE_STATIC: &str = "fp8_a16_linear_add_decode_k17408";
const BASELINE_DYNAMIC: &str = "fp8_a16_linear_add_decode";
pub(super) const CANDIDATE: &str = "fp8_a16_linear_add_decode_k17408_loads_first";

pub(super) struct Fixture {
    pub input: Vec<u16>,
    pub weight: Vec<u8>,
    pub scale: Vec<u16>,
    pub residual: Vec<u16>,
    pub expected: Vec<u16>,
    pub control_entry: &'static str,
    pub name: String,
}

impl Fixture {
    pub(super) fn rows(&self) -> usize {
        self.scale.len()
    }

    fn from_reference(fixture: reference_fixtures::Fixture) -> Result<Self> {
        let expected = reference::exact(fixture.inputs())
            .map_err(|error| anyhow!("reference exact schedule rejected fixture: {error:?}"))?
            .bf16;
        let control_entry = if fixture.scale.len().is_multiple_of(16) {
            BASELINE_STATIC
        } else {
            BASELINE_DYNAMIC
        };
        Ok(Self {
            input: fixture.input,
            weight: fixture.weight,
            scale: fixture.scale,
            residual: fixture.residual,
            expected,
            control_entry,
            name: fixture.name,
        })
    }

    fn padded(mut fixture: reference_fixtures::Fixture, rows: usize) -> Result<Self> {
        let original_rows = fixture.scale.len();
        if rows < original_rows {
            return Err(anyhow!("fixture padding cannot remove reference rows"));
        }
        fixture.weight.resize(rows * K, 0);
        fixture.scale.resize(rows, 0);
        fixture.residual.resize(rows, 0);
        fixture.name.push_str("-padded-n16");
        Self::from_reference(fixture)
    }

    #[cfg(test)]
    pub(super) fn inputs(&self) -> reference::Inputs<'_> {
        reference::Inputs {
            input: &self.input,
            weight: &self.weight,
            scale: &self.scale,
            residual: &self.residual,
        }
    }
}

pub(super) fn cases() -> Result<Vec<Fixture>> {
    let mut cases = Vec::new();
    for n in [1, 2, 3, 15, 16, 17, 31, 32, 33, 65, 128] {
        cases.push(Fixture::from_reference(reference_fixtures::signed_tail(n))?);
    }
    for n in [16, 32, 65] {
        cases.push(Fixture::from_reference(reference_fixtures::patterned(n))?);
    }
    cases.push(Fixture::padded(reference_fixtures::cancellation(), 16)?);
    cases.push(Fixture::padded(
        reference_fixtures::residual_rounding(),
        16,
    )?);
    Ok(cases)
}

#[cfg(test)]
#[path = "fixtures/tests.rs"]
mod tests;
