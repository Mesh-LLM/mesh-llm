use super::fixture::{Fixture, Shape, activation, terms};
use anyhow::{Result, ensure};

pub(super) fn expected(fixture: &Fixture, token: usize, parent: usize) -> Result<u16> {
    let mut units = 0_i32;
    for term in terms(fixture.shape, fixture.kind, parent)? {
        let doubled = match activation(fixture.kind, token, term.column) {
            0 | 0x8000 => 0, 0x3f00 => 1, 0xbf00 => -1,
            0x3f80 => 2, 0xbf80 => -2, 0x4000 => 4, 0xc000 => -4,
            _ => anyhow::bail!("undeclared activation"),
        };
        units += i32::from(term.code) * doubled * i32::from(term.scale_units);
    }
    ensure!(units.abs() < (1 << 24), "exact dyadic proof bound exceeded");
    let value = f32::from(i16::try_from(units / 512)?)
        + f32::from(i16::try_from(units % 512)?) / 512.0;
    let bits = value.to_bits();
    let bytes = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)).to_le_bytes();
    Ok(u16::from_le_bytes([bytes[2], bytes[3]]))
}

pub(super) fn table(fixture: &Fixture) -> Result<Vec<Vec<u16>>> {
    fixture.shape.first().iter().map(|first| {
        (0..8 * fixture.shape.rows()).map(|index| {
            expected(fixture, index / fixture.shape.rows(), first + index % fixture.shape.rows())
        }).collect()
    }).collect()
}

pub(super) fn crosscheck(fixture: &Fixture) -> Result<usize> {
    let input = fixture.input(8)?;
    fixture.admit(&input)?;
    match fixture.shape {
        Shape::Fc => {
            use crate::native_mtp_q8_fc_r64t128_reference::{Parent, run};
            let rows = [0, 1, 31, 63, 64, 2559, 2560, 5119];
            let parent = Parent::new(&fixture.codes, &fixture.scales)?;
            let reference = run(&parent, &input, &rows)?;
            for (index, word) in reference.output_bf16.iter().enumerate() {
                ensure!(*word == expected(fixture, index / rows.len(), rows[index % rows.len()])?, "FC independent crosscheck failed");
            }
            Ok(reference.output_bf16.len())
        }
        Shape::Kv => {
            use crate::native_mtp_q8_kv_c128_pair_reference::{Request, run};
            let reference = run(Request { codes: &fixture.codes, scales: &fixture.scales, input: &input[4 * 5120..6 * 5120] })
                .map_err(|error| anyhow::anyhow!("KV independent crosscheck: {error:?}"))?;
            for (plane, first) in [reference.key, reference.value].iter().zip([6144, 13312]) {
                for (index, word) in plane.output_bf16.iter().enumerate() {
                    ensure!(*word == expected(fixture, 4 + index / 1024, first + index % 1024)?, "KV independent crosscheck failed");
                }
            }
            Ok(2 * 1024 * 2)
        }
    }
}
