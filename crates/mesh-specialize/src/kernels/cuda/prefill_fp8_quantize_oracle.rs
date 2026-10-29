//! Bounded logical-row oracle, independent of CUDA lane/fragment mapping.
use crate::{entry_reference::bf16_to_f32, projection_reference};
use anyhow::{Result, ensure};

pub(super) fn quantize(
    input: &[u16],
    rows: usize,
    width: usize,
) -> Result<projection_reference::QuantizedRows> {
    ensure!(
        (1..=2048).contains(&rows) && matches!(width, 5120 | 6144 | 17408),
        "invalid candidate dimensions"
    );
    ensure!(
        input.len() == rows * width,
        "candidate input extent mismatch"
    );
    ensure!(
        input.iter().all(|&v| bf16_to_f32(v).is_finite()),
        "nonfinite BF16 activation"
    );
    let mut output = projection_reference::QuantizedRows {
        codes: Vec::with_capacity(input.len()),
        scales: Vec::with_capacity(rows),
    };
    for row in input.chunks_exact(width) {
        let maximum = row
            .iter()
            .map(|&v| bf16_to_f32(v).abs())
            .fold(0.0_f32, f32::max);
        let raw = maximum / 448.0;
        let scale = if raw == 0.0 { 1.0 } else { raw };
        let rebase = if scale < f32::from_bits(0x0380_0000) {
            16777216.0
        } else {
            1.0
        };
        let reciprocal = 1.0 / (scale * rebase);
        ensure!(
            scale.is_finite() && scale > 0.0 && reciprocal.is_finite(),
            "invalid candidate row scale"
        );
        output.scales.push(scale);
        for &bits in row {
            let value = bf16_to_f32(bits);
            let rebased = value.abs() * rebase;
            let scaled = rebased * reciprocal;
            ensure!(scaled.is_finite(), "candidate reciprocal scaling overflow");
            let sign = u8::try_from((bits & 0x8000) >> 8)?;
            output
                .codes
                .push(sign | projection_reference::encode(scaled)?);
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_finite_bf16_magnitude_produces_finite_codes_and_scales() {
        // Given every finite BF16 word, grouped into admitted logical rows.
        let width = 5120;
        let input: Vec<_> = (0..13 * width)
            .map(|i| {
                let bits = u16::try_from(i % 65536).unwrap();
                if bits & 0x7f80 == 0x7f80 { 0 } else { bits }
            })
            .collect();
        // When reciprocal arithmetic is applied without any device mapping.
        let result = quantize(&input, 13, width).unwrap();
        // Then neither finite BF16 extremes nor tiny values emit NaN codes.
        assert!(
            result
                .codes
                .iter()
                .all(|&v| projection_reference::decode(v).is_finite())
        );
        assert!(result.scales.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    #[test]
    fn subnormal_only_and_signed_zero_rows_preserve_the_contract() {
        for bits in [0_u16, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x7f7f, 0xff7f] {
            // Given a uniform row at a finite boundary.
            let input = vec![bits; 5120];
            // When quantized by reciprocal and exact logical arithmetic.
            let actual = quantize(&input, 1, 5120).unwrap();
            let exact = projection_reference::quantize(&input, 1, 5120).unwrap();
            // Then scales stay bit exact, signs survive, and codes stay finite.
            assert_eq!(actual.scales[0].to_bits(), exact.scales[0].to_bits());
            assert!(
                actual
                    .codes
                    .iter()
                    .all(|v| v & 128 == u8::try_from((bits & 0x8000) >> 8).unwrap()
                        && v & 127 <= 126)
            );
            if bits & 0x7fff == 0 {
                assert_eq!(actual.scales[0].to_bits(), 1.0_f32.to_bits());
            }
        }
    }

    #[test]
    fn nonfinite_and_unsupported_extents_are_rejected() {
        for bits in [0x7f80, 0xff80, 0x7fc1] {
            assert!(quantize(&vec![bits; 5120], 1, 5120).is_err());
        }
        assert!(quantize(&[], 0, 5120).is_err());
        assert!(quantize(&vec![0; 5119], 1, 5119).is_err());
        assert!(quantize(&vec![0; 5120], 2, 5120).is_err());
    }
}
