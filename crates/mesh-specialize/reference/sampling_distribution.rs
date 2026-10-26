//! Independent CPU probability oracle. No engine helpers, full sort, or RNG.
//! The caller supplies the complete BF16 vocabulary and exact preceding history.

/// Unresolved sampling inputs; zero top-k means twenty.
#[derive(Clone, Copy, Debug)]
pub struct Parameters {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
}

/// Return normalized mass indexed by the original vocabulary IDs.
///
/// # Errors
/// Rejects vocabulary extents outside 1..=262144, invalid parameters, nonfinite
/// BF16 logits anywhere, invalid history IDs, and history counts above u32::MAX.
pub fn probabilities(
    logits: &[u16],
    history: &[u32],
    parameters: Parameters,
) -> Result<Vec<f64>, String> {
    let limit = validate(logits.len(), parameters)?;
    let mut counts = vec![0_u32; logits.len()];
    for &token in history {
        let id = usize::try_from(token).map_err(|_| "history ID is too large")?;
        let count = counts.get_mut(id).ok_or("history ID outside vocabulary")?;
        *count = count.checked_add(1).ok_or("history count overflow")?;
    }

    // Ascending traversal plus strict comparison preserves lower-ID ties,
    // including numerical equality between positive and negative zero.
    let mut leaders: Vec<(usize, f64)> = Vec::with_capacity(limit + 1);
    for (id, &bits) in logits.iter().enumerate() {
        let value = decode(bits).ok_or_else(|| format!("nonfinite BF16 at {id}"))?;
        let count = counts[id];
        let seen_penalty = match count {
            0 => 0.0,
            _ => parameters.presence_penalty,
        };
        let score = (value - seen_penalty) - f64::from(count) * parameters.frequency_penalty;
        let slot = leaders.iter().position(|&(_, old)| score > old);
        let slot = slot.unwrap_or(leaders.len());
        if slot < limit {
            leaders.insert(slot, (id, score));
            if leaders.len() > limit {
                leaders.truncate(limit);
            }
        }
    }

    let mut result = vec![0.0; logits.len()];
    if parameters.temperature == 0.0 {
        result[leaders[0].0] = 1.0;
        return Ok(result);
    }
    let anchor = leaders[0].1;
    let masses: Vec<f64> = leaders
        .iter()
        .map(|&(_, score)| ((score - anchor) / parameters.temperature).exp())
        .collect();

    // Determine the nucleus first, independently of the min-p intersection.
    let budget = parameters.top_p * masses.iter().sum::<f64>();
    let mut prefix = masses.len();
    if parameters.top_p < 1.0 {
        let mut consumed = 0.0;
        for (index, &mass) in masses.iter().enumerate() {
            consumed += mass;
            if consumed >= budget {
                prefix = index + 1;
                break;
            }
        }
    }
    for index in 0..prefix {
        // The largest shifted exponential is exactly one.
        if masses[index] >= parameters.min_p {
            result[leaders[index].0] = masses[index];
        }
    }
    // Separate normalization in token-ID order, not ranked order. The maximum
    // survives both filters with mass one, so the sum is finite and nonzero.
    let retained_mass: f64 = result.iter().sum();
    for probability in &mut result {
        *probability /= retained_mass;
    }
    Ok(result)
}

fn validate(vocabulary: usize, p: Parameters) -> Result<usize, String> {
    if !(1..=262_144).contains(&vocabulary) {
        return Err("vocabulary extent outside 1..=262144".into());
    }
    let k = match p.top_k {
        0 => 20,
        other => other,
    };
    if !(1..=20).contains(&k) {
        return Err("top-k must resolve to 1..=20".into());
    }
    for (name, value, low, high) in [
        ("temperature", p.temperature, 0.0, 2.0),
        ("top_p", p.top_p, 0.0, 1.0),
        ("min_p", p.min_p, 0.0, 1.0),
        ("presence_penalty", p.presence_penalty, -2.0, 2.0),
        ("frequency_penalty", p.frequency_penalty, -2.0, 2.0),
    ] {
        if !value.is_finite() || value < low || value > high {
            return Err(format!("invalid {name}"));
        }
    }
    Ok(k.min(vocabulary))
}

// Decode sign, exponent, and significand directly into f64. This does not use
// the engine's BF16-to-f32 bit reconstruction or a shared conversion helper.
fn decode(bits: u16) -> Option<f64> {
    let exponent = i32::from((bits >> 7) & 255);
    let fraction = f64::from(bits & 127);
    let magnitude = match exponent {
        255 => return None,
        0 => fraction * 2.0_f64.powi(-133),
        _ => (128.0 + fraction) * 2.0_f64.powi(exponent - 134),
    };
    Some(if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

#[cfg(test)]
mod tests {
    use super::{Parameters, probabilities};

    fn base() -> Parameters {
        Parameters {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }

    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (id, (&got, &want)) in actual.iter().zip(expected).enumerate() {
            assert!(got.is_finite() && got >= 0.0);
            assert!((got - want).abs() < 2e-15, "ID {id}: {got} != {want}");
        }
        assert!((actual.iter().sum::<f64>() - 1.0).abs() < 2e-15);
    }

    #[test]
    fn two_logits_have_analytic_logistic_mass() {
        // Given scores -1 and 1, temperature 2 makes their gap one.
        let p = Parameters {
            temperature: 2.0,
            ..base()
        };
        // When computing the full distribution.
        let got = probabilities(&[0xbf80, 0x3f80], &[], p).unwrap();
        // Then the low score has mass 1/(1+e).
        close(
            &got,
            &[
                1.0 / (1.0 + std::f64::consts::E),
                std::f64::consts::E / (1.0 + std::f64::consts::E),
            ],
        );
    }

    #[test]
    fn insertion_displaces_early_low_scores_and_keeps_numerical_ties() {
        // Given scores -2, -1, 1, -0, +0, 1 and a two-item shortlist.
        let p = Parameters { top_k: 2, ..base() };
        // When later maxima displace the early entries.
        let got = probabilities(&[0xc000, 0xbf80, 0x3f80, 0x8000, 0, 0x3f80], &[], p).unwrap();
        // Then the two equal maxima share all mass.
        close(&got, &[0.0, 0.0, 0.5, 0.0, 0.0, 0.5]);
    }

    #[test]
    fn default_twenty_bounds_a_full_model_vocabulary() {
        // Given all 248320 logits tied, mixing signed zeros.
        let mut logits = vec![0; 248_320];
        logits[0] = 0x8000;
        // When zero top-k resolves to twenty.
        let got = probabilities(&logits, &[], base()).unwrap();
        // Then only IDs 0..20 survive, independently of the vocabulary tail.
        assert_eq!(got.len(), logits.len());
        assert!(got[..20].iter().all(|&mass| (mass - 0.05).abs() < 1e-16));
        assert!(got[20..].iter().all(|&mass| mass == 0.0));
    }

    #[test]
    fn nucleus_thresholds_include_crossing_and_use_top_k_mass() {
        // Given four equal logits but a three-token top-k domain.
        for (cutoff, expected) in [
            (0.0, [1.0, 0.0, 0.0, 0.0]),
            (0.5, [0.5, 0.5, 0.0, 0.0]),
            (1.0, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]),
        ] {
            let p = Parameters {
                top_k: 3,
                top_p: cutoff,
                ..base()
            };
            // When selecting the nucleus.
            let got = probabilities(&[0; 4], &[], p).unwrap();
            // Then the threshold-crossing token is included.
            close(&got, &expected);
        }
    }

    #[test]
    fn exact_nucleus_boundary_and_minimum_equality_survive() {
        // Given four tied weights, top-p exactly one half, min-p exactly one.
        let p = Parameters {
            top_p: 0.5,
            min_p: 1.0,
            ..base()
        };
        // When intersecting the independently computed filters.
        let got = probabilities(&[0x8000, 0, 0, 0], &[], p).unwrap();
        // Then equality retains exactly the first two IDs.
        close(&got, &[0.5, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn min_p_intersects_nucleus_without_changing_its_budget() {
        // Given weights 1, exp(-1), exp(-2), nucleus crosses at item two.
        let p = Parameters {
            top_p: 0.9,
            min_p: 0.5,
            ..base()
        };
        // When min-p excludes the second item despite its nucleus membership.
        let got = probabilities(&[0x4000, 0x3f80, 0], &[], p).unwrap();
        // Then only the maximum remains.
        close(&got, &[1.0, 0.0, 0.0]);
    }

    #[test]
    fn repeated_history_and_negative_penalties_have_analytic_mass() {
        // Given zero logits and counts [2,1,0], rewards make scores [2,1.5,0].
        let p = Parameters {
            presence_penalty: -1.0,
            frequency_penalty: -0.5,
            ..base()
        };
        // When both presence and frequency rewards apply.
        let got = probabilities(&[0; 3], &[0, 1, 0], p).unwrap();
        // Then probabilities are proportional to e^2, e^1.5, 1.
        let sum = 2.0_f64.exp() + 1.5_f64.exp() + 1.0;
        close(&got, &[2.0_f64.exp() / sum, 1.5_f64.exp() / sum, 1.0 / sum]);
    }

    #[test]
    fn greedy_applies_penalties_before_low_id_tie_resolution() {
        // Given [2,1,0], count [2,0,0] makes all scores zero except ID 1.
        let p = Parameters {
            temperature: 0.0,
            top_p: 0.0,
            min_p: 1.0,
            presence_penalty: 1.0,
            frequency_penalty: 0.5,
            ..base()
        };
        // When greedy bypasses the stochastic filters.
        let got = probabilities(&[0x4000, 0x3f80, 0], &[0, 0], p).unwrap();
        // Then ID 1 wins after penalties.
        close(&got, &[0.0, 1.0, 0.0]);
    }

    #[test]
    fn subnormal_temperature_handles_extrema_subnormals_and_signed_zero() {
        // Given paired maxima, extreme negatives, subnormals, and signed zeros.
        for (logits, expected) in [
            ([0x7f7f, 0xff7f, 0x7f7f], [0.5, 0.0, 0.5]),
            ([1, 0x8001, 1], [0.5, 0.0, 0.5]),
            ([0x8000, 0, 0], [1.0 / 3.0; 3]),
        ] {
            let p = Parameters {
                temperature: f64::from_bits(1),
                ..base()
            };
            // When subtracting the maximum before temperature division.
            let got = probabilities(&logits, &[], p).unwrap();
            // Then no inf-inf or lost maximum mass occurs.
            close(&got, &expected);
        }
    }

    #[test]
    fn invalid_inputs_fail_even_beyond_greedy_support() {
        // Given a greedy request and invalid domains or nonfinite tail logits.
        let p = Parameters {
            temperature: 0.0,
            top_k: 1,
            ..base()
        };
        // When checking all inputs, not just the selected support.
        for bits in [0x7f80, 0xff80, 0x7fc0, 0x7f81] {
            // Then NaNs and both infinities are errors.
            assert!(probabilities(&[0x3f80, bits], &[], p).is_err());
        }
        assert!(probabilities(&[], &[], p).is_err());
        assert!(probabilities(&vec![0; 262_145], &[], p).is_err());
        assert!(probabilities(&[0], &[u32::MAX], p).is_err());
    }

    #[test]
    fn invalid_parameter_fields_are_independently_rejected() {
        // Given each floating field and its finite bounds.
        for field in 0..5 {
            let (low, high) = match field {
                0 => (0.0, 2.0),
                1 | 2 => (0.0, 1.0),
                _ => (-2.0, 2.0),
            };
            for value in [f64::NAN, f64::INFINITY, low - 0.1, high + 0.1] {
                let mut p = base();
                match field {
                    0 => p.temperature = value,
                    1 => p.top_p = value,
                    2 => p.min_p = value,
                    3 => p.presence_penalty = value,
                    _ => p.frequency_penalty = value,
                }
                // When constructing probabilities, then reject the invalid field.
                assert!(probabilities(&[0], &[], p).is_err());
            }
        }
        let p = Parameters {
            top_k: 21,
            ..base()
        };
        assert!(probabilities(&[0], &[], p).is_err());
    }
}
