//! Host arithmetic contract, not live runtime integration or NInfer RNG parity.
//! Distributions use common vocabulary IDs and normalized f64 probabilities.
use anyhow::{Result, ensure};

const MAX_VOCAB: usize = 262_144;

/// Resolved parameters; construct once per request, reuse at every position.
#[derive(Clone, Copy, Debug)]
pub struct SamplingParameters {
    temperature: f64,
    top_k: usize,
    top_p: f64,
    min_p: f64,
    presence_penalty: f64,
    frequency_penalty: f64,
}

impl SamplingParameters {
    /// Zero top-k resolves to 20. All other ranges match the pinned contract.
    ///
    /// # Errors
    /// Rejects nonfinite parameters or values outside the documented ranges.
    pub fn new(
        temperature: f64,
        top_k: usize,
        top_p: f64,
        min_p: f64,
        presence_penalty: f64,
        frequency_penalty: f64,
    ) -> Result<Self> {
        let top_k = if top_k == 0 { 20 } else { top_k };
        for (name, value, low, high) in [
            ("temperature", temperature, 0.0, 2.0),
            ("top_p", top_p, 0.0, 1.0),
            ("min_p", min_p, 0.0, 1.0),
            ("presence_penalty", presence_penalty, -2.0, 2.0),
            ("frequency_penalty", frequency_penalty, -2.0, 2.0),
        ] {
            ensure!(
                value.is_finite() && (low..=high).contains(&value),
                "invalid {name}"
            );
        }
        ensure!((1..=20).contains(&top_k), "invalid resolved top_k");
        Ok(Self {
            temperature,
            top_k,
            top_p,
            min_p,
            presence_penalty,
            frequency_penalty,
        })
    }
}

/// A supplied uniform variate in [0,1); provenance/independence is caller-owned.
#[derive(Clone, Copy, Debug)]
pub struct Uniform(f64);

impl Uniform {
    /// # Errors
    /// Rejects NaN, infinity, negative values, and the excluded endpoint one.
    pub fn new(value: f64) -> Result<Self> {
        ensure!(
            value.is_finite() && (0.0..1.0).contains(&value),
            "invalid uniform"
        );
        Ok(Self(value))
    }
}

/// SplitMix64, owned by one sequence. Cloning explicitly checkpoints its cursor.
/// Same seed and same draw schedule replay exactly; do not share across requests.
#[derive(Clone, Debug)]
pub struct SequenceRng {
    state: u64,
}

impl SequenceRng {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_word(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut word = self.state;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^ (word >> 31)
    }

    /// One word per draw. The high 52 bits give j/2^52, 0 <= j < 2^52.
    pub fn next_uniform(&mut self) -> Uniform {
        Uniform(f64::from_bits(0x3ff0_0000_0000_0000 | (self.next_word() >> 12)) - 1.0)
    }
}

/// Immutable normalized mass, indexed by token ID. Construction owns validation.
#[derive(Clone, Debug)]
pub struct Distribution {
    probabilities: Vec<f64>,
    last_token: u32,
}

impl Distribution {
    /// Normalize finite nonnegative weights, including subnormal weights.
    /// Divide by the maximum before summing; never multiply by 1/sum.
    ///
    /// # Errors
    /// Rejects empty/oversized domains, negative/nonfinite weights, or zero mass.
    pub fn from_weights(weights: &[f64]) -> Result<Self> {
        ensure!(
            !weights.is_empty() && weights.len() <= MAX_VOCAB,
            "invalid vocabulary"
        );
        let mut maximum = 0.0_f64;
        for &weight in weights {
            ensure!(
                weight.is_finite() && weight >= 0.0,
                "invalid probability weight"
            );
            maximum = maximum.max(weight);
        }
        ensure!(maximum > 0.0, "zero probability mass: invariant violation");
        let mut probabilities: Vec<_> = weights.iter().map(|weight| weight / maximum).collect();
        let sum: f64 = probabilities.iter().sum();
        for probability in &mut probabilities {
            *probability /= sum;
        }
        let last = probabilities.iter().rposition(|&value| value > 0.0);
        let last_token =
            u32::try_from(last.ok_or_else(|| anyhow::anyhow!("lost probability mass"))?)?;
        Ok(Self {
            probabilities,
            last_token,
        })
    }

    /// Apply count penalties, top-k, temperature softmax, top-p, then min-p.
    /// `prior_tokens` is the exact prefix BEFORE this position, including prompt
    /// and accepted earlier proposals, never future or rejected proposals.
    /// Temperature zero chooses the lowest-ID maximum AFTER penalties.
    ///
    /// # Errors
    /// Rejects nonfinite BF16 logits, invalid vocabulary/history IDs or count overflow.
    pub fn from_bf16(
        logits: &[u16],
        parameters: &SamplingParameters,
        prior_tokens: &[u32],
    ) -> Result<Self> {
        ensure!(
            !logits.is_empty() && logits.len() <= MAX_VOCAB,
            "invalid vocabulary"
        );
        let mut counts = vec![0_u32; logits.len()];
        for &token in prior_tokens {
            let count = counts.get_mut(usize::try_from(token)?);
            let count = count.ok_or_else(|| anyhow::anyhow!("history ID outside vocabulary"))?;
            *count = count
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("history count overflow"))?;
        }
        let mut ranked = Vec::with_capacity(logits.len());
        for (id, (&bits, &count)) in logits.iter().zip(&counts).enumerate() {
            let logit = f64::from(f32::from_bits(u32::from(bits) << 16));
            ensure!(logit.is_finite(), "nonfinite logit at {id}");
            let presence = if count > 0 {
                parameters.presence_penalty
            } else {
                0.0
            };
            let score = logit - presence - parameters.frequency_penalty * f64::from(count);
            // Canonicalize signed zero so total_cmp treats numerical ties equally.
            ranked.push((id, score + 0.0));
        }
        let compare =
            |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        let keep = if parameters.temperature == 0.0 {
            1
        } else {
            parameters.top_k
        }
        .min(ranked.len());
        if ranked.len() > keep {
            ranked.select_nth_unstable_by(keep, compare);
            ranked.truncate(keep);
        }
        ranked.sort_by(compare);
        let mut weights = vec![0.0; logits.len()];
        if parameters.temperature == 0.0 {
            weights[ranked[0].0] = 1.0;
        } else {
            filtered_weights(&mut ranked, parameters, &mut weights);
        }
        Self::from_weights(&weights)
    }

    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// Inverse CDF in token-ID order, using strict upper interval boundaries.
    /// The last positive bucket closes f64 summation roundoff, never a zero bucket.
    pub fn sample(&self, uniform: Uniform) -> u32 {
        let mut cumulative = 0.0;
        for (&probability, token) in self.probabilities.iter().zip(0_u32..) {
            cumulative += probability;
            if uniform.0 < cumulative {
                return token;
            }
        }
        self.last_token
    }

    /// Ordinary sampling consumes exactly one variate, even for a point mass.
    pub fn sample_seeded(&self, rng: &mut SequenceRng) -> u32 {
        self.sample(rng.next_uniform())
    }
}

fn filtered_weights(
    ranked: &mut Vec<(usize, f64)>,
    parameters: &SamplingParameters,
    weights: &mut [f64],
) {
    ranked.truncate(parameters.top_k);
    let maximum = ranked[0].1;
    for (_, score) in ranked.iter_mut() {
        // Subtract before dividing: tiny positive temperatures cannot yield inf-inf.
        *score = ((*score - maximum) / parameters.temperature).exp();
    }
    let total: f64 = ranked.iter().map(|(_, weight)| weight).sum();
    let cutoff = parameters.top_p * total;
    let minimum = parameters.min_p * ranked[0].1;
    let mut cumulative = 0.0;
    for &(id, weight) in ranked.iter() {
        if weight >= minimum {
            weights[id] = weight;
        }
        cumulative += weight;
        // Include the threshold-crossing token; p=0 still retains one token.
        if parameters.top_p < 1.0 && cumulative >= cutoff {
            break;
        }
    }
}

/// One positional verification result; a replacement terminates this draft chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verification {
    Accepted(u32),
    Replaced(u32),
}

/// Verify x ~ q against p at the SAME prefix and vocabulary. Both p and q must
/// include their actual sampling filters/penalties; missing q is not supported.
/// The two uniforms must be independent of x and each other. With SequenceRng,
/// consume two fresh draws per verification, even on acceptance, for fixed replay.
///
/// # Errors
/// Rejects domain mismatch, invalid proposal, q[x]=0, or impossible zero residual.
pub fn verify(
    target: &Distribution,
    draft: &Distribution,
    proposed: u32,
    acceptance: Uniform,
    replacement: Uniform,
) -> Result<Verification> {
    let p = target.probabilities();
    let q = draft.probabilities();
    ensure!(p.len() == q.len(), "target/draft vocabulary mismatch");
    let id = usize::try_from(proposed)?;
    ensure!(id < q.len(), "proposal outside vocabulary");
    ensure!(q[id] > 0.0, "proposal has zero draft probability");
    let ratio = (p[id] / q[id]).min(1.0);
    if acceptance.0 < ratio {
        return Ok(Verification::Accepted(proposed));
    }
    let residual: Vec<_> = p.iter().zip(q).map(|(p, q)| (p - q).max(0.0)).collect();
    // Zero residual on a reachable rejection is an invariant failure, not p or q.
    let residual = Distribution::from_weights(&residual)?;
    Ok(Verification::Replaced(residual.sample(replacement)))
}

/// Call ONLY after all proposals were accepted. `target_after_prefix` must be the
/// next target distribution conditioned on that entire accepted prefix, with its
/// updated penalty history. An empty draft chain also permits a target bonus.
pub fn full_accept_bonus(target_after_prefix: &Distribution, uniform: Uniform) -> u32 {
    target_after_prefix.sample(uniform)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parameters(temperature: f64, k: usize, p: f64, min: f64) -> SamplingParameters {
        SamplingParameters::new(temperature, k, p, min, 0.0, 0.0).unwrap()
    }

    fn uniform(value: f64) -> Uniform {
        Uniform::new(value).unwrap()
    }

    fn close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 2.0e-15, "{a} != {e}");
        }
    }

    #[test]
    fn hand_computed_softmax_when_logits_are_zero_and_one() {
        let config = parameters(1.0, 20, 1.0, 0.0);
        let distribution = Distribution::from_bf16(&[0, 0x3f80], &config, &[]).unwrap();
        close(
            distribution.probabilities(),
            &[0.2689414213699951, 0.7310585786300049],
        );
    }

    #[test]
    fn filters_keep_low_ids_when_scores_tie() {
        let cases = [
            (parameters(1.0, 2, 1.0, 0.0), [0.5, 0.5, 0.0, 0.0]),
            (parameters(1.0, 4, 0.5, 0.0), [0.5, 0.5, 0.0, 0.0]),
            (parameters(1.0, 4, 0.0, 0.0), [1.0, 0.0, 0.0, 0.0]),
            (parameters(1.0, 4, 1.0, 1.0), [0.25; 4]),
            (parameters(0.0, 4, 1.0, 0.0), [1.0, 0.0, 0.0, 0.0]),
        ];
        for (config, expected) in cases {
            let distribution = Distribution::from_bf16(&[0x8000, 0, 0, 0], &config, &[]).unwrap();
            close(distribution.probabilities(), &expected);
        }
    }

    #[test]
    fn min_p_removes_low_probability_after_nucleus_selection() {
        let config = parameters(1.0, 3, 0.9, 0.5);
        let distribution = Distribution::from_bf16(&[0x4000, 0x3f80, 0], &config, &[]).unwrap();
        close(distribution.probabilities(), &[1.0, 0.0, 0.0]);
    }

    #[test]
    fn nucleus_uses_top_k_mass_and_includes_threshold_crossing_token() {
        let cases = [
            (parameters(1.0, 2, 0.7, 0.0), [1.0, 0.0, 0.0]),
            (
                parameters(2.0, 2, 0.7, 0.0),
                [0.6224593312018546, 0.3775406687981454, 0.0],
            ),
        ];
        for (config, expected) in cases {
            let distribution = Distribution::from_bf16(&[0x4000, 0x3f80, 0], &config, &[]).unwrap();
            close(distribution.probabilities(), &expected);
        }
    }

    #[test]
    fn penalties_count_prompt_and_accepted_prefix_before_sampling() {
        let config = SamplingParameters::new(1.0, 3, 1.0, 0.0, 1.0, 0.5).unwrap();
        // Scores [2,1,0] become [0,-0.5,0] for prefix [0,0,1].
        let distribution =
            Distribution::from_bf16(&[0x4000, 0x3f80, 0], &config, &[0, 0, 1]).unwrap();
        close(
            distribution.probabilities(),
            &[0.3836517311905507, 0.2326965376188986, 0.3836517311905507],
        );
    }

    #[test]
    fn greedy_uses_penalties_and_negative_penalties_reward_repetition() {
        for (penalty, expected) in [(2.0, 1), (-2.0, 0)] {
            let config = SamplingParameters::new(0.0, 2, 1.0, 0.0, penalty, penalty).unwrap();
            let distribution = Distribution::from_bf16(&[0x3f80, 0], &config, &[0]).unwrap();
            assert_eq!(distribution.sample(uniform(0.5)), expected);
        }
    }

    #[test]
    fn zero_top_k_resolves_to_twenty() {
        let config = parameters(1.0, 0, 1.0, 0.0);
        let distribution = Distribution::from_bf16(&[0; 21], &config, &[]).unwrap();
        close(&distribution.probabilities()[..20], &[0.05; 20]);
        assert_eq!(distribution.probabilities()[20], 0.0);
    }

    #[test]
    fn full_vocabulary_partial_selection_matches_independent_probability_oracle() {
        let logits = (0..248_320)
            .map(|i| {
                let value = f32::from(u16::try_from((i * 37) % 113).unwrap()) / 8.0 - 7.0;
                u16::try_from(value.to_bits() >> 16).unwrap()
            })
            .collect::<Vec<_>>();
        let history = [0, 17, 17, 248_319];
        for (temperature, top_k, top_p, min_p) in [
            (0.0, 20, 1.0, 0.0),
            (0.8, 20, 0.9, 0.05),
            (2.0, 3, 0.5, 1.0),
        ] {
            let parameters =
                SamplingParameters::new(temperature, top_k, top_p, min_p, 0.1, 0.2).unwrap();
            let actual = Distribution::from_bf16(&logits, &parameters, &history).unwrap();
            let expected = crate::engine::sampling::reference::probabilities(
                &logits,
                &history,
                crate::engine::sampling::reference::Parameters {
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    presence_penalty: 0.1,
                    frequency_penalty: 0.2,
                },
            )
            .unwrap();
            assert_eq!(actual.probabilities(), expected);
        }
    }

    #[test]
    fn boundaries_reject_invalid_inputs_once_at_construction() {
        for value in [f64::NAN, f64::INFINITY, -0.1, 2.1] {
            assert!(SamplingParameters::new(value, 20, 1.0, 0.0, 0.0, 0.0).is_err());
        }
        for value in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(SamplingParameters::new(1.0, 20, value, 0.0, 0.0, 0.0).is_err());
            assert!(SamplingParameters::new(1.0, 20, 1.0, value, 0.0, 0.0).is_err());
        }
        for value in [f64::NAN, f64::INFINITY, -2.1, 2.1] {
            assert!(SamplingParameters::new(1.0, 20, 1.0, 0.0, value, 0.0).is_err());
            assert!(SamplingParameters::new(1.0, 20, 1.0, 0.0, 0.0, value).is_err());
        }
        assert!(SamplingParameters::new(2.0, 21, 1.0, 0.0, 0.0, 0.0).is_err());
        assert!(SamplingParameters::new(2.0, 1, 0.0, 1.0, -2.0, 2.0).is_ok());
        for value in [f64::NAN, f64::INFINITY, -0.1, 1.0] {
            assert!(Uniform::new(value).is_err());
        }
    }

    #[test]
    fn nonfinite_logits_are_rejected_even_outside_greedy_support() {
        let config = parameters(0.0, 1, 1.0, 0.0);
        for bits in [0x7f80, 0xff80, 0x7fc0, 0x7f81] {
            assert!(Distribution::from_bf16(&[0x3f80, bits], &config, &[]).is_err());
        }
        assert!(Distribution::from_bf16(&[], &config, &[]).is_err());
        assert!(Distribution::from_bf16(&[0], &config, &[1]).is_err());
        assert!(Distribution::from_weights(&[0.0, 0.0]).is_err());
        for weight in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(Distribution::from_weights(&[1.0, weight]).is_err());
        }
    }

    #[test]
    fn tiny_weights_normalize_without_reciprocal_overflow() {
        let tiny = f64::from_bits(1);
        for weights in [[tiny, tiny * 2.0], [f64::MAX / 2.0, f64::MAX]] {
            let distribution = Distribution::from_weights(&weights).unwrap();
            close(distribution.probabilities(), &[1.0 / 3.0, 2.0 / 3.0]);
        }
    }

    #[test]
    fn tiny_temperature_and_extreme_finite_bf16_preserve_maximum() {
        let config = parameters(f64::from_bits(1), 3, 1.0, 0.0);
        for logits in [[0x7f7f, 0xff7f, 0x7f7f], [1, 0, 1]] {
            let distribution = Distribution::from_bf16(&logits, &config, &[]).unwrap();
            close(distribution.probabilities(), &[0.5, 0.0, 0.5]);
        }
    }

    #[test]
    fn inverse_cdf_skips_zero_mass_and_respects_exact_boundaries() {
        let distribution = Distribution::from_weights(&[0.0, 1.0, 0.0, 3.0, 0.0]).unwrap();
        assert_eq!(distribution.sample(uniform(0.0)), 1);
        assert_eq!(distribution.sample(uniform(0.25)), 3);
        assert_eq!(distribution.sample(uniform(1.0 - f64::EPSILON)), 3);
    }

    #[test]
    fn seeded_replay_uses_specified_words_and_independent_sequence_state() {
        let mut words = SequenceRng::new(0);
        assert_eq!(words.next_word(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(words.next_word(), 0x6e78_9e6a_a1b9_65f4);
        let distribution = Distribution::from_weights(&[1.0, 1.0]).unwrap();
        let mut first = SequenceRng::new(0);
        let mut second = SequenceRng::new(0);
        let mut unrelated = SequenceRng::new(37);
        assert_eq!(distribution.sample_seeded(&mut first), 1);
        assert_eq!(distribution.sample_seeded(&mut first), 0);
        assert_eq!(distribution.sample_seeded(&mut second), 1);
        assert_eq!(distribution.sample_seeded(&mut second), 0);
        for _ in 0..32 {
            unrelated.next_uniform();
            assert_eq!(
                distribution.sample_seeded(&mut first),
                distribution.sample_seeded(&mut second)
            );
        }
    }

    #[test]
    fn rejection_samples_residual_with_a_separate_uniform() {
        let p = Distribution::from_weights(&[2.0, 1.0, 1.0, 0.0]).unwrap();
        let q = Distribution::from_weights(&[1.0, 0.0, 1.0, 2.0]).unwrap();
        for (replacement, expected) in [(0.25, 0), (0.75, 1)] {
            assert_eq!(
                verify(&p, &q, 3, uniform(0.0), uniform(replacement)).unwrap(),
                Verification::Replaced(expected)
            );
        }
        assert!(verify(&p, &q, 1, uniform(0.0), uniform(0.0)).is_err());
        assert!(verify(&p, &q, 4, uniform(0.0), uniform(0.0)).is_err());
        let other = Distribution::from_weights(&[1.0]).unwrap();
        assert!(verify(&p, &other, 0, uniform(0.0), uniform(0.0)).is_err());
    }

    #[test]
    fn equal_distributions_accept_without_constructing_zero_residual() {
        let p = Distribution::from_weights(&[1.0, 1.0]).unwrap();
        assert_eq!(
            verify(&p, &p, 0, uniform(1.0 - f64::EPSILON), uniform(0.0)).unwrap(),
            Verification::Accepted(0)
        );
    }

    #[test]
    fn tiny_positive_residual_is_normalized_not_replaced_by_target() {
        let tiny = f64::from_bits(1);
        let p = Distribution::from_weights(&[tiny, 1.0, 0.0]).unwrap();
        let q = Distribution::from_weights(&[0.0, 1.0, tiny]).unwrap();
        assert_eq!(
            verify(&p, &q, 2, uniform(0.0), uniform(0.9)).unwrap(),
            Verification::Replaced(0)
        );
    }

    fn compositions() -> Vec<[u32; 3]> {
        (0..=4)
            .flat_map(|a| (0..=4 - a).map(move |b| [a, b, 4 - a - b]))
            .collect()
    }

    fn grid(index: u32, count: u32) -> Uniform {
        uniform((f64::from(index) + 0.5) / f64::from(count))
    }

    fn enumerate_marginal(p: &Distribution, q: &Distribution) -> [u32; 3] {
        let mut counts = [0; 3];
        for proposal in 0..4 {
            let token = q.sample(grid(proposal, 4));
            for accept in 0..12 {
                for replace in 0..12 {
                    let result = verify(p, q, token, grid(accept, 12), grid(replace, 12)).unwrap();
                    let token = match result {
                        Verification::Accepted(token) | Verification::Replaced(token) => token,
                    };
                    counts[usize::try_from(token).unwrap()] += 1;
                }
            }
        }
        counts
    }

    #[test]
    fn exact_enumeration_recovers_every_quarter_mass_target_on_three_tokens() {
        // 225 p/q pairs, each with 4*12*12 independent Cartesian-grid outcomes.
        // 12 is divisible by every possible acceptance/residual denominator 1..4.
        for p_counts in compositions() {
            for q_counts in compositions() {
                let p = Distribution::from_weights(&p_counts.map(f64::from)).unwrap();
                let q = Distribution::from_weights(&q_counts.map(f64::from)).unwrap();
                assert_eq!(
                    enumerate_marginal(&p, &q),
                    p_counts.map(|count| count * 144)
                );
            }
        }
    }

    #[test]
    fn full_accept_bonus_uses_next_target_and_updated_penalty_prefix() {
        let p = Distribution::from_weights(&[1.0, 0.0]).unwrap();
        assert_eq!(
            verify(&p, &p, 0, uniform(0.8), uniform(0.2)).unwrap(),
            Verification::Accepted(0)
        );
        let config = SamplingParameters::new(0.0, 2, 1.0, 0.0, 2.0, 0.0).unwrap();
        let next = Distribution::from_bf16(&[0x3f80, 0], &config, &[0]).unwrap();
        assert_eq!(full_accept_bonus(&next, uniform(0.5)), 1);
        let target = Distribution::from_weights(&[1.0, 3.0]).unwrap();
        let mut counts = [0; 2];
        for draw in 0..4 {
            counts[usize::try_from(full_accept_bonus(&target, grid(draw, 4))).unwrap()] += 1;
        }
        assert_eq!(counts, [1, 3]);
    }
}
