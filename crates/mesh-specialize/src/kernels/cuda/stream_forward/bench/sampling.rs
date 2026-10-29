//! Sequence-local host sampling of full BF16 logits from the actual stream target.
use crate::{
    engine::sampling::distribution::{Distribution, SamplingParameters, SequenceRng},
    kernels::sampling_request::Request,
};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};

#[cfg(not(test))]
#[path = "../../../../../reference/sampling_distribution.rs"]
mod reference;
#[cfg(test)]
use crate::engine::sampling::reference;

pub(super) struct Sampler {
    request: Request,
    parameters: SamplingParameters,
    rng: SequenceRng,
    history: Vec<u32>,
    pub(super) outputs: usize,
    check: bool,
    checked_rows: Vec<serde_json::Value>,
}

impl Sampler {
    pub(super) fn new(request: Request) -> Result<Self> {
        let check = match std::env::var("MESH_SPECIALIZE_SAMPLING_CHECK") {
            Err(std::env::VarError::NotPresent) => false,
            Ok(value) if value == "off" => false,
            Ok(value) if value == "on" => true,
            _ => anyhow::bail!("MESH_SPECIALIZE_SAMPLING_CHECK must be off or on"),
        };
        Ok(Self {
            parameters: request.parameters()?,
            rng: SequenceRng::new(request.seed),
            request,
            history: Vec::new(),
            outputs: 0,
            check,
            checked_rows: Vec::new(),
        })
    }

    pub(super) fn select(&mut self, logits: &[u16], prompt: Option<&[u32]>) -> Result<u32> {
        if let Some(prompt) = prompt {
            self.history.clear();
            self.history.extend_from_slice(prompt);
            self.rng = SequenceRng::new(self.request.seed);
            self.outputs = 0;
            self.checked_rows.clear();
        }
        ensure!(
            !self.history.is_empty(),
            "sampled sequence must begin with its prompt"
        );
        let distribution = Distribution::from_bf16(logits, &self.parameters, &self.history)?;
        if self.check {
            self.check_distribution(logits, &distribution)?;
        }
        let token = distribution.sample_seeded(&mut self.rng);
        self.history.push(token);
        self.outputs += 1;
        Ok(token)
    }

    pub(super) fn report(&self) -> serde_json::Value {
        serde_json::json!({"request":self.request,"sampled_outputs":self.outputs,
            "independent_probability_check":{"enabled":self.check,"rows":self.checked_rows,"absolute_tolerance":1e-12},
            "scope":"actual ordinary stream logits; sequence-local seeded host sampler, no speculative qualification"})
    }

    fn check_distribution(&mut self, logits: &[u16], actual: &Distribution) -> Result<()> {
        let request = &self.request;
        let expected = reference::probabilities(
            logits,
            &self.history,
            reference::Parameters {
                temperature: request.temperature,
                top_k: request.top_k,
                top_p: request.top_p,
                min_p: request.min_p,
                presence_penalty: request.presence_penalty,
                frequency_penalty: request.frequency_penalty,
            },
        )
        .map_err(anyhow::Error::msg)?;
        let mut worst = 0.0_f64;
        let mut support = 0;
        for (&a, &b) in actual.probabilities().iter().zip(&expected) {
            ensure!(
                (a == 0.0) == (b == 0.0),
                "independent probability support mismatch"
            );
            let error = (a - b).abs();
            ensure!(error <= 1e-12, "independent probability error {error}");
            worst = worst.max(error);
            support += usize::from(b > 0.0);
        }
        let mut digest = Sha256::new();
        for &word in logits {
            digest.update(word.to_le_bytes());
        }
        self.checked_rows.push(
            serde_json::json!({"vocabulary":logits.len(),"history_tokens":self.history.len(),
            "support":support,"support_mismatches":0,"max_absolute_error":worst,
            "logits_sha256_le_bf16":hex::encode(digest.finalize())}),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seeded_sequences_replay_after_warmup_and_ignore_interleaving() {
        let request = Request {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.1,
            frequency_penalty: 0.1,
            seed: 42,
        };
        let mut first = Sampler::new(request.clone()).unwrap();
        let mut other = Sampler::new(Request {
            seed: 99,
            ..request.clone()
        })
        .unwrap();
        let mut replay = Sampler::new(request).unwrap();
        let a = first.select(&[0, 0x3f80], Some(&[0])).unwrap();
        assert_eq!(a, replay.select(&[0, 0x3f80], Some(&[0])).unwrap());
        other.select(&[0, 0], Some(&[1])).unwrap();
        for _ in 0..16 {
            other.select(&[0, 0], None).unwrap();
            assert_eq!(
                first.select(&[0, 0x3f80], None).unwrap(),
                replay.select(&[0, 0x3f80], None).unwrap()
            );
        }
        assert_eq!(a, first.select(&[0, 0x3f80], Some(&[0])).unwrap());
        assert_eq!(first.outputs, 1);
    }
}
