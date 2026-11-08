//! Sequence-local host sampling of full BF16 logits from the actual stream target.
use crate::{
    engine::sampling::distribution::{Distribution, SamplingParameters, SequenceRng},
    kernels::sampling_request::Request,
};
use anyhow::{Context as _, Result, ensure};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const ROW_DUMP_ENV: &str = "MESH_SPECIALIZE_SAMPLING_ROW_DUMP";

/// Opt-in copy of every checked logit row: `row-NNN.bf16le` (SHA-256 equals the
/// row's `logits_sha256_le_bf16`), its exact `row-NNN.f32le` widening, and
/// `rows.json` with each row's penalty history. Rewritten per row, so after the
/// run it describes exactly the reported `independent_probability_check.rows`.
struct RowDump {
    directory: PathBuf,
    manifest: Vec<serde_json::Value>,
}

impl RowDump {
    fn current(check: bool) -> Result<Option<Self>> {
        let directory = match std::env::var_os(ROW_DUMP_ENV) {
            None => return Ok(None),
            Some(value) => PathBuf::from(value),
        };
        ensure!(
            check && directory.is_absolute(),
            "{ROW_DUMP_ENV} needs an absolute directory and MESH_SPECIALIZE_SAMPLING_CHECK=on"
        );
        std::fs::create_dir_all(&directory)
            .with_context(|| format!("create {}", directory.display()))?;
        Ok(Some(Self {
            directory,
            manifest: Vec::new(),
        }))
    }

    fn write(&mut self, logits: &[u16], history: &[u32], prompt_tokens: usize) -> Result<String> {
        let row = self.manifest.len();
        let bf16: Vec<u8> = logits.iter().flat_map(|w| w.to_le_bytes()).collect();
        let f32: Vec<u8> = logits
            .iter()
            .flat_map(|&w| f32::from_bits(u32::from(w) << 16).to_le_bytes())
            .collect();
        let names = [
            format!("row-{row:03}.bf16le"),
            format!("row-{row:03}.f32le"),
        ];
        for (name, bytes) in names.iter().zip([&bf16, &f32]) {
            std::fs::write(self.directory.join(name), bytes)
                .with_context(|| format!("write sampling row {name}"))?;
        }
        let bf16_sha = hex::encode(Sha256::digest(&bf16));
        self.manifest
            .push(serde_json::json!({"row":row,"vocabulary":logits.len(),
            "logits_sha256_le_bf16":bf16_sha,"bf16le_file":names[0],"f32le_file":names[1],
            "f32le_sha256":hex::encode(Sha256::digest(&f32)),"history_tokens":history.len(),
            "prompt_tokens":prompt_tokens,"history_token_ids":history}));
        let manifest = serde_json::json!({"schema":"mesh-sampling-row-dump-v1",
            "history_scope":"prompt plus generated tokens before this row; penalty counts use all of it",
            "rows":self.manifest});
        std::fs::write(
            self.directory.join("rows.json"),
            serde_json::to_vec_pretty(&manifest)?,
        )
        .context("write sampling row manifest")?;
        Ok(bf16_sha)
    }

    fn report(&self) -> serde_json::Value {
        serde_json::json!({"directory":self.directory,"rows":self.manifest.len(),
            "manifest":"rows.json"})
    }
}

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
    prompt_tokens: usize,
    row_dump: Option<RowDump>,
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
            row_dump: RowDump::current(check)?,
            prompt_tokens: 0,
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
            self.prompt_tokens = prompt.len();
            if let Some(dump) = &mut self.row_dump {
                dump.manifest.clear();
            }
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
        let mut report = serde_json::json!({"request":self.request,"sampled_outputs":self.outputs,
            "independent_probability_check":{"enabled":self.check,"rows":self.checked_rows,"absolute_tolerance":1e-12},
            "scope":"actual ordinary stream logits; sequence-local seeded host sampler, no speculative qualification"});
        if let Some(dump) = &self.row_dump {
            report["row_dump"] = dump.report();
        }
        report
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
        let digest = digest.finalize();
        if let Some(dump) = &mut self.row_dump {
            let dumped = dump.write(logits, &self.history, self.prompt_tokens)?;
            ensure!(
                dumped == hex::encode(digest),
                "dumped row hash differs from checked row"
            );
        }
        self.checked_rows.push(
            serde_json::json!({"vocabulary":logits.len(),"history_tokens":self.history.len(),
            "support":support,"support_mismatches":0,"max_absolute_error":worst,
            "logits_sha256_le_bf16":hex::encode(digest)}),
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

    #[test]
    fn row_dump_bytes_hash_like_the_checked_row() {
        let directory =
            std::env::temp_dir().join(format!("mesh-sampling-row-dump-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let mut dump = RowDump {
            directory: directory.clone(),
            manifest: Vec::new(),
        };
        let logits = [0x3f80_u16, 0xc000, 0x0001];
        let sha = dump.write(&logits, &[5, 6, 7], 2).unwrap();
        let bf16 = std::fs::read(directory.join("row-000.bf16le")).unwrap();
        assert_eq!(hex::encode(Sha256::digest(&bf16)), sha);
        let f32 = std::fs::read(directory.join("row-000.f32le")).unwrap();
        let widened: Vec<f32> = f32
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(widened[..2], [1.0, -2.0]);
        assert_eq!(widened[2].to_bits(), 0x0001_0000);
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.join("rows.json")).unwrap()).unwrap();
        assert_eq!(
            manifest["rows"][0]["history_token_ids"],
            serde_json::json!([5, 6, 7])
        );
        assert_eq!(manifest["rows"][0]["prompt_tokens"], 2);
        std::fs::remove_dir_all(directory).unwrap();
    }
}
