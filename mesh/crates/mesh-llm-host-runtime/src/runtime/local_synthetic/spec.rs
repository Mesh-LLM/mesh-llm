//! Synthetic model specifications and `MESH_LLM_SIM_RUNTIME` scenario parsing.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

use crate::mesh::ModelWorkloadClass;
use crate::models::{CapabilityLevel, ModelCapabilities};

/// Environment variable enabling the synthetic runtime and optional JSON scenario.
/// An empty value counts as unset.
pub(crate) const SIM_RUNTIME_ENV: &str = "MESH_LLM_SIM_RUNTIME";

/// URI prefix identifying a virtual synthetic model requiring no files on disk.
pub(crate) const SIM_MODEL_PREFIX: &str = "sim://";

const GIB: u64 = 1024 * 1024 * 1024;
const DEFAULT_CONTEXT_LENGTH: u32 = 32_768;
const DEFAULT_SLOTS: usize = 4;
const DEFAULT_EMBEDDING_DIMS: u32 = 384;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SyntheticWorkload {
    #[default]
    Causal,
    Embedding,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SyntheticModelSpec {
    pub(crate) id: String,
    pub(crate) size_bytes: u64,
    #[serde(default = "default_context_length")]
    pub(crate) context_length: u32,
    #[serde(default = "default_slots")]
    pub(crate) slots: usize,
    #[serde(default = "default_layer_count")]
    pub(crate) layer_count: u32,
    #[serde(default)]
    pub(crate) vision: bool,
    #[serde(default)]
    pub(crate) audio: bool,
    #[serde(default)]
    pub(crate) reasoning: bool,
    #[serde(default = "default_true")]
    pub(crate) tool_use: bool,
    #[serde(default)]
    pub(crate) moe: bool,
    #[serde(default)]
    pub(crate) workload: SyntheticWorkload,
    #[serde(default)]
    pub(crate) embedding_dimensions: Option<u32>,
    #[serde(default)]
    pub(crate) reply_template: Option<String>,
}

impl SyntheticModelSpec {
    pub(crate) fn capabilities(&self) -> ModelCapabilities {
        let level = |enabled: bool| {
            if enabled {
                CapabilityLevel::Supported
            } else {
                CapabilityLevel::default()
            }
        };
        ModelCapabilities {
            multimodal: self.vision || self.audio,
            vision: level(self.vision),
            audio: level(self.audio),
            reasoning: level(self.reasoning),
            tool_use: level(self.tool_use && self.workload == SyntheticWorkload::Causal),
            moe: self.moe,
            system_one: CapabilityLevel::default(),
        }
        .normalize()
    }

    pub(crate) fn workload_class(&self) -> ModelWorkloadClass {
        match self.workload {
            SyntheticWorkload::Causal => ModelWorkloadClass::CausalGeneration,
            SyntheticWorkload::Embedding => ModelWorkloadClass::Embedding,
        }
    }

    pub(crate) fn effective_embedding_dimensions(&self) -> u32 {
        self.embedding_dimensions.unwrap_or(DEFAULT_EMBEDDING_DIMS)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SyntheticInitialFaults {
    #[serde(default)]
    pub(crate) fail_load_error: Option<String>,
    #[serde(default)]
    pub(crate) fail_next_requests: u32,
    #[serde(default)]
    pub(crate) fail_error_kind: Option<String>,
    #[serde(default)]
    pub(crate) fail_error_message: Option<String>,
    #[serde(default)]
    pub(crate) fail_mid_stream_after_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) stall_after_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) stall_ms: u64,
    #[serde(default)]
    pub(crate) override_reply: Option<String>,
    #[serde(default)]
    pub(crate) force_tool_call: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SyntheticRuntimeConfig {
    #[serde(default)]
    pub(crate) load_delay_ms: u64,
    #[serde(default)]
    pub(crate) ttft_ms: u64,
    #[serde(default)]
    pub(crate) token_delay_ms: u64,
    #[serde(default)]
    pub(crate) default_reply: Option<String>,
    #[serde(default)]
    pub(crate) models: BTreeMap<String, SyntheticModelSpec>,
    #[serde(default)]
    pub(crate) faults: SyntheticInitialFaults,
}

fn default_context_length() -> u32 {
    DEFAULT_CONTEXT_LENGTH
}

fn default_slots() -> usize {
    DEFAULT_SLOTS
}

fn default_layer_count() -> u32 {
    32
}

fn default_true() -> bool {
    true
}

pub(crate) fn raw_runtime_env() -> Option<String> {
    std::env::var(SIM_RUNTIME_ENV)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub(crate) fn runtime_env_enabled() -> bool {
    let Some(raw) = raw_runtime_env() else {
        return false;
    };
    !matches!(raw.to_ascii_lowercase().as_str(), "0" | "false" | "off")
}

pub(crate) fn load_runtime_config() -> Result<SyntheticRuntimeConfig> {
    let Some(raw) = raw_runtime_env() else {
        return Ok(SyntheticRuntimeConfig::default());
    };
    parse_runtime_config(&raw)
}

pub(crate) fn parse_runtime_config(raw: &str) -> Result<SyntheticRuntimeConfig> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "1" | "true" | "on" | "yes"
        )
    {
        return Ok(SyntheticRuntimeConfig::default());
    }
    if trimmed.starts_with('{') {
        return serde_json::from_str(trimmed)
            .with_context(|| format!("parse inline JSON from {SIM_RUNTIME_ENV}"));
    }
    let path = trimmed.strip_prefix('@').unwrap_or(trimmed).trim();
    let file_path = Path::new(path);
    let content = std::fs::read_to_string(file_path)
        .with_context(|| format!("read synthetic runtime scenario {}", file_path.display()))?;
    serde_json::from_str(&content)
        .with_context(|| format!("parse synthetic runtime scenario {}", file_path.display()))
}

pub(crate) fn is_synthetic_model_ref(raw: &str) -> bool {
    raw.trim().starts_with(SIM_MODEL_PREFIX)
}

pub(crate) fn parse_synthetic_model_ref(raw: &str) -> Result<Option<SyntheticModelSpec>> {
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix(SIM_MODEL_PREFIX) else {
        return Ok(None);
    };
    let (name_part, query_part) = rest.split_once('?').unwrap_or((rest, ""));
    let name = name_part.trim().trim_end_matches('/');
    if name.is_empty() {
        bail!("synthetic model ref '{trimmed}' is missing a model name after '{SIM_MODEL_PREFIX}'");
    }

    let config = load_runtime_config()?;
    let mut spec = config
        .models
        .get(name)
        .cloned()
        .or_else(|| built_in_model(name))
        .unwrap_or_else(|| SyntheticModelSpec {
            id: name.to_string(),
            size_bytes: 4 * GIB,
            context_length: DEFAULT_CONTEXT_LENGTH,
            slots: DEFAULT_SLOTS,
            layer_count: 32,
            vision: false,
            audio: false,
            reasoning: false,
            tool_use: true,
            moe: false,
            workload: SyntheticWorkload::Causal,
            embedding_dimensions: None,
            reply_template: None,
        });

    if !query_part.is_empty() {
        apply_query_overrides(&mut spec, query_part)?;
    }
    validate_model_spec(&spec)?;
    Ok(Some(spec))
}

const MAX_SYNTHETIC_EMBEDDING_DIMENSIONS: u32 = 65_536;

fn validate_model_spec(spec: &SyntheticModelSpec) -> Result<()> {
    anyhow::ensure!(
        spec.size_bytes >= 1,
        "synthetic model '{}' size_bytes must be at least 1 byte",
        spec.id
    );
    if let Some(dims) = spec.embedding_dimensions {
        anyhow::ensure!(
            (1..=MAX_SYNTHETIC_EMBEDDING_DIMENSIONS).contains(&dims),
            "synthetic model '{}' embedding_dimensions must be in 1..={MAX_SYNTHETIC_EMBEDDING_DIMENSIONS}, got {dims}",
            spec.id
        );
    }
    Ok(())
}

fn built_in_model(name: &str) -> Option<SyntheticModelSpec> {
    let spec = match name {
        "small-1b" => SyntheticModelSpec {
            id: "sim-small-1b".into(),
            size_bytes: GIB,
            context_length: 32_768,
            slots: 4,
            layer_count: 16,
            vision: false,
            audio: false,
            reasoning: false,
            tool_use: true,
            moe: false,
            workload: SyntheticWorkload::Causal,
            embedding_dimensions: None,
            reply_template: None,
        },
        "qwen3-8b" => SyntheticModelSpec {
            id: "sim-qwen3-8b".into(),
            size_bytes: 5 * GIB,
            context_length: 32_768,
            slots: 4,
            layer_count: 36,
            vision: false,
            audio: false,
            reasoning: true,
            tool_use: true,
            moe: false,
            workload: SyntheticWorkload::Causal,
            embedding_dimensions: None,
            reply_template: None,
        },
        "vision-7b" => SyntheticModelSpec {
            id: "sim-vision-7b".into(),
            size_bytes: 6 * GIB,
            context_length: 32_768,
            slots: 4,
            layer_count: 32,
            vision: true,
            audio: false,
            reasoning: false,
            tool_use: true,
            moe: false,
            workload: SyntheticWorkload::Causal,
            embedding_dimensions: None,
            reply_template: None,
        },
        "coder-32b" => SyntheticModelSpec {
            id: "sim-coder-32b".into(),
            size_bytes: 20 * GIB,
            context_length: 65_536,
            slots: 4,
            layer_count: 64,
            vision: false,
            audio: false,
            reasoning: true,
            tool_use: true,
            moe: false,
            workload: SyntheticWorkload::Causal,
            embedding_dimensions: None,
            reply_template: None,
        },
        "llama-70b" => SyntheticModelSpec {
            id: "sim-llama-70b".into(),
            size_bytes: 42 * GIB,
            context_length: 65_536,
            slots: 4,
            layer_count: 80,
            vision: false,
            audio: false,
            reasoning: false,
            tool_use: true,
            moe: false,
            workload: SyntheticWorkload::Causal,
            embedding_dimensions: None,
            reply_template: None,
        },
        "moe-120b" => SyntheticModelSpec {
            id: "sim-moe-120b".into(),
            size_bytes: 65 * GIB,
            context_length: 65_536,
            slots: 4,
            layer_count: 48,
            vision: false,
            audio: false,
            reasoning: true,
            tool_use: true,
            moe: true,
            workload: SyntheticWorkload::Causal,
            embedding_dimensions: None,
            reply_template: None,
        },
        "embed-small" => SyntheticModelSpec {
            id: "sim-embed-small".into(),
            size_bytes: GIB / 2,
            context_length: 8_192,
            slots: 8,
            layer_count: 12,
            vision: false,
            audio: false,
            reasoning: false,
            tool_use: false,
            moe: false,
            workload: SyntheticWorkload::Embedding,
            embedding_dimensions: Some(DEFAULT_EMBEDDING_DIMS),
            reply_template: None,
        },
        _ => return None,
    };
    Some(spec)
}

fn apply_query_overrides(spec: &mut SyntheticModelSpec, query: &str) -> Result<()> {
    for pair in query.split('&').filter(|entry| !entry.is_empty()) {
        let (key, value) = pair
            .split_once('=')
            .with_context(|| format!("invalid synthetic model parameter '{pair}'"))?;
        match key {
            "id" => spec.id = value.to_string(),
            "size_gb" => {
                let gb: f64 = value
                    .parse()
                    .with_context(|| format!("invalid size_gb '{value}'"))?;
                let scaled = gb * GIB as f64;
                anyhow::ensure!(
                    gb.is_finite()
                        && gb > 0.0
                        && scaled.is_finite()
                        && (1.0..18_446_744_073_709_551_616.0).contains(&scaled),
                    "size_gb must produce a byte count between 1 and u64::MAX"
                );
                spec.size_bytes = scaled as u64;
            }
            "ctx" | "ctx_size" => {
                spec.context_length = value
                    .parse()
                    .with_context(|| format!("invalid ctx '{value}'"))?;
            }
            "slots" => {
                spec.slots = value
                    .parse()
                    .with_context(|| format!("invalid slots '{value}'"))?;
            }
            "layers" => {
                spec.layer_count = value
                    .parse()
                    .with_context(|| format!("invalid layers '{value}'"))?;
            }
            "vision" => spec.vision = parse_bool(key, value)?,
            "audio" => spec.audio = parse_bool(key, value)?,
            "reasoning" => spec.reasoning = parse_bool(key, value)?,
            "tools" | "tool_use" => spec.tool_use = parse_bool(key, value)?,
            "moe" => spec.moe = parse_bool(key, value)?,
            "embedding" => {
                spec.workload = if parse_bool(key, value)? {
                    SyntheticWorkload::Embedding
                } else {
                    SyntheticWorkload::Causal
                };
            }
            "dims" => {
                let dims: u32 = value
                    .parse()
                    .with_context(|| format!("invalid dims '{value}'"))?;
                anyhow::ensure!(dims > 0, "dims must be greater than zero");
                spec.embedding_dimensions = Some(dims);
            }
            other => bail!("unknown synthetic model query parameter '{other}'"),
        }
    }
    Ok(())
}

fn parse_bool(key: &str, value: &str) -> Result<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("invalid boolean value '{value}' for '{key}'"),
    }
}

#[cfg(test)]
pub(in crate::runtime) struct SimRuntimeEnvGuard {
    prev: Option<std::ffi::OsString>,
}

#[cfg(test)]
impl SimRuntimeEnvGuard {
    pub(in crate::runtime) fn set(value: Option<&str>) -> Self {
        let prev = std::env::var_os(SIM_RUNTIME_ENV);
        match value {
            // SAFETY: every test constructing SimRuntimeEnvGuard is marked #[serial(sim_runtime_env)].
            Some(v) => unsafe { std::env::set_var(SIM_RUNTIME_ENV, v) },
            // SAFETY: every test constructing SimRuntimeEnvGuard is marked #[serial(sim_runtime_env)].
            None => unsafe { std::env::remove_var(SIM_RUNTIME_ENV) },
        }
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for SimRuntimeEnvGuard {
    fn drop(&mut self) {
        match self.prev.take() {
            // SAFETY: every test constructing SimRuntimeEnvGuard is marked #[serial(sim_runtime_env)].
            Some(v) => unsafe { std::env::set_var(SIM_RUNTIME_ENV, v) },
            // SAFETY: every test constructing SimRuntimeEnvGuard is marked #[serial(sim_runtime_env)].
            None => unsafe { std::env::remove_var(SIM_RUNTIME_ENV) },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    #[serial(sim_runtime_env)]
    fn parses_builtin_and_parameterized_synthetic_refs() {
        let _guard = SimRuntimeEnvGuard::set(None);
        let qwen = parse_synthetic_model_ref("sim://qwen3-8b")
            .unwrap()
            .expect("should parse");
        assert_eq!(qwen.id, "sim-qwen3-8b");
        assert_eq!(qwen.size_bytes, 5 * GIB);
        assert!(qwen.reasoning);
        assert!(qwen.tool_use);

        let custom = parse_synthetic_model_ref(
            "sim://custom-vl?size_gb=12.5&ctx=16384&vision=true&reasoning=true&moe=true",
        )
        .unwrap()
        .expect("should parse custom ref");
        assert_eq!(custom.id, "custom-vl");
        assert_eq!(custom.size_bytes, (12.5 * GIB as f64) as u64);
        assert_eq!(custom.context_length, 16_384);
        assert!(custom.vision);
        assert!(custom.reasoning);
        assert!(custom.moe);
    }

    #[test]
    #[serial(sim_runtime_env)]
    fn disabled_values_return_default_runtime_config() {
        for raw in ["0", "false", "off", "OFF"] {
            let cfg = parse_runtime_config(raw).expect("disabled value should not fail");
            assert_eq!(cfg, SyntheticRuntimeConfig::default());
        }
    }

    #[test]
    #[serial(sim_runtime_env)]
    fn invalid_scenario_file_propagates_error() {
        let _guard = SimRuntimeEnvGuard::set(Some("@/nonexistent/path/missing-scenario.json"));
        let err = parse_synthetic_model_ref("sim://qwen3-8b")
            .expect_err("invalid scenario path must not fall back to defaults");
        assert!(
            err.to_string().contains("missing-scenario.json"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    #[serial(sim_runtime_env)]
    fn oversized_embedding_dimensions_are_rejected() {
        let _guard = SimRuntimeEnvGuard::set(None);
        let uri_err = parse_synthetic_model_ref("sim://embed-small?dims=4294967295")
            .expect_err("oversized URI dims must fail");
        assert!(
            uri_err.to_string().contains("embedding_dimensions"),
            "unexpected URI error: {uri_err:#}"
        );
        assert!(parse_synthetic_model_ref("sim://embed-small?dims=0").is_err());
        assert!(parse_synthetic_model_ref("sim://embed-small?dims=384").is_ok());

        let _scenario = SimRuntimeEnvGuard::set(Some(
            r#"{"models":{"embed-huge":{"id":"embed-huge","size_bytes":1048576,"workload":"embedding","embedding_dimensions":1000000}}}"#,
        ));
        let scenario_err = parse_synthetic_model_ref("sim://embed-huge")
            .expect_err("oversized scenario dims must fail");
        assert!(
            scenario_err.to_string().contains("embedding_dimensions"),
            "expected embedding_dimensions validation error, got: {scenario_err:#}"
        );

        let _valid_scenario = SimRuntimeEnvGuard::set(Some(
            r#"{"models":{"embed-ok":{"id":"embed-ok","size_bytes":1048576,"workload":"embedding","embedding_dimensions":384}}}"#,
        ));
        let parsed = parse_synthetic_model_ref("sim://embed-ok")
            .expect("valid scenario dims should parse")
            .expect("should resolve scenario model");
        assert_eq!(parsed.id, "embed-ok");
        assert_eq!(parsed.embedding_dimensions, Some(384));
    }

    #[test]
    #[serial(sim_runtime_env)]
    fn non_synthetic_ref_returns_none() {
        let _guard = SimRuntimeEnvGuard::set(None);
        assert!(
            parse_synthetic_model_ref("Qwen3-8B-Q4_K_M")
                .unwrap()
                .is_none()
        );
    }
}
