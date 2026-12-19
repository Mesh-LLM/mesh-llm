//! Process-wide fault injection and observability state for the synthetic runtime.
//!
//! Exposed through `GET /api/sim/state` and `POST /api/sim/fault` on the
//! trusted-local management API when compiled with `--features synthetic-runtime`.

use serde::{Deserialize, Serialize};
use skippy_inference_api::InferenceError;
use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};

use super::spec::{SyntheticInitialFaults, SyntheticRuntimeConfig, load_runtime_config};

static CONTROL: LazyLock<Mutex<SyntheticControlInner>> =
    LazyLock::new(|| Mutex::new(SyntheticControlInner::from_env()));

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct SyntheticFaultConfig {
    pub(crate) fail_load_error: Option<String>,
    pub(crate) fail_next_requests: u32,
    pub(crate) fail_error_kind: Option<String>,
    pub(crate) fail_error_message: Option<String>,
    pub(crate) fail_mid_stream_after_tokens: Option<usize>,
    pub(crate) stall_after_tokens: Option<usize>,
    pub(crate) stall_ms: u64,
    pub(crate) ttft_ms: u64,
    pub(crate) token_delay_ms: u64,
    pub(crate) override_reply: Option<String>,
    pub(crate) force_tool_call: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct SyntheticCounters {
    pub(crate) total_requests: u64,
    pub(crate) streaming_requests: u64,
    pub(crate) tool_call_requests: u64,
    pub(crate) embedding_requests: u64,
    pub(crate) faulted_requests: u64,
    pub(crate) cancelled_requests: u64,
    pub(crate) last_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SyntheticStateSnapshot {
    pub(crate) synthetic_runtime_active: bool,
    pub(crate) hardware_persona: Option<String>,
    pub(crate) loaded_models: Vec<String>,
    pub(crate) faults: SyntheticFaultConfig,
    pub(crate) counters: SyntheticCounters,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct SyntheticFaultPatch {
    #[serde(default)]
    pub(crate) reset: bool,
    #[serde(default)]
    pub(crate) fail_load_error: Option<String>,
    #[serde(default)]
    pub(crate) clear_fail_load: bool,
    #[serde(default)]
    pub(crate) fail_next_requests: Option<u32>,
    #[serde(default)]
    pub(crate) fail_error_kind: Option<String>,
    #[serde(default)]
    pub(crate) fail_error_message: Option<String>,
    #[serde(default)]
    pub(crate) fail_mid_stream_after_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) clear_mid_stream_fault: bool,
    #[serde(default)]
    pub(crate) stall_after_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) stall_ms: Option<u64>,
    #[serde(default)]
    pub(crate) ttft_ms: Option<u64>,
    #[serde(default)]
    pub(crate) token_delay_ms: Option<u64>,
    #[serde(default)]
    pub(crate) override_reply: Option<String>,
    #[serde(default)]
    pub(crate) clear_override_reply: bool,
    #[serde(default)]
    pub(crate) force_tool_call: Option<bool>,
}

#[derive(Debug, Clone)]
pub(crate) struct RequestPlan {
    pub(crate) counter_generation: u64,
    pub(crate) immediate_error: Option<InferenceError>,
    pub(crate) ttft_ms: u64,
    pub(crate) token_delay_ms: u64,
    pub(crate) fail_mid_stream_after_tokens: Option<usize>,
    pub(crate) mid_stream_error_message: String,
    pub(crate) stall_after_tokens: Option<usize>,
    pub(crate) stall_ms: u64,
    pub(crate) override_reply: Option<String>,
    pub(crate) default_reply: Option<String>,
    pub(crate) force_tool_call: bool,
}

#[derive(Debug)]
struct SyntheticControlInner {
    load_delay_ms: u64,
    default_reply: Option<String>,
    loaded_models: BTreeMap<String, usize>,
    faults: SyntheticFaultConfig,
    counters: SyntheticCounters,
    counter_generation: u64,
}

impl SyntheticControlInner {
    fn from_env() -> Self {
        let cfg = match load_runtime_config() {
            Ok(cfg) => cfg,
            Err(error) => {
                tracing::error!(
                    %error,
                    "invalid MESH_LLM_SIM_RUNTIME scenario; startup validation will reject it"
                );
                SyntheticRuntimeConfig::default()
            }
        };
        Self::from_config(&cfg)
    }

    fn from_config(cfg: &SyntheticRuntimeConfig) -> Self {
        Self {
            load_delay_ms: cfg.load_delay_ms,
            default_reply: cfg.default_reply.clone(),
            loaded_models: BTreeMap::new(),
            faults: faults_from_initial(&cfg.faults, cfg.ttft_ms, cfg.token_delay_ms),
            counters: SyntheticCounters::default(),
            counter_generation: 0,
        }
    }
}

fn faults_from_initial(
    initial: &SyntheticInitialFaults,
    ttft_ms: u64,
    token_delay_ms: u64,
) -> SyntheticFaultConfig {
    SyntheticFaultConfig {
        fail_load_error: initial.fail_load_error.clone(),
        fail_next_requests: initial.fail_next_requests,
        fail_error_kind: initial.fail_error_kind.clone(),
        fail_error_message: initial.fail_error_message.clone(),
        fail_mid_stream_after_tokens: initial.fail_mid_stream_after_tokens,
        stall_after_tokens: initial.stall_after_tokens,
        stall_ms: initial.stall_ms,
        ttft_ms,
        token_delay_ms,
        override_reply: initial.override_reply.clone(),
        force_tool_call: initial.force_tool_call,
    }
}

pub(crate) fn snapshot() -> SyntheticStateSnapshot {
    let guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    SyntheticStateSnapshot {
        synthetic_runtime_active: super::is_active() || !guard.loaded_models.is_empty(),
        hardware_persona: crate::system::hardware::simulated::active_profile_label(),
        loaded_models: guard.loaded_models.keys().cloned().collect(),
        faults: guard.faults.clone(),
        counters: guard.counters.clone(),
    }
}

pub(crate) fn apply_patch(patch: SyntheticFaultPatch) -> SyntheticStateSnapshot {
    let mut guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    if patch.reset {
        guard.faults = SyntheticFaultConfig::default();
        guard.counters = SyntheticCounters::default();
        guard.counter_generation = guard.counter_generation.wrapping_add(1);
    }
    if patch.clear_fail_load {
        guard.faults.fail_load_error = None;
    }
    if let Some(err) = patch.fail_load_error {
        guard.faults.fail_load_error = Some(err);
    }
    if let Some(count) = patch.fail_next_requests {
        guard.faults.fail_next_requests = count;
    }
    if let Some(kind) = patch.fail_error_kind {
        guard.faults.fail_error_kind = Some(kind);
    }
    if let Some(message) = patch.fail_error_message {
        guard.faults.fail_error_message = Some(message);
    }
    if patch.clear_mid_stream_fault {
        guard.faults.fail_mid_stream_after_tokens = None;
    }
    if let Some(tokens) = patch.fail_mid_stream_after_tokens {
        guard.faults.fail_mid_stream_after_tokens = Some(tokens);
    }
    if let Some(tokens) = patch.stall_after_tokens {
        guard.faults.stall_after_tokens = Some(tokens);
    }
    if let Some(ms) = patch.stall_ms {
        guard.faults.stall_ms = ms;
    }
    if let Some(ms) = patch.ttft_ms {
        guard.faults.ttft_ms = ms;
    }
    if let Some(ms) = patch.token_delay_ms {
        guard.faults.token_delay_ms = ms;
    }
    if patch.clear_override_reply {
        guard.faults.override_reply = None;
    }
    if let Some(reply) = patch.override_reply {
        guard.faults.override_reply = Some(reply);
    }
    if let Some(force) = patch.force_tool_call {
        guard.faults.force_tool_call = force;
    }
    SyntheticStateSnapshot {
        synthetic_runtime_active: super::is_active() || !guard.loaded_models.is_empty(),
        hardware_persona: crate::system::hardware::simulated::active_profile_label(),
        loaded_models: guard.loaded_models.keys().cloned().collect(),
        faults: guard.faults.clone(),
        counters: guard.counters.clone(),
    }
}

pub(crate) fn check_load_gate(model_id: &str) -> anyhow::Result<u64> {
    let guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(err) = guard.faults.fail_load_error.as_ref() {
        anyhow::bail!("synthetic runtime injected load failure for {model_id}: {err}");
    }
    Ok(guard.load_delay_ms)
}

pub(crate) fn register_loaded_model(model_id: &str) {
    let mut guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    *guard.loaded_models.entry(model_id.to_string()).or_insert(0) += 1;
}

pub(crate) fn unregister_loaded_model(model_id: &str) {
    let mut guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(count) = guard.loaded_models.get_mut(model_id) {
        if *count > 1 {
            *count -= 1;
        } else {
            guard.loaded_models.remove(model_id);
        }
    }
}

pub(crate) fn begin_request(
    model_id: &str,
    streaming: bool,
    has_tools: bool,
    is_embedding: bool,
) -> RequestPlan {
    let mut guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    guard.counters.total_requests += 1;
    if streaming {
        guard.counters.streaming_requests += 1;
    }
    if has_tools {
        guard.counters.tool_call_requests += 1;
    }
    if is_embedding {
        guard.counters.embedding_requests += 1;
    }
    guard.counters.last_model = Some(model_id.to_string());

    let immediate_error = if guard.faults.fail_next_requests > 0 {
        guard.faults.fail_next_requests -= 1;
        guard.counters.faulted_requests += 1;
        Some(build_injected_error(
            guard.faults.fail_error_kind.as_deref(),
            guard
                .faults
                .fail_error_message
                .as_deref()
                .unwrap_or("synthetic runtime injected failure"),
        ))
    } else {
        None
    };

    RequestPlan {
        counter_generation: guard.counter_generation,
        immediate_error,
        ttft_ms: guard.faults.ttft_ms,
        token_delay_ms: guard.faults.token_delay_ms,
        fail_mid_stream_after_tokens: guard.faults.fail_mid_stream_after_tokens,
        mid_stream_error_message: guard
            .faults
            .fail_error_message
            .clone()
            .unwrap_or_else(|| "synthetic runtime injected mid-stream fault".to_string()),
        stall_after_tokens: guard.faults.stall_after_tokens,
        stall_ms: guard.faults.stall_ms,
        override_reply: guard.faults.override_reply.clone(),
        default_reply: guard.default_reply.clone(),
        force_tool_call: guard.faults.force_tool_call,
    }
}

pub(crate) fn record_mid_stream_fault(counter_generation: u64) {
    let mut guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    if guard.counter_generation == counter_generation {
        guard.counters.faulted_requests += 1;
    }
}

pub(crate) fn record_cancellation(counter_generation: u64) {
    let mut guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    if guard.counter_generation == counter_generation {
        guard.counters.cancelled_requests += 1;
    }
}

pub(crate) fn build_injected_error(kind: Option<&str>, message: &str) -> InferenceError {
    match kind.map(|k| k.to_ascii_lowercase()).as_deref() {
        Some("timeout") => InferenceError::timeout(message),
        Some("context_exceeded") => InferenceError::context_length_exceeded(message),
        Some("unavailable") | Some("backend") | Some("overloaded") => {
            InferenceError::backend(message)
        }
        Some("invalid_request") => InferenceError::invalid_request(message),
        _ => InferenceError::internal(message),
    }
}

#[cfg(test)]
pub(crate) fn reset_for_test() {
    let mut guard = CONTROL.lock().unwrap_or_else(|e| e.into_inner());
    let next_generation = guard.counter_generation.wrapping_add(1);
    *guard = SyntheticControlInner::from_config(&SyntheticRuntimeConfig::default());
    guard.counter_generation = next_generation;
}
