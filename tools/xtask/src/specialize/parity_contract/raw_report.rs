//! Typed subset of the native model benchmark used by the receipt producer.
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Launch {
    pub cell: super::model::ScenarioKey,
    pub pair: usize,
    pub pair_position: u8,
    pub exit_code: i32,
    pub raw_sha256: String,
}

#[derive(Deserialize)]
pub(super) struct RawReport {
    pub completed: bool,
    pub process_id: u32,
    pub executable_sha256: String,
    pub ptx_sha256: String,
    pub configured_capacity: usize,
    pub prompt_token_ids: Vec<u32>,
    pub fixed_output_tokens: usize,
    pub repetition_count: usize,
    pub speculation_mode: String,
    pub gpu_greedy: bool,
    pub benchmark_selectors: BTreeMap<String, Option<String>>,
    /// Non-harness `MESH_SPECIALIZE_*` opt-ins the process ran with; absent means none.
    #[serde(default)]
    pub benchmark_opt_ins: BTreeMap<String, String>,
    pub raw_token_identity: Identity,
    pub model_source: Source,
    pub device: Device,
    pub execution: Execution,
    pub warmup: Request,
    pub repetitions: Vec<Request>,
}

#[derive(Deserialize)]
pub(super) struct Identity {
    pub tokenizer_sha256: String,
    pub head: String,
    pub head_domain_sha256: String,
    pub prompt_transform: String,
}

#[derive(Deserialize)]
pub(super) struct Source {
    pub source_sha256: String,
    pub source_dirty: bool,
}

#[derive(Deserialize)]
pub(super) struct Device {
    pub uuid: String,
    pub driver_version: u32,
}

#[derive(Deserialize)]
pub(super) struct Execution {
    pub execution: String,
    pub stream_forward: Stream,
    pub prefix_cache: Option<serde_json::Value>,
    pub sampling: Option<serde_json::Value>,
}

#[derive(Deserialize)]
pub(super) struct Stream {
    pub kv_dtype: String,
    pub max_rows: usize,
    pub stream_max_rows: usize,
}

#[derive(Deserialize)]
pub(super) struct Request {
    pub input_token_ids: Option<Vec<u32>>,
    pub generated_token_ids: Vec<u32>,
    pub final_cursor_past: usize,
    pub prefill_seconds: Option<f64>,
    pub draft_prefill_seconds: Option<f64>,
    pub speculation: Option<Speculation>,
    pub request_timing: Timing,
    #[serde(default)]
    pub clock_lead_us: Option<u64>,
}

#[derive(Deserialize)]
pub(super) struct Speculation {
    pub depth: u8,
    pub stopped: bool,
    pub discarded_after_stop: usize,
}

#[derive(Deserialize)]
pub(super) struct Timing {
    pub contract: String,
    pub request_enter_ns: u64,
    pub result_return_ns: u64,
    pub request_wall_ns: u64,
    pub retained_outputs: usize,
    pub first_accepted_output_ns: u64,
    pub last_accepted_output_ns: u64,
    pub accepted_output_wall_ns: u64,
}
