use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA: &str = "ninfer-parity-v2";
pub const TIMING: &str = "raw-ids-call-return-v2";

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
pub enum Profile {
    Bf16Off,
    Bf16Mtp1,
    Bf16Mtp4,
    Fp8Off,
    Fp8Mtp1,
    Fp8Mtp4,
    Fastest,
}

impl Profile {
    pub const ALL: [Self; 7] = [
        Self::Bf16Off,
        Self::Bf16Mtp1,
        Self::Bf16Mtp4,
        Self::Fp8Off,
        Self::Fp8Mtp1,
        Self::Fp8Mtp4,
        Self::Fastest,
    ];
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
pub struct ScenarioKey {
    pub profile: Profile,
    pub input_tokens: usize,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Ours,
    Ninfer,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Warmup,
    Measured,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Claim {
    FinalEngineParity,
    PhaseBEvidenceOnly,
    DiagnosticEvidenceOnly,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BuildIdentity {
    pub source_revision: String,
    pub source_tree_sha256: String,
    pub build_receipt_sha256: String,
    pub executable_sha256: String,
    pub ptx_sha256: String,
    pub model_sha256: String,
    pub tokenizer_sha256: String,
    pub gpu_uuid: String,
    pub driver: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Resolved {
    pub capacity: usize,
    pub kv: String,
    pub mtp_depth: u8,
    pub head: String,
    pub head_domain_sha256: String,
    pub sampling: String,
    pub stop_policy: String,
    pub thinking: bool,
    pub bos_policy: String,
    pub graph: String,
    pub chunk_rows: usize,
    pub completion_policy: String,
    pub timing_contract: String,
    pub allow_prefix_identity: bool,
    pub allocation_reuse: bool,
    pub startup_warmup: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    pub key: ScenarioKey,
    pub prompt_token_ids: Vec<u32>,
    pub prompt_sha256: String,
    pub output_tokens: usize,
    pub resolved: Resolved,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: String,
    pub claim: Claim,
    pub speculative_identity: SpeculativeIdentity,
    pub statistical_contract: String,
    pub stats_source_sha256: String,
    pub pairs: usize,
    pub cells: Vec<Cell>,
    pub builds: BTreeMap<Side, BuildIdentity>,
    pub required_quality: Vec<QualityKey>,
    /// Equal untimed full-grid GPU clock warm-up, in microseconds, that both engines run
    /// immediately before the measured request's timed prefill. Zero or absent disables it.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub clock_lead_us: u64,
    /// Qualified default-off `MESH_SPECIALIZE_*` opt-ins every ours process runs with, as
    /// `[key, value]` pairs. Admission requires them in each ours job's environment, the raw
    /// report must record exactly them, and every quality row must state them. Empty or absent
    /// measures the defaults.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ours_opt_in_env: Vec<(String, String)>,
}

/// `MESH_SPECIALIZE_*` keys the parity harness itself sets on ours jobs; never opt-ins.
pub const HARNESS_ENV: [&str; 9] = [
    "MESH_SPECIALIZE_EXECUTION",
    "MESH_SPECIALIZE_STREAM_MAX_ROWS",
    "MESH_SPECIALIZE_BENCH_TIMING",
    "MESH_SPECIALIZE_SPECULATION",
    "MESH_SPECIALIZE_KV_DTYPE",
    "MESH_SPECIALIZE_DECODE_GRAPH",
    "MESH_SPECIALIZE_VERIFY_GRAPH",
    "MESH_SPECIALIZE_CANONICAL_TARGET",
    "MESH_SPECIALIZE_BENCH_CLOCK_LEAD_US",
];

fn is_zero(value: &u64) -> bool {
    *value == 0
}

impl Manifest {
    /// The warm-up each engine must record for its measured request, `None` when disabled.
    pub fn expected_clock_lead_us(&self) -> Option<u64> {
        (self.clock_lead_us != 0).then_some(self.clock_lead_us)
    }

    /// The declared ours opt-ins in key order; validation guarantees distinct keys.
    pub fn opt_in_set(&self) -> std::collections::BTreeMap<&String, &String> {
        self.ours_opt_in_env.iter().map(|(k, v)| (k, v)).collect()
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RequestReceipt {
    pub schema: String,
    pub receipt_id: String,
    pub process_id: String,
    pub cell: ScenarioKey,
    pub side: Side,
    pub pair: usize,
    /// Observed serial position within this pair, zero for the first engine.
    pub pair_position: u8,
    pub role: Role,
    pub request_id: String,
    pub result_request_id: String,
    pub warmup_request_id: Option<String>,
    pub build: BuildIdentity,
    pub resolved: Resolved,
    pub prompt_token_ids: Vec<u32>,
    pub prompt_sha256: String,
    pub prepared_prompt_count: usize,
    pub generated_token_ids: Vec<u32>,
    pub actual_output_count: usize,
    pub finish_reason: String,
    pub reused_prompt_tokens: usize,
    pub request_enter_ns: u64,
    pub result_return_ns: u64,
    pub request_wall_ns: f64,
    /// Archived metric names and native orientations. Missing values consume no RNG.
    #[serde(default)]
    pub attribution_metrics: BTreeMap<String, Option<f64>>,
    pub peak_memory_bytes: Option<f64>,
    pub peak_memory_method: String,
    pub exit_code: Option<i32>,
    pub completed: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub measured: RequestReceipt,
    pub warmup: RequestReceipt,
    pub ordinary_target_receipt_id: Option<String>,
    /// Ordinary target at identical local arithmetic/KV for speculative outputs.
    pub ordinary_target_token_ids: Option<Vec<u32>>,
    pub ordinary_target_identity: Option<IdentityComparison>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SpeculativeIdentity {
    Exact,
    Quality,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct IdentityComparison {
    pub matches: bool,
    /// Zero-based index, including a length-only divergence at the shorter length.
    pub first_divergence_index: Option<usize>,
}

impl IdentityComparison {
    pub fn compare(tokens: &[u32], target: &[u32]) -> Self {
        let first_divergence_index = tokens
            .iter()
            .zip(target)
            .position(|(a, b)| a != b)
            .or_else(|| (tokens.len() != target.len()).then_some(tokens.len().min(target.len())));
        Self {
            matches: first_divergence_index.is_none(),
            first_divergence_index,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SpeculativeIdentityReport {
    pub receipt_id: String,
    pub ordinary_target_receipt_id: String,
    #[serde(flatten)]
    pub comparison: IdentityComparison,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
pub enum QualityKind {
    Nll,
    Generation,
    Task,
    Operator,
    State,
    Memcheck,
    Synccheck,
    Racecheck,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
pub struct QualityKey {
    pub kind: QualityKind,
    pub stack: String,
    pub kv: String,
    pub context: usize,
    pub stride: usize,
    pub domain: String,
    pub mode: String,
    pub case: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum QualityEvidence {
    Nll {
        control: f64,
        candidate: f64,
        reference: f64,
        tail_loss_fraction: f64,
        overall: bool,
        logits_sha256: String,
        repeated_logits_sha256: String,
        targets: usize,
    },
    Generation {
        token_ids: Vec<u32>,
        control_token_ids: Vec<u32>,
        mtp: bool,
        runaway_special_tokens: bool,
        novel_repeated_eightgram: bool,
    },
    Task {
        control_correct: bool,
        candidate_correct: bool,
        reference_correct: bool,
    },
    Operator {
        within_bound: bool,
        guards_intact: bool,
    },
    State {
        equal: bool,
        boundaries_expected: usize,
        boundaries_observed: usize,
    },
    Sanitizer {
        errors: usize,
        completion_summary: bool,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QualityRow {
    pub schema: String,
    pub key: QualityKey,
    pub receipt_id: String,
    pub source_sha256: String,
    pub raw_output_sha256: Option<String>,
    pub exit_code: Option<i32>,
    pub completed: bool,
    pub dispatch_count: usize,
    pub evidence: QualityEvidence,
    /// Ours opt-ins this row was measured with; must equal the manifest's `ours_opt_in_env`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub opt_in_env: Vec<(String, String)>,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum Verdict {
    Pass,
    Fail,
    Incomplete,
}

#[derive(Debug, Serialize)]
pub struct MetricReport {
    pub cell: ScenarioKey,
    pub metric: String,
    pub gating: bool,
    pub cost_point: f64,
    pub bootstrap_ci: [f64; 2],
    pub t_ci: [f64; 2],
    pub verdict: Verdict,
}

#[derive(Debug, Serialize)]
pub struct GateReport {
    pub schema: String,
    pub claim: Claim,
    pub speculative_identity: Option<SpeculativeIdentity>,
    pub speculative_identity_comparisons: Vec<SpeculativeIdentityReport>,
    pub verdict: Verdict,
    pub statistics_verified: bool,
    pub incomplete: Vec<String>,
    pub failures: Vec<String>,
    pub metrics: Vec<MetricReport>,
}
