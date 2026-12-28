use anyhow::Result;
use skippy_protocol::{FlashAttentionType, LoadMode, StageDevice};
use tokio::sync::oneshot;

/// Where the answer to a command goes. Closed once nobody waits for it.
pub(crate) type StageControlReply = oneshot::Sender<Result<StageControlResponse>>;

#[derive(Debug)]
pub(crate) enum StageControlCommand {
    Execute {
        request: StageControlRequest,
        /// Authenticated sender of the command: the QUIC peer identity on the
        /// remote stage-control stream, the local endpoint on the in-process
        /// control channel. Stage transitions bind terms and shutdown to it
        /// (#2217).
        requester: iroh::EndpointId,
        /// `LocalOnly` for a peer's request when peer model downloads are off.
        source_fetch: crate::inference::skippy::StageSourceFetch,
        resp: StageControlReply,
    },
    ValidateLoad {
        load: StageLoadRequest,
        resp: oneshot::Sender<Option<String>>,
    },
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum StageControlRequest {
    Claim(StageCoordinatorClaim),
    Load(StageLoadRequest),
    /// Fail-closed content-addressed load. Older protobuf decoders do not
    /// recognize its oneof arm and reject it as a missing command.
    LoadLocal(StageLoadRequest),
    Stop(StageStopRequest),
    Status(StageStatusFilter),
    Inventory(StageInventoryRequest),
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum StageControlResponse {
    ClaimAccepted(StageCoordinatorClaimAck),
    Ready(StageReadyResponse),
    Status(Vec<StageStatusSnapshot>),
    Inventory(StageLayerInventory),
}

pub(crate) type StageCoordinatorClaim = skippy_coordinator::CoordinatorClaim;

#[derive(Clone, Debug)]
pub(crate) struct StageCoordinatorClaimAck {
    pub(crate) accepted: bool,
    pub(crate) claim: StageCoordinatorClaim,
    pub(crate) error: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct StageLoadRequest {
    pub(crate) topology_id: String,
    pub(crate) run_id: String,
    pub(crate) model_id: String,
    /// Present for current peers even when the exact profile is the empty
    /// default. `None` identifies an older/profile-unaware sender.
    pub(crate) runtime_profile: Option<String>,
    pub(crate) backend: String,
    pub(crate) package_ref: String,
    pub(crate) manifest_sha256: String,
    pub(crate) stage_id: String,
    pub(crate) stage_index: u32,
    pub(crate) layer_start: u32,
    pub(crate) layer_end: u32,
    pub(crate) admission: skippy_protocol::StageAdmissionDescriptor,
    pub(crate) participant_set_hash: String,
    pub(crate) topology_hash: String,
    pub(crate) activation_codec: skippy_protocol::StageActivationCodec,
    pub(crate) activation_codec_policy: skippy_protocol::StageActivationCodecPolicy,
    /// Canonical generation-wide stage list. Every participant receives the
    /// same identities, ownership, and ranges; readiness updates replace any
    /// provisional `:0` endpoint with the observed bound address.
    pub(crate) topology_stages: Vec<StageTopologyStageDescriptor>,
    pub(crate) model_path: Option<String>,
    pub(crate) source_model_bytes: Option<u64>,
    pub(crate) source_model_sha256: Option<String>,
    pub(crate) local_source_required: bool,
    pub(crate) projector_path: Option<String>,
    pub(crate) projector_use_gpu: Option<bool>,
    pub(crate) media_marker: Option<String>,
    pub(crate) image_min_tokens: Option<u32>,
    pub(crate) image_max_tokens: Option<u32>,
    pub(crate) batch_max_tokens: Option<u32>,
    pub(crate) glm_dsa_policy: skippy_protocol::GlmDsaPolicy,
    pub(crate) generation_signal_window: Option<u32>,
    pub(crate) selected_device: Option<StageDevice>,
    pub(crate) bind_addr: String,
    pub(crate) ctx_size: u32,
    pub(crate) lane_count: u32,
    pub(crate) continuous_batching: bool,
    /// Planned final-stage decode batching, carried so the stage that owns the
    /// output layers learns the policy even when it is another machine.
    pub(crate) last_stage_decode_batch: Option<bool>,
    pub(crate) n_batch: Option<u32>,
    pub(crate) n_ubatch: Option<u32>,
    pub(crate) n_gpu_layers: i32,
    pub(crate) mmap: Option<bool>,
    pub(crate) mlock: bool,
    pub(crate) cache_type_k: String,
    pub(crate) cache_type_v: String,
    pub(crate) flash_attn_type: FlashAttentionType,
    pub(crate) runtime_settings: StageLoadRuntimeSettings,
    pub(crate) native_mtp_enabled: bool,
    /// This stage's part in a split DFlash plan.
    pub(crate) dflash: Option<skippy_serving::split_dflash::SplitDFlashStage>,
    /// Record this stage's part of the inference receipts stage 0 issues.
    pub(crate) issue_receipts: bool,
    pub(crate) shutdown_generation: u64,
    pub(crate) coordinator_term: u64,
    pub(crate) coordinator_id: Option<iroh::EndpointId>,
    pub(crate) lease_until_unix_ms: u64,
    pub(crate) load_mode: LoadMode,
    pub(crate) upstream: Option<StagePeerDescriptor>,
    pub(crate) downstream: Option<StagePeerDescriptor>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StageTopologyStageDescriptor {
    pub(crate) stage_id: String,
    pub(crate) stage_index: u32,
    pub(crate) node_id: iroh::EndpointId,
    pub(crate) layer_start: u32,
    pub(crate) layer_end: u32,
    pub(crate) bind_addr: String,
}

#[cfg(test)]
pub(crate) fn test_stage_admission(
    layer_start: u32,
    layer_end: u32,
) -> skippy_protocol::StageAdmissionDescriptor {
    skippy_protocol::StageAdmissionDescriptor {
        version: skippy_protocol::STAGE_ADMISSION_DESCRIPTOR_VERSION,
        package_id: format!("sha256:{}", "a5".repeat(32)),
        plan_id: format!("skippy-plan:v1:{}", "b6".repeat(32)),
        execution_contract: String::new(),
        layer_start,
        layer_end,
        resident_tensor_ids: vec!["tensor-0".to_string()],
        sidecars: Vec::new(),
        kv_graph_state: String::new(),
        profiles: vec![skippy_protocol::StageAdmissionProfile {
            profile_id: "default".to_string(),
            graph_identity: "graph".to_string(),
            profile_identity: "profile".to_string(),
            slice_identity: "slice".to_string(),
            source_snapshot_identity: "snapshot".to_string(),
            graph_configuration_id: "graph-config".to_string(),
            backend_id: "backend".to_string(),
            activation_imports: Vec::new(),
            activation_exports: Vec::new(),
            activation_import_bindings: Vec::new(),
            activation_export_bindings: Vec::new(),
        }],
    }
}

impl StageLoadRequest {
    /// A worker's process-wide device choice also applies when it lost
    /// coordinator election. Device ordinals in the request are host-local.
    pub(crate) fn apply_worker_device(&mut self, device: &StageDevice) {
        self.selected_device = Some(device.clone());
        self.runtime_settings.split_mode = skippy_protocol::SplitMode::None;
        self.runtime_settings.main_gpu = None;
        let cpu = device.backend_device == "CPU";
        if let Some(plan) = &mut self.dflash {
            // An unset draft device inherits the target's local pin. Draft
            // offload has its own override, which must also respect a CPU pin.
            plan.draft_device = None;
            if cpu {
                plan.draft_n_gpu_layers = Some(0);
            }
        }
        if cpu {
            self.n_gpu_layers = 0;
            self.runtime_settings.kv_offload = Some(false);
            self.runtime_settings.op_offload = Some(false);
            self.projector_use_gpu = Some(false);
        }
    }
}

pub(crate) use skippy_api::stage_load::StageLoadRuntimeSettings;

#[derive(Clone, Debug)]
pub(crate) struct StageStopRequest {
    pub(crate) topology_id: String,
    pub(crate) run_id: String,
    pub(crate) stage_id: String,
    pub(crate) shutdown_generation: u64,
    pub(crate) coordinator_term: u64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct StageStatusFilter {
    pub(crate) topology_id: Option<String>,
    pub(crate) run_id: Option<String>,
    pub(crate) stage_id: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct StageInventoryRequest {
    pub(crate) model_id: String,
    /// Present for current peers even when the exact profile is the empty
    /// default. `None` identifies an older/profile-unaware sender.
    pub(crate) runtime_profile: Option<String>,
    pub(crate) package_ref: String,
    pub(crate) manifest_sha256: String,
    pub(crate) expected_source_model_sha256: Option<String>,
    pub(crate) local_source_required: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct LayerRange {
    pub(crate) layer_start: u32,
    pub(crate) layer_end: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct StageLayerInventory {
    pub(crate) model_id: String,
    pub(crate) package_ref: String,
    pub(crate) manifest_sha256: String,
    pub(crate) layer_count: u32,
    pub(crate) ready_ranges: Vec<LayerRange>,
    pub(crate) available_ranges: Vec<LayerRange>,
    pub(crate) missing_ranges: Vec<LayerRange>,
    pub(crate) source_model_path: Option<String>,
    pub(crate) source_model_bytes: Option<u64>,
    pub(crate) source_model_sha256: Option<String>,
    pub(crate) content_addressed_local_source: Option<bool>,
    pub(crate) source_model_kind: SourceModelKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SourceModelKind {
    Unknown,
    LayerPackage,
    PlainGguf,
    SplitGguf,
}

#[derive(Clone, Debug)]
pub(crate) struct StagePeerDescriptor {
    /// Local capability evidence, never accepted from a stage-control request.
    pub(crate) persistent_lane_marker: bool,
    pub(crate) stage_id: String,
    pub(crate) stage_index: u32,
    pub(crate) endpoint: String,
    pub(crate) node_id: Option<iroh::EndpointId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StageRuntimeState {
    Starting,
    Ready,
    Stopping,
    Stopped,
    Failed,
}

#[derive(Clone, Debug)]
pub(crate) struct StageReadyResponse {
    pub(crate) accepted: bool,
    /// Local control-loop evidence; never inferred from an idempotent stop ACK.
    pub(crate) removed_running_stage: bool,
    pub(crate) status: StageStatusSnapshot,
    pub(crate) error: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct StageStatusSnapshot {
    pub(crate) topology_id: String,
    pub(crate) run_id: String,
    pub(crate) model_id: String,
    pub(crate) backend: String,
    pub(crate) package_ref: Option<String>,
    pub(crate) manifest_sha256: Option<String>,
    pub(crate) source_model_path: Option<String>,
    pub(crate) source_model_sha256: Option<String>,
    pub(crate) source_model_bytes: Option<u64>,
    pub(crate) materialized_path: Option<String>,
    pub(crate) materialized_pinned: bool,
    pub(crate) projector_path: Option<String>,
    pub(crate) stage_id: String,
    pub(crate) stage_index: u32,
    pub(crate) layer_start: u32,
    pub(crate) layer_end: u32,
    pub(crate) admission: Option<skippy_protocol::StageAdmissionDescriptor>,
    pub(crate) activation_codec: skippy_protocol::StageActivationCodec,
    pub(crate) activation_codec_policy: skippy_protocol::StageActivationCodecPolicy,
    pub(crate) state: StageRuntimeState,
    pub(crate) bind_addr: String,
    pub(crate) input_activation_boundary: Option<skippy_runtime::ActivationBoundaryDesc>,
    pub(crate) output_activation_boundary: Option<skippy_runtime::ActivationBoundaryDesc>,
    pub(crate) selected_device: Option<StageDevice>,
    pub(crate) ctx_size: u32,
    pub(crate) lane_count: u32,
    pub(crate) n_batch: Option<u32>,
    pub(crate) n_ubatch: Option<u32>,
    pub(crate) flash_attn_type: FlashAttentionType,
    pub(crate) error: Option<String>,
    pub(crate) shutdown_generation: u64,
    pub(crate) coordinator_term: u64,
    pub(crate) coordinator_id: Option<iroh::EndpointId>,
    pub(crate) lease_until_unix_ms: u64,
    /// Cumulative runtime compute-busy time; see `skippy_serving::compute_meter`.
    pub(crate) compute_busy_nanos: u64,
    pub(crate) compute_operations: u64,
    /// Serial decode steps run on this stage; see `skippy_serving::compute_meter`.
    pub(crate) compute_decode_tokens: u64,
    /// Token positions run in speculative verify windows on this stage.
    pub(crate) compute_verify_tokens: u64,
    /// On a split final stage that attached its DFlash draft, the target
    /// layers the draft reads. `None` when the stage drafts nothing, so the
    /// coordinator serves stage 0 without DFlash.
    pub(crate) dflash_target_layers: Option<Vec<u32>>,
    /// With those layers: how many positions back the draft attends, when
    /// every draft attention layer slides over a window. Stage 0 then sends
    /// no feature rows for prompt tokens before it. `None` when any layer
    /// attends the whole context.
    pub(crate) dflash_context_window: Option<u32>,
    /// With those layers: the feature-row encodings the stage reads, by name.
    /// Empty from a stage that drafts nothing.
    pub(crate) dflash_feature_encodings: Vec<String>,
    /// Local-stage receipts attestation: whether this stage's embedded Skippy
    /// server actually started receipt recording on an auditable backend.
    /// Remote stages never cross this field over the wire (`false`).
    pub(crate) issues_receipts: bool,
    /// Local-stage receipts attestation: whether this stage's receipts keep
    /// recurrent state (hybrid models, which omit receipts on cached prefixes).
    /// `None` when the stage runtime does not report its recurrence state
    /// directly (fail-closed: does not qualify for `EveryTurn`).
    pub(crate) receipts_keep_recurrent_state: Option<bool>,
}
