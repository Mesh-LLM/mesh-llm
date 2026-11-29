use super::status::OpenAiGuardrailsPayload;
use crate::mesh;
use crate::network::affinity;
use crate::network::discovery::MeshDiscoveryMode;
use crate::plugin;
use crate::runtime_data;
use mesh_llm_node::serving::{UnloadOptions, UnloadTarget};
use serde::{Serialize, Serializer};
use skippy_inference_api::GuardrailMode;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Best-effort publication state for mesh nodes (Issue #240).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicationState {
    /// No --publish requested; mesh is private.
    Private,
    /// The latest publish attempt succeeded.
    Public,
    /// The latest publish attempt failed after `--publish` was requested.
    PublishFailed,
}

impl PublicationState {
    pub fn as_str(&self) -> &'static str {
        match self {
            PublicationState::Private => "private",
            PublicationState::Public => "public",
            PublicationState::PublishFailed => "publish_failed",
        }
    }
}

impl Serialize for PublicationState {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

/// Per-load sizing requested by the caller; `None` keeps the configured or
/// planned value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeLoadSizing {
    pub ctx_size: Option<u32>,
    pub parallel: Option<usize>,
}

pub enum RuntimeControlRequest {
    NativeNode {
        resp: tokio::sync::oneshot::Sender<crate::mesh::Node>,
    },
    DiscoverModels {
        resp:
            tokio::sync::oneshot::Sender<anyhow::Result<Vec<crate::models::discovery::MeshModel>>>,
    },
    Join {
        invite_token: String,
        resp: tokio::sync::oneshot::Sender<anyhow::Result<()>>,
    },
    Load {
        spec: String,
        config_model_id: Option<String>,
        profile: String,
        sizing: RuntimeLoadSizing,
        resp: tokio::sync::oneshot::Sender<anyhow::Result<RuntimeLoadResponse>>,
    },
    Unload {
        target: UnloadTarget,
        options: UnloadOptions,
        resp: tokio::sync::oneshot::Sender<anyhow::Result<RuntimeUnloadResponse>>,
    },
    AddMembership {
        config: crate::runtime::MeshMembershipConfig,
        resp: tokio::sync::oneshot::Sender<anyhow::Result<crate::runtime::MeshMembershipStatus>>,
    },
    RemoveMembership {
        name: String,
        resp: tokio::sync::oneshot::Sender<bool>,
    },
    Memberships {
        resp: tokio::sync::oneshot::Sender<Vec<crate::runtime::MeshMembershipStatus>>,
    },
    SetOpenAiGuardrailMode {
        mode: GuardrailMode,
        resp: tokio::sync::oneshot::Sender<anyhow::Result<OpenAiGuardrailModeUpdateResponse>>,
    },
    Shutdown {
        source: &'static str,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct RuntimeLoadResponse {
    pub model_ref: String,
    pub model: String,
    pub instance_id: String,
    #[serde(default)]
    #[serde(skip_serializing_if = "String::is_empty")]
    pub profile: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RuntimeUnloadResponse {
    pub model: String,
    pub instance_id: String,
    pub unloaded: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpenAiGuardrailModeUpdateResponse {
    pub mode: &'static str,
    pub updated_models: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<OpenAiGuardrailsPayload>,
}

pub use mesh_llm_control_api::status::processes::{RuntimeModelPayload, RuntimeProcessPayload};

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ControlBootstrapPayload {
    pub enabled: bool,
    pub local_only: bool,
    pub requires_explicit_remote_endpoint: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disabled_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggested_commands: Option<Vec<String>>,
}

impl Default for ControlBootstrapPayload {
    fn default() -> Self {
        Self::missing_owner_identity()
    }
}

impl ControlBootstrapPayload {
    pub fn from_control_endpoint(endpoint: Option<String>) -> Self {
        match endpoint {
            Some(endpoint) => Self {
                enabled: true,
                local_only: true,
                requires_explicit_remote_endpoint: true,
                endpoint: Some(endpoint),
                disabled_reason: None,
                message: None,
                suggested_commands: None,
            },
            None => Self::missing_owner_identity(),
        }
    }

    pub fn missing_owner_identity() -> Self {
        Self {
            enabled: false,
            local_only: true,
            requires_explicit_remote_endpoint: true,
            endpoint: None,
            disabled_reason: Some("missing_owner_identity".to_string()),
            message: Some("Configuration saving requires a local owner identity.".to_string()),
            suggested_commands: Some(vec![
                "mesh-llm auth status".to_string(),
                "mesh-llm auth init --no-passphrase".to_string(),
                "mesh-llm serve --owner-required".to_string(),
            ]),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct LocalModelInterest {
    pub model_ref: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub submission_source: Option<String>,
    pub created_at_unix: u64,
    pub updated_at_unix: u64,
}

#[derive(Clone)]
pub struct MeshApi {
    pub(super) inner: Arc<Mutex<ApiInner>>,
    pub(super) capture_node: mesh::Node,
    pub(super) policy_store: std::sync::Arc<crate::policy::PolicyStore>,
}

pub(super) struct ApiInner {
    pub(super) node: mesh::Node,
    pub(super) plugin_manager: plugin::PluginManager,
    pub(super) mcp_http: plugin::mcp::PluginMcpHttpEndpoint,
    pub(super) affinity_router: affinity::AffinityRouter,
    pub(super) runtime_data_collector: runtime_data::RuntimeDataCollector,
    pub(super) runtime_data_producer: runtime_data::RuntimeDataProducer,
    pub(super) headless: bool,
    pub(super) is_host: bool,
    pub(super) is_client: bool,
    pub(super) llama_ready: bool,
    pub(super) listeners_ready: bool,
    pub(super) llama_port: Option<u16>,
    pub(super) model_name: String,
    pub(super) primary_backend: Option<String>,
    pub(super) openai_guardrails: Option<OpenAiGuardrailsPayload>,
    pub(super) draft_name: Option<String>,
    pub(super) api_port: u16,
    pub(super) api_listen_all: bool,
    pub(super) model_size_bytes: u64,
    pub(super) mesh_name: Option<String>,
    pub(super) mesh_region: Option<String>,
    pub(super) mesh_max_clients: Option<usize>,
    pub(super) latest_version: Option<String>,
    /// From `updates.check`.
    pub(super) update_check: bool,
    pub(super) nostr_relays: Vec<String>,
    pub(super) mesh_discovery_mode: MeshDiscoveryMode,
    pub(super) nostr_discovery: bool,
    pub(super) publication_state: PublicationState,
    pub(super) runtime_control: Option<tokio::sync::mpsc::UnboundedSender<RuntimeControlRequest>>,
    pub(super) control_bootstrap: ControlBootstrapPayload,
    pub(super) owner_key_path: Option<PathBuf>,
    pub(super) owner_control_token: Option<zeroize::Zeroizing<String>>,
    pub(super) local_processes: Vec<RuntimeProcessPayload>,
    pub(super) sse_clients: Vec<tokio::sync::mpsc::UnboundedSender<String>>,
    pub(super) model_interests: HashMap<String, LocalModelInterest>,
    pub(super) wakeable_inventory: crate::runtime::wakeable::WakeableInventory,
}
