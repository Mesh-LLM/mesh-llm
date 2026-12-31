use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;

use mesh_llm_events::{
    LogFormat,
    audit::{AuditLevel, AuditLogFormat},
};

pub use skippy_inference_api::LocalStreamMode;

use crate::crypto::TrustPolicy;
use crate::discovery::MeshDiscoveryMode;
use crate::plugin::SpeculativeConfig;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeSurface {
    Serve,
    Client,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MeshGuardrailMode {
    #[default]
    Disabled,
    Metrics,
    Enforce,
}

#[derive(Clone, Debug)]
pub struct RuntimeOptions {
    pub log_format: LogFormat,
    pub debug: bool,
    pub skippy_metrics_otlp_grpc: Option<String>,
    pub mesh_guardrails: MeshGuardrailMode,
    pub help_text: Option<String>,
    pub join: Vec<String>,
    /// Invite-token files from `--join-file` / `MESH_LLM_JOIN_FILE`.
    ///
    /// Re-read on every rejoin attempt so a rotated token is picked up without
    /// restarting a service.
    pub join_files: Vec<PathBuf>,
    pub discover: Option<String>,
    pub auto: bool,
    pub mesh_discovery_mode: MeshDiscoveryMode,
    pub model: Vec<PathBuf>,
    pub gguf: Vec<PathBuf>,
    pub memberships_config: Option<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub port: u16,
    pub local_model_only: bool,
    pub local_stream_mode: skippy_inference_api::LocalStreamMode,
    pub native_serving_plugin: Option<PathBuf>,
    pub native_serving_plugin_config: Option<PathBuf>,
    pub native_serving_plugin_state: Option<PathBuf>,
    pub native_serving_plugin_deadline_ms: Option<u64>,
    pub client: bool,
    pub console: u16,
    pub headless: bool,
    pub swarm_capture: Option<PathBuf>,
    pub publish: bool,
    pub mesh_name: Option<String>,
    pub region: Option<String>,
    pub min_node_version: Option<String>,
    pub max_node_version: Option<String>,
    pub min_protocol_version: Option<u32>,
    pub max_protocol_version: Option<u32>,
    pub require_release_attestation: bool,
    pub require_signed_gossip: bool,
    pub release_signer_key: Vec<String>,
    pub name: Option<String>,
    pub plugin: Option<String>,
    /// Arguments for the built-in plugin named by `plugin`.
    pub plugin_args: Vec<String>,
    pub auto_update: bool,
    pub command_is_update: bool,
    pub command_uses_machine_output: bool,
    pub draft: Option<PathBuf>,
    pub no_draft: bool,
    pub speculative_overrides: Option<SpeculativeConfig>,
    /// Serving intent, composed into the settings it implies before the
    /// explicit overrides below are applied.
    pub strategy: Option<crate::runtime::serving_strategy::ServingStrategy>,
    pub split: bool,
    pub split_topology_lock: Option<PathBuf>,
    pub auto_balance: bool,
    pub ctx_size: Option<u32>,
    pub parallel: Option<usize>,
    pub max_vram: Option<f64>,
    pub no_enumerate_host: bool,
    pub bin_dir: Option<PathBuf>,
    pub llama_flavor: Option<mesh_llm_system::backend::BinaryFlavor>,
    pub device: Option<String>,
    pub tensor_split: Option<String>,
    pub relay: Vec<String>,
    pub relay_auth: Vec<(String, String)>,
    pub disable_iroh_relays: bool,
    pub bind_port: Option<u16>,
    pub bind_ip: Option<IpAddr>,
    pub listen_all: bool,
    pub max_clients: Option<usize>,
    pub nostr_relay: Vec<String>,
    pub no_console: bool,
    pub config: Option<PathBuf>,
    /// Whether to look for an invite token beside the resolved config file.
    pub use_default_join_token_file: bool,
    pub kv_cache_disk: Option<String>,
    pub kv_cache_disk_dir: Option<PathBuf>,
    pub kv_cache_min_free: Option<String>,
    pub no_peer_model_downloads: bool,
    pub download_source: Option<String>,
    pub owner_key: Option<PathBuf>,
    pub control_bind: Option<SocketAddr>,
    pub control_advertise_addr: Option<SocketAddr>,
    pub owner_required: bool,
    pub node_label: Option<String>,
    pub trust_policy: Option<TrustPolicy>,
    pub trust_owner: Vec<String>,
    pub nostr_discovery: bool,
    pub audit_log_path: Option<PathBuf>,
    pub audit_log_format: AuditLogFormat,
    pub audit_log_level: AuditLevel,
    pub audit_max_file_size: u64,
    pub audit_max_files: usize,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            log_format: LogFormat::Pretty,
            debug: false,
            skippy_metrics_otlp_grpc: None,
            mesh_guardrails: MeshGuardrailMode::Disabled,
            help_text: None,
            join: Vec::new(),
            join_files: Vec::new(),
            discover: None,
            auto: false,
            mesh_discovery_mode: MeshDiscoveryMode::Nostr,
            model: Vec::new(),
            gguf: Vec::new(),
            memberships_config: None,
            mmproj: None,
            port: 9337,
            local_model_only: false,
            local_stream_mode: Self::DEFAULT_LOCAL_STREAM_MODE,
            native_serving_plugin: None,
            native_serving_plugin_config: None,
            native_serving_plugin_state: None,
            native_serving_plugin_deadline_ms: None,
            client: false,
            console: 3131,
            headless: false,
            swarm_capture: None,
            publish: false,
            mesh_name: None,
            region: None,
            min_node_version: None,
            max_node_version: None,
            min_protocol_version: None,
            max_protocol_version: None,
            require_release_attestation: false,
            require_signed_gossip: false,
            release_signer_key: Vec::new(),
            name: None,
            plugin: None,
            plugin_args: Vec::new(),
            auto_update: false,
            command_is_update: false,
            command_uses_machine_output: false,
            draft: None,
            no_draft: false,
            speculative_overrides: None,
            strategy: None,
            split: false,
            split_topology_lock: None,
            auto_balance: false,
            ctx_size: None,
            parallel: None,
            max_vram: None,
            no_enumerate_host: false,
            bin_dir: None,
            llama_flavor: None,
            device: None,
            tensor_split: None,
            relay: Vec::new(),
            relay_auth: Vec::new(),
            disable_iroh_relays: false,
            bind_port: None,
            bind_ip: None,
            listen_all: false,
            max_clients: None,
            nostr_relay: Vec::new(),
            no_console: false,
            config: None,
            use_default_join_token_file: true,
            kv_cache_disk: None,
            kv_cache_disk_dir: None,
            kv_cache_min_free: None,
            no_peer_model_downloads: false,
            download_source: None,
            owner_key: None,
            control_bind: None,
            control_advertise_addr: None,
            owner_required: false,
            node_label: None,
            trust_policy: None,
            trust_owner: Vec::new(),
            nostr_discovery: false,
            audit_log_path: None,
            audit_log_format: AuditLogFormat::JsonLines,
            audit_log_level: AuditLevel::Info,
            audit_max_file_size: 100 * 1024 * 1024,
            audit_max_files: 10,
        }
    }
}

impl RuntimeOptions {
    /// Eligible local chat requests in single-mesh serving bypass loopback HTTP.
    pub const DEFAULT_LOCAL_STREAM_MODE: LocalStreamMode = LocalStreamMode::ExperimentalStreaming;

    /// Every invite token this process should try right now: the `join` /
    /// `MESH_LLM_JOIN` literals plus the current contents of every file-backed
    /// source.
    ///
    /// `self.join` deliberately holds literals only (see `join_sources`), so a
    /// consumer asking "does this process have a configured invite token?"
    /// must ask here rather than testing `self.join`; a token that lives only
    /// in a file is still a configured token.
    pub(crate) fn effective_join_tokens(&self) -> Vec<String> {
        super::join_sources::resolve_invite_tokens(
            &self.join,
            &self.join_files,
            self.config.as_deref(),
            self.use_default_join_token_file,
        )
        .tokens
    }

    pub fn validate_discovery_mode_args(&self) -> anyhow::Result<()> {
        if self.mesh_discovery_mode != MeshDiscoveryMode::Mdns {
            return Ok(());
        }

        if !self.nostr_relay.is_empty() {
            anyhow::bail!("--nostr-relay is only valid with --mesh-discovery-mode nostr");
        }
        if !self.relay.is_empty() {
            anyhow::bail!("--relay is only valid with --mesh-discovery-mode nostr");
        }
        if !self.relay_auth.is_empty() {
            anyhow::bail!("--relay-auth is only valid with --mesh-discovery-mode nostr");
        }

        Ok(())
    }
}
