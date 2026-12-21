//! Startup of a node embedded by an SDK consumer.

use super::embedded_readiness::EmbeddedReadinessTx;
use super::run_auto::run_runtime_cli;
use super::tracing_writer::initialize_embedded_runtime_entrypoint;
use super::{RuntimeOptions, RuntimeSurface};
use crate::network::discovery as mesh_discovery;
use crate::{api, plugin};
use anyhow::Result;
use mesh_llm_events::LogFormat;
use std::net::IpAddr;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EmbeddedRuntimeMode {
    Serve,
    Client,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EmbeddedRuntimeDiscoveryMode {
    Nostr,
    Mdns,
}

pub(crate) struct EmbeddedRuntimeOptions {
    pub(crate) mode: EmbeddedRuntimeMode,
    pub(crate) models: Vec<String>,
    pub(crate) join: Vec<String>,
    pub(crate) auto: bool,
    pub(crate) api_port: u16,
    pub(crate) console_port: u16,
    pub(crate) mesh_name: Option<String>,
    pub(crate) max_vram_gb: Option<f64>,
    pub(crate) publish: bool,
    pub(crate) discovery_mode: EmbeddedRuntimeDiscoveryMode,
    pub(crate) relay: Vec<String>,
    pub(crate) relay_auth: Vec<(String, String)>,
    pub(crate) disable_iroh_relays: bool,
    pub(crate) nostr_relay: Vec<String>,
    pub(crate) region: Option<String>,
    pub(crate) node_name: Option<String>,
    pub(crate) bind_ip: Option<IpAddr>,
    pub(crate) bind_port: Option<u16>,
    pub(crate) listen_all: bool,
    pub(crate) enumerate_host: bool,
    pub(crate) owner_key: Option<PathBuf>,
    pub(crate) owner_required: bool,
    pub(crate) node_label: Option<String>,
    pub(crate) trust_policy: Option<crate::crypto::TrustPolicy>,
    pub(crate) trust_owner: Vec<String>,
    pub(crate) mesh_requirements: crate::plugin::MeshRequirementsConfig,
    pub(crate) config_path: Option<PathBuf>,
    pub(crate) memory_config: Option<Box<plugin::MeshConfig>>,
    pub(crate) log_format: LogFormat,
    pub(crate) headless: bool,
    pub(crate) control_rx: Option<tokio::sync::mpsc::UnboundedReceiver<api::RuntimeControlRequest>>,
    pub(crate) embedded_readiness_tx: Option<EmbeddedReadinessTx>,
}

impl EmbeddedRuntimeOptions {
    fn runtime_surface(&self) -> RuntimeSurface {
        match self.mode {
            EmbeddedRuntimeMode::Serve => RuntimeSurface::Serve,
            EmbeddedRuntimeMode::Client => RuntimeSurface::Client,
        }
    }
}

pub(crate) async fn run_embedded_runtime(mut options: EmbeddedRuntimeOptions) -> Result<()> {
    initialize_embedded_runtime_entrypoint()?;
    let memory_config = options.memory_config.take();
    if let Some(config) = &memory_config {
        crate::initialize_logging_foundation(&config.logging).await;
    } else {
        crate::sdk::embedded_logging::initialize_embedded_logging(options.config_path.as_deref())
            .await?;
    }

    let surface = options.runtime_surface();
    let control_rx = options.control_rx.take();
    let embedded_readiness_tx = options.embedded_readiness_tx.take();
    let mut options = options_from_embedded_options(options);
    options.use_default_join_token_file = memory_config.is_none();
    crate::sdk::embedded_shutdown::stopped_during_startup_is_ok(
        run_runtime_cli(
            options,
            Some(surface),
            None,
            control_rx,
            embedded_readiness_tx,
            memory_config,
        )
        .await,
    )
}

fn options_from_embedded_options(embedded: EmbeddedRuntimeOptions) -> RuntimeOptions {
    RuntimeOptions {
        log_format: embedded.log_format,
        client: matches!(embedded.mode, EmbeddedRuntimeMode::Client),
        model: embedded.models.into_iter().map(PathBuf::from).collect(),
        join: embedded.join,
        join_files: Vec::new(),
        auto: embedded.auto,
        port: embedded.api_port,
        console: embedded.console_port,
        headless: embedded.headless,
        publish: embedded.publish,
        mesh_name: embedded.mesh_name,
        max_vram: embedded.max_vram_gb,
        mesh_discovery_mode: match embedded.discovery_mode {
            EmbeddedRuntimeDiscoveryMode::Nostr => mesh_discovery::MeshDiscoveryMode::Nostr,
            EmbeddedRuntimeDiscoveryMode::Mdns => mesh_discovery::MeshDiscoveryMode::Mdns,
        },
        relay: embedded.relay,
        relay_auth: embedded.relay_auth,
        disable_iroh_relays: embedded.disable_iroh_relays,
        nostr_relay: embedded.nostr_relay,
        region: embedded.region,
        name: embedded.node_name,
        bind_ip: embedded.bind_ip,
        bind_port: embedded.bind_port,
        listen_all: embedded.listen_all,
        no_enumerate_host: !embedded.enumerate_host,
        owner_key: embedded.owner_key,
        owner_required: embedded.owner_required,
        node_label: embedded.node_label,
        trust_policy: embedded.trust_policy,
        trust_owner: embedded.trust_owner,
        min_node_version: embedded.mesh_requirements.min_node_version,
        max_node_version: embedded.mesh_requirements.max_node_version,
        min_protocol_version: embedded.mesh_requirements.min_protocol_version,
        max_protocol_version: embedded.mesh_requirements.max_protocol_version,
        require_release_attestation: embedded.mesh_requirements.require_release_attestation,
        require_signed_gossip: embedded.mesh_requirements.require_signed_gossip,
        release_signer_key: embedded.mesh_requirements.release_signer_keys,
        config: embedded.config_path,
        ..RuntimeOptions::default()
    }
}
