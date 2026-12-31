//! Node construction with explicit identity/storage ownership.

use super::startup::*;
use super::*;
use crate::mesh::private_nodes::PrivateNodes;
use crate::mesh::request_tier::RequestTierOwners;
use crate::mesh::state_owner::StateOwner;

pub(crate) struct ScopedNodeIdentity {
    pub key: SecretKey,
    pub state_dir: std::path::PathBuf,
}

pub(crate) struct NodeStartupSpec<'a> {
    pub role: NodeRole,
    pub relay: RelayConfig<'a>,
    pub quic_bind: QuicBindSelection,
    pub max_vram_gb: Option<f64>,
    /// The device `serve --device` names, for the stages of a peer's split.
    pub stage_device: Option<skippy_protocol::StageDevice>,
    pub enumerate_host: bool,
    pub owner_config: Option<OwnerRuntimeConfig>,
    pub config_path: Option<&'a std::path::Path>,
    pub memory_config_state: Option<Box<crate::runtime::config_state::ConfigState>>,
    pub local_mesh_requirements: crate::MeshRequirements,
    pub identity: Option<ScopedNodeIdentity>,
    pub local_stream_mode: skippy_inference_api::LocalStreamMode,
}

impl Node {
    /// The public address raw STUN observes, or `None` when LAN-only
    /// discovery disables raw STUN.
    async fn startup_public_addr(
        endpoint: &Endpoint,
        relay: RelayConfig<'_>,
    ) -> Option<stun::PublicAddr> {
        if relay.policy.uses_raw_stun() {
            stun_public_addr(endpoint, relay.policy.uses_relay()).await
        } else {
            tracing::info!("Raw STUN: disabled by LAN-only discovery mode");
            None
        }
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "preserve the ordinary node constructor for transport fixtures"
    )]
    /// Start an ordinary node with the process-default identity and storage.
    /// Returns transport receivers for the caller to wire into runtime services.
    pub async fn start(
        role: NodeRole,
        relay: RelayConfig<'_>,
        quic_bind: QuicBindSelection,
        max_vram_gb: Option<f64>,
        enumerate_host: bool,
        owner_config: Option<OwnerRuntimeConfig>,
        config_path: Option<&std::path::Path>,
        local_mesh_requirements: crate::MeshRequirements,
    ) -> Result<(Self, TunnelChannels)> {
        Self::start_with_spec(NodeStartupSpec {
            role,
            relay,
            quic_bind,
            max_vram_gb,
            stage_device: None,
            enumerate_host,
            owner_config,
            config_path,
            memory_config_state: None,
            local_mesh_requirements,
            identity: None,
            local_stream_mode: skippy_inference_api::LocalStreamMode::Legacy,
        })
        .await
    }

    /// Construct a node with explicit transport, ownership and optional scoped identity.
    ///
    /// A scoped identity uses its own persisted membership and advertises no split
    /// capacity. The caller must attach any release proof before accepting or joining peers.
    pub(crate) async fn start_with_spec(
        spec: NodeStartupSpec<'_>,
    ) -> Result<(Self, TunnelChannels)> {
        let NodeStartupSpec {
            role,
            relay,
            quic_bind,
            max_vram_gb,
            stage_device,
            enumerate_host,
            owner_config,
            config_path,
            memory_config_state,
            local_mesh_requirements,
            identity,
            local_stream_mode,
        } = spec;
        let identity = identity.as_ref();
        let startup = node_startup_key(identity, &role).await?;
        let secret_key = startup.key;
        let config_state_init = match memory_config_state {
            Some(state) => *state,
            None => super::startup::load_config_state(config_path)?,
        };
        let network = &config_state_init.config().network;
        let (endpoint, public_addr) =
            bind_discoverable_endpoint(secret_key.clone(), relay, quic_bind, network).await?;

        let (peer_change_tx, peer_change_rx) = watch::channel(0usize);
        let (tunnel_tx, tunnel_rx) = tokio::sync::mpsc::channel(256);
        let (tunnel_http_tx, tunnel_http_rx) = tokio::sync::mpsc::channel(256);
        let (stage_transport_tx, stage_transport_rx) = tokio::sync::mpsc::channel(256);

        super::startup::end_if_stopping(&endpoint).await?;
        let config = config_state_init.config();
        let reload = identity.is_none() && !config_state_init.is_in_memory();
        let device = stage_device.as_ref();
        let hardware = hardware_for_identity(config, &role, max_vram_gb, identity, device);
        let state_dir = identity.map(|id| id.state_dir.as_path());
        let owner_runtime = init_owner_runtime(
            owner_config.as_ref(),
            endpoint.id(),
            // Every peer gets the certificate, and a renewal copies its hint.
            enumerate_host.then(|| hardware.hostname.clone()).flatten(),
            state_dir,
            startup.ephemeral,
        )?;
        let owner_summary = verify_node_ownership(
            owner_runtime.owner_attestation.as_ref(),
            endpoint.id().as_bytes(),
            &owner_runtime.trust_store,
            TrustPolicy::Off,
            current_time_unix_ms(),
        );
        let config_revision_init = config_state_init.revision();
        let live_request_defaults = config_state_init.live_request_defaults();
        let runtime_data_collector = crate::runtime_data::RuntimeDataCollector::new();
        let runtime_data_producer = routing_runtime_data_producer(&runtime_data_collector);

        let owner_keypair = owner_config.as_ref().and_then(|c| c.keypair.clone());
        let policy = StartupPolicies::new(owner_config.as_ref());

        let node = Node {
            endpoint,
            endpoint_secret_key: secret_key.clone(),
            public_addr,
            quic_bind,
            relay_policy: relay.policy,
            dns_fallback: network.effective_dns_fallback(),
            port_mapping: network.port_mapping_enabled(),
            owner_keypair,
            local_mesh_requirements,
            state: Arc::new(Mutex::new(MembershipState::default())),
            plugin_message_history: Default::default(),
            direct_rescue_endpoints: super::direct_rescue::DirectRescueEndpoints::default(),
            state_owner: StateOwner::for_role(&role),
            role: Arc::new(Mutex::new(role)),
            host_role_claims: Arc::new(Mutex::new(HostRoleClaims::default())),
            models: Arc::new(Mutex::new(Vec::new())),
            model_source: Arc::new(Mutex::new(None)),
            serving_models: Arc::new(Mutex::new(Vec::new())),
            served_model_descriptors: Arc::new(Mutex::new(Vec::new())),
            receipt_models: Arc::default(),
            served_model_generations: Arc::new(Mutex::new(HashMap::new())),
            served_model_weights_ports: Arc::new(Mutex::new(HashMap::new())),
            model_runtime_descriptors: Arc::new(Mutex::new(Vec::new())),
            hosted_models: Arc::new(Mutex::new(Vec::new())),
            llama_ready: Arc::new(Mutex::new(false)),
            available_models: Arc::new(Mutex::new(Vec::new())),
            requested_models: Arc::new(Mutex::new(Vec::new())),
            startup_models_resolving: Arc::default(),
            explicit_model_interests: Arc::new(Mutex::new(Vec::new())),
            model_demand: Arc::new(std::sync::Mutex::new(HashMap::new())),
            requirement_mesh_state: Arc::new(Mutex::new(None)),
            adopted_membership_file: state_dir.map(|dir| dir.join("adopted_membership.json")),
            identity_state_dir: state_dir.map(std::path::Path::to_path_buf),
            receipt_evidence_dir: receipt_evidence_dir(identity),
            full_model_only: identity.is_some(),
            mesh_id: Arc::new(Mutex::new(None)),
            mesh_id_changed: Arc::new(tokio::sync::watch::channel(()).0),
            mesh_policy_hash: Arc::new(Mutex::new(None)),
            signed_genesis_policy: Arc::new(Mutex::new(None)),
            gossip_verification: Arc::default(),
            unadmitted_decodes: Arc::default(),
            inbound_connection_slots: super::pre_admission::new_inbound_connection_slots(),
            gossip_encoder: Arc::default(),
            gossip_reply_limiter: Arc::default(),
            peer_discovery: Arc::default(),
            bootstrap_token: Arc::new(Mutex::new(None)),
            join_targets: Arc::new(Mutex::new(Vec::new())),
            first_joined_mesh_ts: Arc::new(Mutex::new(None)),
            accepting: Arc::default(),
            vram_bytes: hardware.vram_bytes,
            local_runtime_capacity_bytes: hardware.local_runtime_capacity_bytes,
            host_ram_capacity_bytes: hardware.host_ram_capacity_bytes,
            cpu_onnx_capacity_bytes: hardware.cpu_onnx_capacity_bytes,
            host_ram_offload_gain_bytes: hardware.host_ram_offload_gain_bytes,
            peer_change_tx,
            peer_change_rx,
            inflight_requests: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            inflight_change_tx: watch::channel(0u64).0,
            routing_metrics: crate::network::metrics::RoutingMetrics::default(),
            routing_telemetry: Arc::new(std::sync::Mutex::new(None)),
            cache_affinity_inventory: Arc::default(),
            swarm_capture: Arc::new(std::sync::Mutex::new(None)),
            local_request_metrics: Arc::new(LocalRequestMetricsSampler::default()),
            plugin_frame_telemetry: Arc::new(PluginFrameTelemetry::default()),
            runtime_data_producer,
            tunnel_tx,
            tunnel_http_tx,
            stage_transport_tx,
            native_inference: Default::default(),
            stage_control_tx: Arc::new(Mutex::new(None)),
            stage_control_lifecycle: Arc::new(Mutex::new(None)),
            stage_transport_bridges: Arc::new(Mutex::new(HashMap::new())),
            stage_transport_aliases: Arc::new(Mutex::new(HashMap::new())),
            stage_topologies: Arc::new(Mutex::new(StageTopologyState::default())),
            plugin_manager: Arc::new(Mutex::new(None)),
            display_name: Arc::new(Mutex::new(None)),
            owner_attestation: Arc::new(Mutex::new(owner_runtime.owner_attestation)),
            plugin_keys: crate::mesh::plugin_keys::PluginKeys::default(),
            model_requirements: Default::default(),
            unmatched_model_requirements: Default::default(),
            release_attestation: Arc::new(Mutex::new(None)),
            release_attestation_summary: Arc::default(),
            owner_summary: Arc::new(Mutex::new(owner_summary)),
            control_listener: Arc::new(Mutex::new(None)),
            trust_store: Arc::new(Mutex::new(owner_runtime.trust_store)),
            trust_store_source: owner_runtime.trust_store_source,
            trust_policy: owner_runtime.trust_policy,
            private_nodes: PrivateNodes::kept_current(config, config_path, reload),
            request_tier_owners: RequestTierOwners::kept_current(config, config_path, reload),
            enumerate_host,
            gpu_name: hardware.gpu_name,
            hostname: hardware.hostname,
            is_soc: hardware.is_soc,
            gpu_vram: hardware.gpu_vram,
            gpu_reserved_bytes: hardware.gpu_reserved_bytes,
            advertised_memory: hardware.memory,
            gpu_benchmark: Arc::default(),
            config_state: Arc::new(tokio::sync::Mutex::new(config_state_init)),
            live_request_defaults,
            peer_blocks: identity.map_or_else(
                crate::network::peer_blocks::PeerBlocks::for_this_node,
                |identity| crate::network::peer_blocks::PeerBlocks::load(&identity.state_dir),
            ),
            receipt_audits: Arc::default(),
            route_target_health: Arc::new(std::sync::OnceLock::new()),
            config_revision_tx: Arc::new(tokio::sync::watch::channel(config_revision_init).0),
            activity_policy_guard: policy.activity,
            public_mesh: policy.public_mesh,
            drain_timeout_secs: policy.drain_timeout_secs,
            drain_timeout_max_secs: policy.drain_timeout_max_secs,
            peer_stage_source_fetch: policy.peer_stage_source_fetch,
            stage_device,
            runtime_intents: Arc::new(std::sync::Mutex::new(Vec::new())),
            runtime_instance_lifecycles: Arc::new(std::sync::Mutex::new(HashMap::new())),
            owner_lifecycle_response_cache: OwnerLifecycleResponseCache::default(),
            #[cfg(test)]
            test_apply_config_deadline: Arc::default(),
            #[cfg(test)]
            test_admission_deadline: None,
            native_model_lifecycle: Arc::default(),
            model_intent_tx: Arc::new(tokio::sync::Mutex::new(None)),
            memberships: MeshMemberships::default(),
            owner_attestation_path: saved_owner_attestation_path(state_dir, startup.ephemeral),
            unsaved_owner_attestation: Arc::default(),
            local_endpoints: LocalEndpoints::default(),
            is_membership: false,
            local_stream_mode: Arc::new(super::AtomicLocalStreamMode::new(local_stream_mode)),
        };

        node.maybe_start_control_listener(
            secret_key,
            owner_config.as_ref().and_then(|config| config.control_bind),
            owner_config.as_ref().and_then(|c| c.control_advertise_addr),
        )
        .await?;

        // Accept loop starts but waits for start_accepting() before processing connections.
        // This lets a node exist before it is ready to accept mesh traffic.
        node.spawn_accept_loop();

        Ok((
            node,
            TunnelChannels {
                rpc: tunnel_rx,
                http: tunnel_http_rx,
                stage: stage_transport_rx,
            },
        ))
    }
}

/// Scoped full-model attachments must not offer capacity to split scheduling.
/// Where a node keeps failed-audit evidence. A scoped identity keeps it in its
/// own state directory; an ordinary node (no scoped identity) in the process
/// default identity state directory, which is where its `peer_blocks.json` is.
/// A directory that cannot be resolved, or is relative to the working
/// directory, keeps no evidence: the cause is logged here, once, and each
/// failed audit then says its evidence was not kept.
fn receipt_evidence_dir(identity: Option<&ScopedNodeIdentity>) -> Option<std::path::PathBuf> {
    let directory = match identity {
        Some(identity) => identity.state_dir.clone(),
        None => match crate::mesh::identity_state_dir() {
            Ok(directory) => directory,
            Err(error) => {
                tracing::warn!(
                    "receipt evidence: no state directory ({error}); failed-audit evidence will not be kept"
                );
                return None;
            }
        },
    };
    if !directory.is_absolute() {
        tracing::warn!(
            "receipt evidence: the state directory {} is not absolute; failed-audit evidence will not be kept",
            directory.display()
        );
        return None;
    }
    Some(directory)
}

/// The key a node starts with: a scoped identity's own, which is never a
/// throwaway one, or else the key chosen at startup.
async fn node_startup_key(
    identity: Option<&ScopedNodeIdentity>,
    role: &NodeRole,
) -> Result<StartupKey> {
    match identity {
        Some(identity) => Ok(StartupKey {
            key: identity.key.clone(),
            ephemeral: false,
        }),
        None => startup_secret_key(role).await,
    }
}

fn hardware_for_identity(
    config: &crate::plugin::MeshConfig,
    role: &NodeRole,
    max_vram_gb: Option<f64>,
    identity: Option<&ScopedNodeIdentity>,
    stage_device: Option<&skippy_protocol::StageDevice>,
) -> NodeHardwareSnapshot {
    let cpu_stage = stage_device.is_some_and(|device| device.backend_device == "CPU");
    let mut hardware = advertised_hardware_for_start(config, role, max_vram_gb, cpu_stage);
    hardware.memory.worker_device_pinned = stage_device.is_some();
    if identity.is_some() {
        hardware.vram_bytes = 0;
        hardware.local_runtime_capacity_bytes = 0;
        hardware.host_ram_capacity_bytes = 0;
        hardware.cpu_onnx_capacity_bytes = 0;
        hardware.host_ram_offload_gain_bytes = 0;
    }
    hardware
}

struct StartupPolicies {
    activity: crate::runtime::activity_policy::ActivityPolicyGuard,
    public_mesh: bool,
    drain_timeout_secs: u64,
    drain_timeout_max_secs: u64,
    peer_stage_source_fetch: crate::inference::skippy::StageSourceFetch,
}

impl StartupPolicies {
    /// Resolve activity, public-mesh, drain and peer-download policies from
    /// optional owner settings.
    fn new(owner: Option<&OwnerRuntimeConfig>) -> Self {
        let activity = owner
            .map(|owner| owner.activity.clone())
            .unwrap_or_default();
        Self {
            activity: crate::runtime::activity_policy::ActivityPolicyGuard::new(&activity),
            public_mesh: owner.is_some_and(|owner| owner.public_mesh),
            drain_timeout_secs: owner
                .map_or(mesh_llm_config::DEFAULT_DRAIN_TIMEOUT_SECS, |owner| {
                    owner.drain_timeout_secs
                }),
            drain_timeout_max_secs: owner
                .map_or(mesh_llm_config::DEFAULT_DRAIN_TIMEOUT_MAX_SECS, |owner| {
                    owner.drain_timeout_max_secs
                }),
            peer_stage_source_fetch: OwnerRuntimeConfig::peer_stage_source_fetch(owner),
        }
    }
}

/// Bind the endpoint and obtain discovery addresses permitted by the relay policy.
/// Relay readiness is bounded; LAN-only policy skips public STUN.
async fn bind_discoverable_endpoint(
    secret_key: SecretKey,
    relay: RelayConfig<'_>,
    quic_bind: QuicBindSelection,
    network: &mesh_llm_config::NetworkConfig,
) -> Result<(Endpoint, Option<crate::mesh::stun::PublicAddr>)> {
    let endpoint = bind_mesh_endpoint(
        secret_key,
        relay,
        quic_bind,
        network.effective_dns_fallback(),
        network.port_mapping_enabled(),
    )
    .await?;
    if relay.policy.uses_relay() {
        // Ensure invite tokens can include the relay; sinkholed networks still
        // proceed with direct UDP after the bounded wait.
        wait_for_endpoint_online(
            &endpoint,
            "Relay connected",
            "Relay connection timed out (5s) — proceeding without relay",
        )
        .await;
    }
    // Probe the endpoint's actual sockets. A configured bind port is not proof
    // of the externally visible NAT-mapped address.
    let public_addr = Node::startup_public_addr(&endpoint, relay).await;
    Ok((endpoint, public_addr))
}

fn routing_runtime_data_producer(
    collector: &crate::runtime_data::RuntimeDataCollector,
) -> crate::runtime_data::RuntimeDataProducer {
    collector.producer(crate::runtime_data::RuntimeDataSource {
        scope: "routing",
        plugin_data_key: None,
        plugin_endpoint_key: None,
    })
}

#[cfg(test)]
mod receipt_evidence_dir_tests {
    use super::receipt_evidence_dir;
    use mesh_llm_config::env_override_in_child_for_test;

    /// An ordinary node keeps evidence where its `peer_blocks.json` is: the
    /// process default state directory (which `identity_state_dir` itself
    /// moves under `identities/` for a custom key; that is its own logic and
    /// tests, and this resolver adds none).
    #[test]
    fn an_ordinary_node_resolves_the_default_state_directory() {
        let home = tempfile::tempdir().expect("home");
        if !env_override_in_child_for_test(
            concat!(
                module_path!(),
                "::an_ordinary_node_resolves_the_default_state_directory"
            ),
            "MESH_LLM_TEST_HOME",
            home.path().to_str().expect("utf-8 path"),
        ) {
            return;
        }
        let resolved = receipt_evidence_dir(None).expect("a state directory");
        assert_eq!(
            Some(resolved.clone()),
            crate::mesh::identity_state_dir().ok()
        );
        // the child made its own `home`: the directory it was given is in the environment
        let given = std::env::var_os("MESH_LLM_TEST_HOME").expect("the child's home");
        assert!(resolved.starts_with(&given), "{}", resolved.display());
    }

    /// A home relative to the working directory keeps no evidence: it would
    /// be written wherever the process happens to run.
    #[test]
    fn a_relative_state_directory_keeps_no_evidence() {
        if !env_override_in_child_for_test(
            concat!(
                module_path!(),
                "::a_relative_state_directory_keeps_no_evidence"
            ),
            "MESH_LLM_TEST_HOME",
            "relative-home",
        ) {
            return;
        }
        assert_eq!(receipt_evidence_dir(None), None);
    }

    #[test]
    fn a_scoped_identity_with_a_relative_state_directory_keeps_no_evidence() {
        let identity = super::ScopedNodeIdentity {
            key: iroh::SecretKey::generate(),
            state_dir: std::path::PathBuf::from("relative/state"),
        };
        assert_eq!(receipt_evidence_dir(Some(&identity)), None);
    }

    #[test]
    fn a_scoped_identity_keeps_its_own_state_directory() {
        // a temporary directory's path is absolute on every platform
        let temp = tempfile::tempdir().expect("state directory");
        let state = temp.path().join("scoped");
        let identity = super::ScopedNodeIdentity {
            key: iroh::SecretKey::generate(),
            state_dir: state.clone(),
        };
        assert_eq!(receipt_evidence_dir(Some(&identity)), Some(state));
    }
}
