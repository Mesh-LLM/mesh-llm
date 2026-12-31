//! `network.port_mapping`: turned off, no endpoint of a node asks the router
//! for a port.

use super::*;
use crate::mesh::node::{MembershipNodeConfig, NodeStartupSpec, ScopedNodeIdentity};
use mesh_client::{
    ClientBuilder, ControlPlaneBootstrapOptions, ControlPlaneConnection, InviteToken,
};

/// What iroh's port mapper logs while a node with this `config.toml` binds each
/// endpoint it can have: its own, a membership's, the owner-control listener's
/// and a direct-rescue one. It also makes an outgoing owner-control connection,
/// as the management API does.
async fn port_mapper_log(config: &str) -> Result<String> {
    let dir = tempfile::tempdir()?;
    let config_path = dir.path().join("config.toml");
    std::fs::write(&config_path, config)?;
    let log = tempfile::NamedTempFile::new()?;
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter("portmapper=debug")
        .with_ansi(false)
        .with_writer(log.reopen()?)
        .finish();
    // The port mapper runs in tasks iroh spawns. They stay on this thread,
    // since `#[tokio::test]` has no other.
    let _logging = tracing::subscriber::set_default(subscriber);

    let owner = test_owner_keypair(0x71, 0x72);
    let auths = HashMap::new();
    let relay = RelayConfig {
        urls: &[],
        auths: &auths,
        policy: RelayPolicy::ExplicitlyDisabled,
    };
    let secret_key = SecretKey::generate();
    let (mut node, _channels) = Node::start_with_spec(NodeStartupSpec {
        role: super::super::NodeRole::Worker,
        relay,
        quic_bind: QuicBindSelection {
            ip: Some(std::net::Ipv4Addr::LOCALHOST.into()),
            port: None,
        },
        max_vram_gb: Some(0.0),
        stage_device: None,
        enumerate_host: false,
        owner_config: None,
        config_path: Some(&config_path),
        memory_config_state: None,
        local_mesh_requirements: crate::MeshRequirements::unrestricted(),
        identity: Some(ScopedNodeIdentity {
            key: secret_key.clone(),
            state_dir: dir.path().to_path_buf(),
        }),
        local_stream_mode: skippy_inference_api::LocalStreamMode::Legacy,
    })
    .await?;

    node.owner_keypair = Some(owner.clone());
    let (membership, _membership_channels) = node
        .start_membership_node(MembershipNodeConfig {
            mesh_name: "team",
            secret_key: SecretKey::generate(),
            relay,
            quic_port: None,
            trusted_owners: &[owner.owner_id()],
            enumerate_host: false,
        })
        .await?;

    // A node with a scoped identity starts no owner-control listener itself.
    node.full_model_only = false;
    *node.owner_summary.lock().await = verified_owner_summary("owner-a");
    node.maybe_start_control_listener(secret_key, None, None)
        .await?;
    let control_endpoint = node
        .control_endpoint()
        .await
        .expect("start an owner-control listener");
    let client = ClientBuilder::new(owner, InviteToken("local-control".to_string())).build()?;
    let ControlPlaneConnection::OwnerControl(control_client) = client
        .connect_control_plane(
            ControlPlaneBootstrapOptions::new().with_control_endpoint(control_endpoint),
        )
        .await?;

    let rescue = node
        .bind_direct_rescue_endpoint(make_test_endpoint_id(0x73))
        .await
        .expect("bind a direct-rescue endpoint");

    // Each port mapper logs as soon as its task first runs.
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let logged = std::fs::read_to_string(log.path())?;

    control_client.close().await;
    rescue.close().await;
    node.shutdown_control_listener().await;
    membership.close_endpoint().await;
    node.close_endpoint().await;
    Ok(logged)
}

#[tokio::test]
async fn no_endpoint_asks_the_router_for_a_port_when_port_mapping_is_off() -> Result<()> {
    // In a child process, no other test's log settings can hide the port
    // mapper's lines, and no variable overrides the config.
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::no_endpoint_asks_the_router_for_a_port_when_port_mapping_is_off"
        ),
        mesh_llm_config::MESH_LLM_DNS_FALLBACK_ENV,
        "never",
    ) {
        return Ok(());
    }

    let by_default = port_mapper_log("").await?;
    assert_eq!(
        by_default.matches("portmap starting").count(),
        4,
        "each endpoint except the outgoing owner-control one should start a port mapper by \
         default:\n{by_default}"
    );
    assert_eq!(
        port_mapper_log("[network]\nport_mapping = false\n").await?,
        ""
    );
    Ok(())
}
