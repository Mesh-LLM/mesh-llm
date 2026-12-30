use super::*;
use crate::crypto::{OwnerKeypair, OwnershipStatus, TrustPolicy, TrustStore};
use crate::mesh::{
    NodeRole, NodeStartupSpec, OwnerRuntimeConfig, QuicBindSelection, RelayConfig, RelayPolicy,
    ScopedNodeIdentity,
};

#[test]
fn certificate_paths_preserve_scoped_and_ordinary_storage() {
    let directory = tempfile::tempdir().unwrap();
    assert_eq!(
        owner_attestation_path(Some(directory.path())).unwrap(),
        directory.path().join("node-ownership.json")
    );
    // The home and key overrides belong to the process, so a child reads them.
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::certificate_paths_preserve_scoped_and_ordinary_storage"
        ),
        "MESH_LLM_TEST_HOME",
        directory.path().to_str().unwrap(),
    ) {
        return;
    }
    let state = Path::new(&std::env::var_os("MESH_LLM_TEST_HOME").unwrap()).join(".mesh-llm");
    let path_with_key = |key: PathBuf| {
        // SAFETY: the child runs this one test, on one thread.
        unsafe { std::env::set_var("MESH_LLM_NODE_KEY_PATH", key) };
        owner_attestation_path(None).unwrap()
    };
    assert_eq!(
        path_with_key(state.join("key")),
        state.join("node-ownership.json")
    );
    assert!(path_with_key(state.join("second.key")).starts_with(state.join("identities")));
}

/// A node started with `MESH_LLM_EPHEMERAL_KEY` next to a persistent one, on
/// the same account, must leave the persistent node's certificate alone, at
/// startup and when it renews its own.
#[tokio::test]
async fn an_ephemeral_key_keeps_its_certificate_off_the_default_path() {
    const DAY_MS: u64 = 24 * 60 * 60 * 1000;
    let directory = tempfile::tempdir().unwrap();
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::an_ephemeral_key_keeps_its_certificate_off_the_default_path"
        ),
        "MESH_LLM_TEST_HOME",
        directory.path().to_str().unwrap(),
    ) {
        return;
    }
    let home = PathBuf::from(std::env::var_os("MESH_LLM_TEST_HOME").unwrap());
    let default_path = owner_attestation_path(None).unwrap();
    assert!(
        default_path.starts_with(&home),
        "never write to the real user's default certificate"
    );
    let persistent = b"the persistent node's certificate";
    std::fs::create_dir_all(default_path.parent().unwrap()).unwrap();
    std::fs::write(&default_path, persistent).unwrap();
    // SAFETY: the child runs this one test, on one thread.
    unsafe { std::env::set_var("MESH_LLM_EPHEMERAL_KEY", "1") };

    let (node, _channels) = Node::start_with_spec(NodeStartupSpec {
        role: NodeRole::Worker,
        relay: RelayConfig {
            urls: &[],
            auths: &Default::default(),
            policy: RelayPolicy::Disabled,
        },
        quic_bind: QuicBindSelection {
            ip: Some(std::net::Ipv4Addr::LOCALHOST.into()),
            port: None,
        },
        max_vram_gb: Some(0.0),
        stage_device: None,
        local_stream_mode: skippy_inference_api::LocalStreamMode::Legacy,
        enumerate_host: false,
        owner_config: Some(OwnerRuntimeConfig {
            keypair: Some(OwnerKeypair::from_bytes(&[0x81; 32], &[0x82; 32]).unwrap()),
            control_bind: None,
            control_advertise_addr: None,
            node_label: None,
            trust_store: TrustStore::default(),
            trust_store_source: None,
            trust_policy: TrustPolicy::Off,
            activity: Default::default(),
            drain_timeout_secs: 30,
            drain_timeout_max_secs: 30,
            public_mesh: false,
            peer_model_downloads: true,
        }),
        config_path: Some(&home.join("config.toml")),
        memory_config_state: None,
        local_mesh_requirements: Default::default(),
        identity: None,
    })
    .await
    .unwrap();
    let signed = node.owner_attestation.lock().await.clone();
    let signed = signed.expect("signed in memory");
    assert_eq!(
        signed.claim.node_endpoint_id,
        hex::encode(node.id().as_bytes())
    );

    node.renew_owner_attestation_on_heartbeat(signed.claim.expires_at_unix_ms - DAY_MS)
        .await;
    let renewed = node.owner_attestation.lock().await.clone();
    assert_ne!(renewed, Some(signed), "renewed in memory");
    assert_eq!(std::fs::read(&default_path).unwrap(), persistent);
    node.close_endpoint().await;
}

/// Peers get the certificate with every announcement, so a node that keeps its
/// host details back must not name its host there either, at startup or at a
/// renewal. The scoped identity is the one `--memberships-config` uses.
#[tokio::test]
async fn the_certificate_names_the_host_only_when_the_node_enumerates_it() {
    const DAY_MS: u64 = 24 * 60 * 60 * 1000;
    let directory = tempfile::tempdir().unwrap();
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::the_certificate_names_the_host_only_when_the_node_enumerates_it"
        ),
        "MESH_LLM_TEST_HOME",
        directory.path().to_str().unwrap(),
    ) {
        return;
    }
    let home = PathBuf::from(std::env::var_os("MESH_LLM_TEST_HOME").unwrap());
    assert!(
        owner_attestation_path(None).unwrap().starts_with(&home),
        "never write to the real user's default certificate"
    );

    for enumerate_host in [false, true] {
        for scoped in [false, true] {
            let case = format!("enumerate_host: {enumerate_host}, scoped: {scoped}");
            let (node, _channels) = Node::start_with_spec(NodeStartupSpec {
                role: NodeRole::Worker,
                relay: RelayConfig {
                    urls: &[],
                    auths: &Default::default(),
                    policy: RelayPolicy::Disabled,
                },
                quic_bind: QuicBindSelection {
                    ip: Some(std::net::Ipv4Addr::LOCALHOST.into()),
                    port: None,
                },
                max_vram_gb: Some(0.0),
                stage_device: None,
                local_stream_mode: skippy_inference_api::LocalStreamMode::Legacy,
                enumerate_host,
                owner_config: Some(OwnerRuntimeConfig {
                    keypair: Some(OwnerKeypair::from_bytes(&[0x91; 32], &[0x92; 32]).unwrap()),
                    control_bind: None,
                    control_advertise_addr: None,
                    node_label: None,
                    trust_store: TrustStore::default(),
                    trust_store_source: None,
                    trust_policy: TrustPolicy::Off,
                    activity: Default::default(),
                    drain_timeout_secs: 30,
                    drain_timeout_max_secs: 30,
                    public_mesh: false,
                    peer_model_downloads: true,
                }),
                config_path: Some(&home.join("config.toml")),
                memory_config_state: None,
                local_mesh_requirements: Default::default(),
                identity: scoped.then(|| ScopedNodeIdentity {
                    key: iroh::SecretKey::generate(),
                    state_dir: home.join("scoped"),
                }),
            })
            .await
            .unwrap();
            let expected = enumerate_host.then(|| node.hostname.clone()).flatten();
            let signed = node.owner_attestation.lock().await.clone().unwrap();
            assert_eq!(signed.claim.hostname_hint, expected, "{case}: start");

            node.renew_owner_attestation_on_heartbeat(signed.claim.expires_at_unix_ms - DAY_MS)
                .await;
            let renewed = node.owner_attestation.lock().await.clone().unwrap();
            assert_ne!(renewed, signed, "{case}: renewed");
            assert_eq!(renewed.claim.hostname_hint, expected, "{case}: renewal");
            node.close_endpoint().await;
        }
    }
}

/// A node whose 7-day certificate enters its 36-hour renewal window re-signs
/// it for a full lifetime, so peers checking the expiry keep admitting it.
#[tokio::test]
async fn a_running_node_renews_its_ownership_certificate_inside_the_window() {
    use crate::crypto::{
        DEFAULT_NODE_CERT_LIFETIME_SECS, sign_node_ownership, verify_node_ownership,
    };
    const HOUR_MS: u64 = 60 * 60 * 1000;
    let lifetime_ms = DEFAULT_NODE_CERT_LIFETIME_SECS * 1000;
    let owner = crate::crypto::OwnerKeypair::from_bytes(&[0xc1; 32], &[0xc2; 32]).unwrap();
    let mut node = Node::new_for_tests(NodeRole::Worker)
        .await
        .expect("test node");
    node.owner_keypair = Some(owner.clone());
    let start = crate::mesh::current_time_unix_ms();
    let first = sign_node_ownership(
        &owner,
        node.id().as_bytes(),
        start + lifetime_ms,
        Some("rig".to_string()),
        Some("host-a".to_string()),
    )
    .expect("sign the startup certificate");
    *node.owner_attestation.lock().await = Some(first.clone());

    let two_days_left = start + lifetime_ms - 48 * HOUR_MS;
    assert!(
        node.renew_owner_attestation_if_due(two_days_left)
            .await
            .expect("check outside the window")
            .is_none(),
        "48 hours left is outside the 36-hour window"
    );
    assert_eq!(node.owner_attestation.lock().await.as_ref(), Some(&first));

    let one_day_left = start + lifetime_ms - 24 * HOUR_MS;
    let renewed = node
        .renew_owner_attestation_if_due(one_day_left)
        .await
        .expect("renew inside the window")
        .expect("24 hours left is inside the window");
    assert_eq!(renewed.claim.expires_at_unix_ms, one_day_left + lifetime_ms);
    assert_ne!(renewed.claim.cert_id, first.claim.cert_id);
    assert_eq!(renewed.claim.node_label.as_deref(), Some("rig"));
    assert_eq!(renewed.claim.hostname_hint.as_deref(), Some("host-a"));
    assert_eq!(node.owner_attestation.lock().await.as_ref(), Some(&renewed));

    let summary = node.owner_summary().await;
    assert_eq!(summary.status, OwnershipStatus::Verified);
    assert_eq!(
        summary.cert_id.as_deref(),
        Some(renewed.claim.cert_id.as_str())
    );
    assert_eq!(summary.expires_at_unix_ms, Some(one_day_left + lifetime_ms));

    // What a peer sees once the startup certificate has expired.
    let past_first_expiry = start + lifetime_ms + HOUR_MS;
    let peer_view = |ownership| {
        verify_node_ownership(
            Some(ownership),
            node.id().as_bytes(),
            &TrustStore::default(),
            TrustPolicy::Off,
            past_first_expiry,
        )
        .status
    };
    assert_eq!(peer_view(&first), OwnershipStatus::Expired);
    assert_eq!(peer_view(&renewed), OwnershipStatus::Verified);
}

#[tokio::test]
async fn a_node_without_an_owner_key_has_no_certificate_to_renew() {
    let node = Node::new_for_tests(NodeRole::Worker)
        .await
        .expect("test node");
    let far_future = crate::mesh::current_time_unix_ms() + 365 * 24 * 60 * 60 * 1000;
    assert!(
        node.renew_owner_attestation_if_due(far_future)
            .await
            .expect("nothing to do")
            .is_none()
    );
}

/// A failed write is retried even though the renewed certificate is no longer due.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_save_of_the_renewed_certificate_is_retried_on_the_next_heartbeat() {
    use crate::crypto::sign_node_ownership;
    const DAY_MS: u64 = 24 * 60 * 60 * 1000;
    let owner = crate::crypto::OwnerKeypair::from_bytes(&[0xd1; 32], &[0xd2; 32]).unwrap();
    let dir = tempfile::tempdir().expect("temp dir");
    // A file where the ownership file's directory should be: writes fail.
    let blocker = dir.path().join("identity");
    std::fs::write(&blocker, b"not a directory").expect("blocker");
    let ownership_file = blocker.join("node-ownership.json");
    let mut node = Node::new_for_tests(NodeRole::Worker)
        .await
        .expect("test node");
    node.owner_keypair = Some(owner.clone());
    node.owner_attestation_path = Some(ownership_file.clone());
    let due = sign_node_ownership(
        &owner,
        node.id().as_bytes(),
        crate::mesh::current_time_unix_ms() + DAY_MS,
        None,
        None,
    )
    .expect("sign a certificate a day from expiry");
    *node.owner_attestation.lock().await = Some(due);

    node.run_heartbeat_cycle(&mut Default::default()).await;
    let renewed = node
        .owner_attestation
        .lock()
        .await
        .clone()
        .expect("the node keeps a certificate");
    assert!(renewed.claim.expires_at_unix_ms > crate::mesh::current_time_unix_ms() + 6 * DAY_MS);
    assert!(!ownership_file.exists(), "the write failed");

    // The pending save must succeed without another certificate renewal.
    std::fs::remove_file(&blocker).expect("unblock");
    node.run_heartbeat_cycle(&mut Default::default()).await;
    let saved: SignedNodeOwnership = serde_json::from_str(
        &std::fs::read_to_string(&ownership_file).expect("written on the next heartbeat"),
    )
    .expect("a certificate");
    assert_eq!(saved, renewed);
    assert!(node.unsaved_owner_attestation.lock().await.is_none());

    // Once saved, a heartbeat writes nothing more.
    std::fs::remove_file(&ownership_file).expect("remove");
    node.run_heartbeat_cycle(&mut Default::default()).await;
    assert!(!ownership_file.exists());
}

/// Whatever kind of second node runs on the account, the saved identity's
/// certificate stays, at startup and at a renewal. Only a node with a key file
/// of its own saves one, with that identity's state.
#[tokio::test]
async fn no_kind_of_second_node_writes_the_default_certificate() {
    const DAY_MS: u64 = 24 * 60 * 60 * 1000;
    let directory = tempfile::tempdir().unwrap();
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::no_kind_of_second_node_writes_the_default_certificate"
        ),
        "MESH_LLM_TEST_HOME",
        directory.path().to_str().unwrap(),
    ) {
        return;
    }
    let home = PathBuf::from(std::env::var_os("MESH_LLM_TEST_HOME").unwrap());
    let state = home.join(".mesh-llm");
    let default_path = state.join("node-ownership.json");
    let own_key = home.join("second.key");
    let own_path = mesh_llm_membership::node_ownership_path_for(&own_key).unwrap();
    std::fs::create_dir_all(&state).unwrap();
    std::fs::write(&default_path, "the saved node's").unwrap();

    for (role, ephemeral, has_own_key) in [
        (NodeRole::Client, false, false),
        (NodeRole::Client, true, false),
        (NodeRole::Client, true, true),
        (NodeRole::Worker, true, false),
        (NodeRole::Worker, true, true),
        (NodeRole::Client, false, true),
        (NodeRole::Worker, false, true),
    ] {
        let case = format!("{role:?}, ephemeral: {ephemeral}, own key: {has_own_key}");
        // SAFETY: the child runs this one test, on one thread.
        unsafe {
            std::env::remove_var("MESH_LLM_EPHEMERAL_KEY");
            std::env::remove_var("MESH_LLM_NODE_KEY_PATH");
            if ephemeral {
                std::env::set_var("MESH_LLM_EPHEMERAL_KEY", "1");
            }
            if has_own_key {
                std::env::set_var("MESH_LLM_NODE_KEY_PATH", &own_key);
            }
        }
        let owner = OwnerRuntimeConfig {
            keypair: Some(OwnerKeypair::from_bytes(&[0x81; 32], &[0x82; 32]).unwrap()),
            control_bind: None,
            control_advertise_addr: None,
            node_label: None,
            trust_store: TrustStore::default(),
            trust_store_source: None,
            trust_policy: TrustPolicy::Off,
            activity: Default::default(),
            drain_timeout_secs: 30,
            drain_timeout_max_secs: 30,
            public_mesh: false,
            peer_model_downloads: true,
        };
        let (node, _channels) = Node::start(
            role,
            RelayConfig {
                urls: &[],
                auths: &Default::default(),
                policy: RelayPolicy::Disabled,
            },
            QuicBindSelection {
                ip: Some(std::net::Ipv4Addr::LOCALHOST.into()),
                port: None,
            },
            Some(0.0),
            false,
            Some(owner),
            Some(&home.join("config.toml")),
            Default::default(),
        )
        .await
        .unwrap();
        let signed = node.owner_attestation.lock().await.clone().expect("signed");
        let saved = || crate::crypto::load_node_ownership(&own_path).ok();
        let saves = has_own_key && !ephemeral;
        assert_eq!(saved(), saves.then(|| signed.clone()), "{case}: start");

        node.renew_owner_attestation_on_heartbeat(signed.claim.expires_at_unix_ms - DAY_MS)
            .await;
        let renewed = node.owner_attestation.lock().await.clone().unwrap();
        assert_ne!(renewed, signed, "{case}: renewed in memory");
        assert_eq!(saved(), saves.then_some(renewed), "{case}: renewal");
        let default = std::fs::read_to_string(&default_path).unwrap();
        assert_eq!(default, "the saved node's", "{case}");
        node.close_endpoint().await;
        let _ = std::fs::remove_file(&own_path);
    }
}
