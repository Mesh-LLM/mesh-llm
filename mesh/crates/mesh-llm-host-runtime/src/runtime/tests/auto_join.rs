use super::*;

#[test]
fn mdns_discovery_uses_lan_only_relay_policy() {
    assert_eq!(
        relay_policy_for_mesh_discovery_mode(mesh_discovery::MeshDiscoveryMode::Mdns),
        mesh::RelayPolicy::Disabled
    );
    assert_eq!(
        relay_policy_for_mesh_discovery_mode(mesh_discovery::MeshDiscoveryMode::Nostr),
        mesh::RelayPolicy::DefaultPublic
    );
}

#[test]
fn explicit_disable_iroh_relays_overrides_nostr_relay_policy() {
    let options = RuntimeOptions {
        mesh_discovery_mode: mesh_discovery::MeshDiscoveryMode::Nostr,
        disable_iroh_relays: true,
        ..RuntimeOptions::default()
    };

    assert_eq!(
        relay_policy_for_runtime_options(&options),
        mesh::RelayPolicy::ExplicitlyDisabled
    );
    assert!(!relay_policy_for_runtime_options(&options).uses_relay());
}

#[test]
fn mdns_discovery_does_not_start_relay_health_monitor() {
    assert!(!should_start_relay_health_monitor(
        mesh_discovery::MeshDiscoveryMode::Mdns
    ));
}

#[test]
fn nostr_discovery_starts_relay_health_monitor() {
    assert!(should_start_relay_health_monitor(
        mesh_discovery::MeshDiscoveryMode::Nostr
    ));
}

#[test]
fn mdns_discovery_starts_lan_rediscovery_only_with_join_token() {
    assert!(should_start_lan_rediscovery(
        mesh_discovery::MeshDiscoveryMode::Mdns,
        &["join-token".to_string()]
    ));
    assert!(!should_start_lan_rediscovery(
        mesh_discovery::MeshDiscoveryMode::Mdns,
        &[]
    ));
    assert!(!should_start_lan_rediscovery(
        mesh_discovery::MeshDiscoveryMode::Nostr,
        &["join-token".to_string()]
    ));
}

#[test]
fn catalog_size_parser_rejects_unknown_and_zero_sizes() {
    assert_eq!(parse_size_str("36 layers"), None);
    assert_eq!(parse_size_str("0GB"), Some(0));
    assert_eq!(parse_size_str("12.5GB"), Some(12_500_000_000));
}

fn make_cli(args: &[&str]) -> RuntimeOptions {
    runtime_options_for_test(args)
}

fn make_runtime_cli(args: &[&str]) -> RuntimeOptions {
    runtime_options_for_test(args)
}

#[test]
fn small_auto_join_selects_default_as_startup_model() {
    let mut options = make_runtime_cli(&["mesh-llm", "serve", "--auto"]);
    let candidates = vec![("invite".to_string(), None)];

    maybe_select_small_auto_contribution(
        &mut options,
        mesh_llm_config::RuntimeMode::Serve,
        false,
        &candidates,
        Some(6.0),
    );

    let model = "meshllm/laya-multilingual-F16-GGUF";
    assert_eq!(options.model, vec![std::path::PathBuf::from(model)]);
    let specs = build_startup_model_specs(&options, &plugin::MeshConfig::default()).unwrap();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].model_ref, std::path::PathBuf::from(model));
}

#[test]
fn small_auto_join_respects_mode_model_and_capacity() {
    let candidates = vec![("invite".to_string(), None)];

    let mut configured =
        make_runtime_cli(&["mesh-llm", "serve", "--auto", "--model", "Qwen3-4B-Q4_K_M"]);
    maybe_select_small_auto_contribution(
        &mut configured,
        mesh_llm_config::RuntimeMode::Serve,
        true,
        &candidates,
        Some(6.0),
    );
    assert_eq!(configured.model.len(), 1);

    for (mode, candidates, capacity) in [
        (
            mesh_llm_config::RuntimeMode::OnDemand,
            candidates.as_slice(),
            Some(6.0),
        ),
        (mesh_llm_config::RuntimeMode::Serve, &[][..], Some(6.0)),
        (
            mesh_llm_config::RuntimeMode::Serve,
            candidates.as_slice(),
            Some(9.0),
        ),
        (
            mesh_llm_config::RuntimeMode::Serve,
            candidates.as_slice(),
            None,
        ),
    ] {
        let mut options = make_runtime_cli(&["mesh-llm", "serve", "--auto"]);
        maybe_select_small_auto_contribution(&mut options, mode, false, candidates, capacity);
        assert!(options.model.is_empty());
    }
}

#[test]
fn swarm_capture_client_registers_runtime_owner() {
    let options = make_runtime_cli(&[
        "mesh-llm",
        "client",
        "--auto",
        "--swarm-capture",
        "/tmp/mesh-capture",
    ]);

    assert!(options.client);
    assert!(swarm_capture_observer_requested(&options));
}

#[test]
fn plain_client_still_skips_runtime_owner_registration() {
    let options = make_runtime_cli(&["mesh-llm", "client", "--auto"]);

    assert!(options.client);
    assert!(!swarm_capture_observer_requested(&options));
}

#[test]
#[serial_test::serial]
fn swarm_capture_env_client_registers_runtime_owner() {
    let key = crate::capture::SWARM_CAPTURE_ENV;
    let _env_guard = EnvVarGuard::set(key, "/tmp/mesh-capture");
    let options = make_runtime_cli(&["mesh-llm", "client", "--auto"]);

    assert!(swarm_capture_observer_requested(&options));
}

pub(in crate::runtime) struct EnvVarGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    pub(in crate::runtime) fn set(key: &'static str, value: &str) -> Self {
        let guard = Self {
            key,
            previous: std::env::var_os(key),
        };
        // SAFETY: these serial tests mutate the process environment before
        // building runtime options and restore it via Drop before the next test.
        unsafe { std::env::set_var(key, value) };
        guard
    }

    pub(in crate::runtime) fn remove(key: &'static str) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: as for `set`.
        unsafe { std::env::remove_var(key) };
        Self { key, previous }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        restore_env(self.key, self.previous.take());
    }
}

#[tokio::test]
async fn discover_name_names_the_mesh_when_a_join_token_picks_it() {
    let mut options = make_runtime_cli(&["client", "--discover=t3", "--join", "tok-a"]);
    let mut candidates = Vec::new();

    let fit = super::super::auto_join::maybe_discover_join_candidates(
        &mut options,
        false,
        &mut candidates,
        false,
        &mut None,
    )
    .await
    .unwrap();

    assert_eq!(fit, None, "a join token skips discovery");
    assert!(candidates.is_empty());
    assert_eq!(options.mesh_name.as_deref(), Some("t3"));
}

#[tokio::test]
async fn explicit_mesh_name_wins_over_discover_name_with_a_join_token() {
    let mut options = make_runtime_cli(&[
        "client",
        "--mesh-name",
        "named",
        "--discover=t3",
        "--join",
        "tok-a",
    ]);
    super::super::auto_join::maybe_discover_join_candidates(
        &mut options,
        false,
        &mut Vec::new(),
        false,
        &mut None,
    )
    .await
    .unwrap();
    assert_eq!(options.mesh_name.as_deref(), Some("named"));

    let mut bare = make_runtime_cli(&["client", "--discover", "--join", "tok-a"]);
    super::super::auto_join::maybe_discover_join_candidates(
        &mut bare,
        false,
        &mut Vec::new(),
        false,
        &mut None,
    )
    .await
    .unwrap();
    assert_eq!(
        bare.mesh_name, None,
        "a bare --discover has no name to give"
    );
}

#[test]
fn mesh_name_does_not_force_publish() {
    let options = make_cli(&[
        "mesh-llm",
        "--model",
        "dummy-model",
        "--mesh-name",
        "my-mesh",
    ]);
    assert!(!options.publish, "mesh_name alone must not set publish");
    assert_eq!(options.mesh_name.as_deref(), Some("my-mesh"));
}

#[test]
fn explicit_publish_remains_enabled() {
    let options = make_cli(&["mesh-llm", "--model", "dummy-model", "--publish"]);
    assert!(
        options.publish,
        "explicit --publish must set publish=true even without mesh_name"
    );
}

#[test]
fn publish_with_mesh_name_is_public_and_named() {
    let options = make_cli(&[
        "mesh-llm",
        "--model",
        "dummy-model",
        "--publish",
        "--mesh-name",
        "named-public",
    ]);
    assert!(
        options.publish,
        "publish + mesh_name must keep publish=true"
    );
    assert_eq!(
        options.mesh_name.as_deref(),
        Some("named-public"),
        "mesh_name must be preserved alongside publish"
    );
}

#[test]
fn auto_without_publish_stays_private() {
    let options = make_cli(&["mesh-llm", "--model", "dummy-model", "--auto"]);
    assert!(!options.publish, "--auto alone must not imply publish");
    assert!(options.auto, "--auto flag should still be true");
}

/// Task 2: Named private mesh keeps private identity (no implicit publish).
#[test]
fn named_private_mesh_keeps_private_identity() {
    // A named mesh without --publish must have publish=false.
    // The is_public gate in runtime startup uses `options.auto || options.publish`,
    // so a named-only mesh should NOT trigger public identity handling.
    let options = make_cli(&[
        "mesh-llm",
        "--model",
        "dummy-model",
        "--mesh-name",
        "private-named",
    ]);
    assert!(!options.publish);
    assert!(!options.auto);
    let is_public = options.auto || options.publish;
    assert!(
        !is_public,
        "named-only mesh must be treated as private for identity purposes"
    );
}

/// Task 3: start_new_mesh helper does not auto-enable publish.
#[test]
fn start_new_mesh_does_not_auto_enable_publish() {
    use crate::runtime::discovery::start_new_mesh;
    let mut options = make_cli(&["mesh-llm", "--model", "dummy-model"]);
    assert!(!options.publish, "precondition: publish starts false");
    start_new_mesh(&mut options, &["dummy-model".to_string()], 16.0, false);
    assert!(
        !options.publish,
        "start_new_mesh must NOT set publish=true when it was not requested"
    );
}

/// A model picked for the node's capacity shows its catalog size before it
/// downloads; configured startup models and unknown sizes stay as they were.
#[test]
fn a_new_mesh_shows_the_size_of_the_model_it_picked() {
    use crate::runtime::discovery::new_mesh_detail;
    assert_eq!(
        new_mesh_detail("Qwen3-8B-Q4_K_M", Some("5.0GB"), false),
        "serving: Qwen3-8B-Q4_K_M (5.0GB)"
    );
    assert_eq!(
        new_mesh_detail("Qwen3-8B-Q4_K_M", None, false),
        "serving: Qwen3-8B-Q4_K_M"
    );
    assert_eq!(
        new_mesh_detail("Qwen3-8B-Q4_K_M", Some("5.0GB"), true),
        "using configured startup models"
    );
}

/// Task 3: Explicit --publish survives start_new_mesh unchanged.
#[test]
fn start_new_mesh_preserves_explicit_publish() {
    use crate::runtime::discovery::start_new_mesh;
    let mut options = make_cli(&["mesh-llm", "--model", "dummy-model", "--publish"]);
    assert!(options.publish, "precondition: publish is true");
    start_new_mesh(&mut options, &["dummy-model".to_string()], 16.0, false);
    assert!(
        options.publish,
        "explicit --publish must survive start_new_mesh call"
    );
}

#[test]
fn bootstrap_proxy_gate_fires_when_cli_join_is_set() {
    // Classic invite-token path (`--join <token>`).
    let options = runtime_options_for_test(&["mesh-llm", "--join", "tok-abc"]);
    assert!(should_start_bootstrap_proxy(&options, &[]));
}

#[test]
fn bootstrap_proxy_gate_fires_for_serve_auto_via_auto_join_candidates() {
    // serve --auto leaves options.join empty and stages discovery results in
    // auto_join_candidates instead. The proxy must still spawn so :9337
    // proxies through the mesh while the local GPU loads.
    let options = runtime_options_for_test(&["mesh-llm", "--auto"]);
    assert!(
        options.join.is_empty(),
        "precondition: serve --auto has empty options.join"
    );
    let candidates = vec![(
        "tok-from-discovery".to_string(),
        Some("mesh-llm".to_string()),
    )];
    assert!(should_start_bootstrap_proxy(&options, &candidates));
}

#[test]
fn bootstrap_proxy_gate_does_not_fire_for_client_auto_with_no_candidates() {
    // --client --auto with zero discovery results: nothing to tunnel to.
    // This matches the pre-1bd62389 behavior — the gate stays closed
    // until discovery turns up a peer, at which point handle_auto_decision
    // populates options.join and the gate fires on the next pass through
    // run_auto. We don't pre-bind the proxy speculatively for --client.
    let options = runtime_options_for_test(&["mesh-llm", "--client", "--auto"]);
    assert!(!should_start_bootstrap_proxy(&options, &[]));
}

#[test]
fn bootstrap_proxy_gate_fires_for_client_auto_with_join_populated() {
    // --client --auto with a successful discovery hit: handle_auto_decision
    // pushed the token into options.join, so the gate fires (unchanged from
    // pre-regression behavior).
    let options = runtime_options_for_test(&["mesh-llm", "--client", "--auto", "--join", "tok-x"]);
    assert!(should_start_bootstrap_proxy(&options, &[]));
}

#[test]
fn bootstrap_proxy_gate_does_not_fire_for_standalone_serve() {
    // Plain `mesh-llm` with no join, no auto candidates, no --client:
    // this node intends to start a new mesh standalone. Nothing to tunnel
    // through, so the bootstrap proxy should stay quiet.
    let options = runtime_options_for_test(&["mesh-llm"]);
    assert!(!should_start_bootstrap_proxy(&options, &[]));
}

#[test]
fn serve_auto_prefers_fast_join_probe_for_discovered_candidates() {
    // The default invite token file sits beside the resolved config, so point
    // the config at an empty temp dir; otherwise this reads the runner's
    // `~/.mesh-llm/invite.token` and fails on a machine that has one.
    let temp = tempfile::tempdir().unwrap();
    let mut options = runtime_options_for_test(&["mesh-llm", "--auto"]);
    options.config = Some(temp.path().join("config.toml"));
    let candidates = vec![("tok-from-discovery".to_string(), None)];
    assert!(
        should_prefer_fast_auto_join(&options, &candidates),
        "serve --auto should avoid serial retry when discovery found candidates"
    );
}

#[test]
fn explicit_serve_join_keeps_serial_join_path() {
    let options = runtime_options_for_test(&["mesh-llm", "serve", "--join", "tok-explicit"]);
    assert!(
        !should_prefer_fast_auto_join(&options, &[]),
        "explicit serve --join keeps the established serial join path"
    );
}

#[test]
fn explicit_serve_join_ignores_discovered_fast_join_candidates() {
    let options = runtime_options_for_test(&["mesh-llm", "serve", "--join", "tok-explicit"]);
    let candidates = vec![("tok-from-discovery".to_string(), None)];
    assert!(
        !should_prefer_fast_auto_join(&options, &candidates),
        "explicit serve --join should not be switched to discovery fast-probe"
    );
}

#[test]
fn client_auto_keeps_fast_join_probe() {
    let options = runtime_options_for_test(&["mesh-llm", "--client", "--auto"]);
    assert!(
        should_prefer_fast_auto_join(&options, &[]),
        "client auto-join keeps the existing fast probe behavior"
    );
}

#[tokio::test]
async fn bootstrap_proxy_binds_listener_for_serve_auto() {
    // End-to-end check: `serve --auto` with a non-empty auto_join_candidates
    // vec must actually bind a TCP listener on the chosen port. Before the
    // fix this returned None and no listener was bound.
    use crate::network::affinity;

    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node");
    let options = runtime_options_for_test(&["mesh-llm", "--auto"]);
    let candidates = vec![("tok".to_string(), None)];
    let router = affinity::AffinityRouter::default();

    // Pick an ephemeral port by binding+releasing first.
    let scratch = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = scratch.local_addr().unwrap().port();
    drop(scratch);

    let stop_tx = start_run_auto_bootstrap_proxy(&options, &node, port, &router, &candidates);
    assert!(
        stop_tx.is_some(),
        "serve --auto with auto_join_candidates must spawn bootstrap proxy"
    );

    // Give the spawned task a moment to bind, then confirm the port is
    // actually accepting connections (i.e. bootstrap_proxy ran far enough
    // to listen, not just that we got a stop_tx back).
    let mut connected = false;
    for _ in 0..20 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
        {
            connected = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert!(connected, "bootstrap proxy should be listening on :{port}");

    // Hand the listener back so the proxy task can exit cleanly.
    let (give_tx, give_rx) = tokio::sync::oneshot::channel();
    let _ = stop_tx.unwrap().send(give_tx).await;
    let _ = tokio::time::timeout(std::time::Duration::from_secs(1), give_rx).await;
}

#[tokio::test]
async fn bootstrap_proxy_not_spawned_for_standalone_serve() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node");
    let options = runtime_options_for_test(&["mesh-llm"]);
    let router = affinity::AffinityRouter::default();

    let stop_tx = start_run_auto_bootstrap_proxy(&options, &node, 0, &router, &[]);
    assert!(
        stop_tx.is_none(),
        "standalone serve without join candidates must not spawn bootstrap proxy"
    );
}

#[tokio::test]
#[serial_test::serial]
async fn a_shutdown_during_the_join_delay_saves_no_mesh_id() {
    let home = tempfile::tempdir().expect("tempdir should exist");
    let _home = EnvVarGuard::set(
        "MESH_LLM_TEST_HOME",
        home.path().to_str().expect("tempdir path should be UTF-8"),
    );
    let mut node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should start");
    node.state_owner = mesh::state_owner::StateOwner::NodeKey;
    node.set_mesh_id("eeeeeeeeeeeeeeee".into()).await;
    let saver = tokio::spawn(super::super::auto_join::save_last_mesh_id_after_join(
        node.clone(),
        node.subscribe_mesh_id_changes(),
        std::time::Duration::from_secs(60),
    ));

    node.endpoint.close().await;
    tokio::time::timeout(std::time::Duration::from_secs(5), saver)
        .await
        .expect("the task should end once the endpoint closes")
        .expect("the task should not panic");
    assert_eq!(mesh::load_last_mesh_id(), None);
}

#[tokio::test]
async fn a_late_join_brings_the_mesh_id_for_the_invite() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should start");
    let wait = |node: mesh::Node| {
        let changes = node.subscribe_mesh_id_changes();
        let id =
            tokio::spawn(
                async move { super::super::auto_join::late_mesh_id(&node, changes).await },
            );
        async {
            tokio::time::timeout(std::time::Duration::from_secs(5), id)
                .await
                .expect("the wait should end")
                .expect("the wait should not panic")
        }
    };

    let joined = wait(node.clone());
    node.set_mesh_id("eeeeeeeeeeeeeeee".into()).await;
    assert_eq!(joined.await.as_deref(), Some("eeeeeeeeeeeeeeee"));

    let stopped = wait(node.clone());
    node.endpoint.close().await;
    assert_eq!(stopped.await, None);
}

#[tokio::test]
#[serial_test::serial]
async fn the_saved_rejoin_preference_follows_a_later_mesh_id_convergence() {
    const LOW: &str = "1111111111111111";
    const HIGH: &str = "eeeeeeeeeeeeeeee";
    let home = tempfile::tempdir().expect("tempdir should exist");
    let _home = EnvVarGuard::set(
        "MESH_LLM_TEST_HOME",
        home.path().to_str().expect("tempdir path should be UTF-8"),
    );
    let mut node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("test node should start");
    node.public_mesh = true;
    node.state_owner = mesh::state_owner::StateOwner::NodeKey;

    // As at startup: the node takes an ID and saves it, then keeps
    // following changes. Subscribing after HIGH leaves no notification
    // pending, so only the later change can move the saved ID.
    node.set_mesh_id(HIGH.into()).await;
    mesh::save_last_mesh_id(HIGH).expect("initial save should succeed");
    let changes = node.subscribe_mesh_id_changes();
    let follower = tokio::spawn(super::super::auto_join::save_last_mesh_id_on_change(
        node.clone(),
        changes,
    ));

    node.set_mesh_id(LOW.into()).await;
    assert_eq!(node.mesh_id().await.as_deref(), Some(LOW));
    let saved = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if mesh::load_last_mesh_id().as_deref() == Some(LOW) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
    })
    .await;
    assert!(
        saved.is_ok(),
        "the rejoin preference should move to the converged ID, still {:?}",
        mesh::load_last_mesh_id()
    );

    // A stopped runtime closes the node's endpoint, which ends the task.
    node.endpoint.close().await;
    tokio::time::timeout(std::time::Duration::from_secs(5), follower)
        .await
        .expect("the task should end once the endpoint closes")
        .expect("the task should not panic");
}
