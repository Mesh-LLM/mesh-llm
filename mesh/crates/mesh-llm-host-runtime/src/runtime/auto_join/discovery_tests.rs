use super::*;
use crate::runtime::tests::auto_join::EnvVarGuard;
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use nostr_sdk::prelude::*;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

async fn relay(events: Vec<Event>, eose: bool) -> (String, tokio::task::JoinHandle<()>) {
    relay_after_outage(0, events, eose).await
}

/// A relay that drops its first `dropped` connections before it answers one.
async fn relay_after_outage(
    dropped: usize,
    events: Vec<Event>,
    eose: bool,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        for _ in 0..dropped {
            drop(listener.accept().await.unwrap());
        }
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        let Some(Ok(Message::Text(text))) = socket.next().await else {
            panic!("expected subscription request");
        };
        let ClientMessage::Req {
            subscription_id, ..
        } = ClientMessage::from_json(text.as_str()).unwrap()
        else {
            panic!("expected REQ");
        };
        let id = subscription_id.into_owned();
        for event in events {
            socket
                .send(Message::text(
                    RelayMessage::event(id.clone(), event).as_json(),
                ))
                .await
                .unwrap();
        }
        if eose {
            socket
                .send(Message::text(RelayMessage::eose(id).as_json()))
                .await
                .unwrap();
        }
    });
    (url, server)
}

fn listing(name: &str) -> Event {
    listing_of("test-mesh", name, invite_token(7))
}

fn invite_token(node: u8) -> String {
    let endpoint = iroh::EndpointAddr::new(iroh::SecretKey::from_bytes(&[node; 32]).public());
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(serde_json::to_vec(&endpoint).unwrap())
}

fn listing_of(mesh_id: &str, name: &str, invite_token: String) -> Event {
    let listing = nostr::MeshListing {
        invite_token,
        serving: vec!["test-model".into()],
        wanted: vec![],
        on_disk: vec![],
        total_vram_bytes: 0,
        node_count: 1,
        client_count: 0,
        max_clients: 0,
        name: Some(name.into()),
        region: None,
        mesh_id: Some(mesh_id.into()),
        publisher_serves: Some(true),
    };
    EventBuilder::new(
        Kind::Custom(31990),
        serde_json::to_string(&listing).unwrap(),
    )
    .tag(Tag::parse(["k", "mesh-llm"]).unwrap())
    .finalize(&Keys::generate())
    .unwrap()
}

/// Clears the join tokens of the environment, which would skip discovery.
struct NoJoinTokenEnv(Vec<(&'static str, Option<std::ffi::OsString>)>);

impl NoJoinTokenEnv {
    fn new() -> Self {
        use crate::runtime::join_sources::{MESH_LLM_JOIN_ENV, MESH_LLM_JOIN_FILE_ENV};
        let previous = [MESH_LLM_JOIN_ENV, MESH_LLM_JOIN_FILE_ENV]
            .map(|key| (key, std::env::var_os(key)))
            .to_vec();
        for (key, _) in &previous {
            // SAFETY: only `serial` tests use this guard, and `Drop` restores
            // the values before the next one starts.
            unsafe { std::env::remove_var(key) };
        }
        Self(previous)
    }
}

impl Drop for NoJoinTokenEnv {
    fn drop(&mut self) {
        for (key, value) in self.0.drain(..) {
            if let Some(value) = value {
                // SAFETY: see `new`.
                unsafe { std::env::set_var(key, value) };
            }
        }
    }
}

fn options(relay: String, client: bool) -> RuntimeOptions {
    RuntimeOptions {
        auto: true,
        client,
        nostr_relay: vec![relay],
        use_default_join_token_file: false,
        ..RuntimeOptions::default()
    }
}

#[tokio::test]
#[serial_test::serial]
async fn offline_discovery_refuses_serving_but_preserves_client_startup() {
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    // Nothing listens on port 1, unlike a freed port another socket can take.
    let url = "ws://127.0.0.1:1".to_string();
    for client in [false, true] {
        let mut options = options(url.clone(), client);
        let mut candidates = Vec::new();
        let result =
            discover_nostr_join_candidates(&mut options, true, &mut candidates, 0.0, None).await;
        if client {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("no relay answered"), "{error}");
        }
        assert!(options.nostr_discovery);
        assert!(options.join.is_empty());
        assert!(options.model.is_empty());
        assert!(candidates.is_empty());
    }
}

/// A serving node started before its network is up keeps asking, then finds
/// the mesh. It neither exits nor starts a mesh of its own.
#[tokio::test]
#[serial_test::serial]
async fn serving_node_started_offline_finds_its_mesh_once_a_relay_answers() {
    let _tokens = NoJoinTokenEnv::new();
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    let (url, server) = relay_after_outage(2, vec![listing("mesh-llm")], true).await;
    let mut options = options(url, false);
    let mut candidates = Vec::new();
    let discovery = discover_join_candidates_once_online(
        &mut options,
        true,
        &mut candidates,
        false,
        false,
        Duration::ZERO,
        std::future::pending(),
    )
    .await
    .unwrap();
    server.await.unwrap();
    assert!(matches!(discovery, ControlFlow::Continue(Some(_))));
    assert_eq!(candidates.len(), 1);
    assert!(options.model.is_empty());
}

/// A private node can start on the same key while a public one waits for its
/// network. The public one must not go on with that node's identity.
#[tokio::test]
#[serial_test::serial]
async fn a_node_that_waited_for_a_relay_starts_with_a_public_identity() {
    let _tokens = NoJoinTokenEnv::new();
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    for private_start_meanwhile in [false, true] {
        let home = tempfile::tempdir().unwrap();
        let _env = [
            EnvVarGuard::set("MESH_LLM_TEST_HOME", home.path().to_str().unwrap()),
            EnvVarGuard::remove("MESH_LLM_NODE_KEY_PATH"),
            EnvVarGuard::remove("MESH_LLM_EPHEMERAL_KEY"),
        ];
        let state = home.path().join(".mesh-llm");
        let (url, server) = relay_after_outage(2, vec![listing("mesh-llm")], true).await;
        let mut options = options(url, false);
        handle_public_identity_transition(&options).unwrap();
        std::fs::write(state.join("key"), "public").unwrap();

        let meanwhile = async {
            if private_start_meanwhile {
                handle_public_identity_transition(&RuntimeOptions::default()).unwrap();
                std::fs::write(state.join("key"), "private").unwrap();
            }
            std::future::pending().await
        };
        let discovery = discover_join_candidates_once_online(
            &mut options,
            true,
            &mut Vec::new(),
            false,
            false,
            Duration::ZERO,
            meanwhile,
        )
        .await
        .unwrap();
        server.await.unwrap();

        assert!(discovery.is_continue());
        let read = |name| std::fs::read_to_string(state.join(name)).ok();
        assert_eq!(read("was-public").as_deref(), Some("1"));
        let kept = (!private_start_meanwhile).then_some("public");
        assert_eq!(read("key").as_deref(), kept);
    }
}

#[tokio::test]
#[serial_test::serial]
async fn waiting_for_a_relay_ends_with_a_stop_and_never_holds_an_embedded_node() {
    let _tokens = NoJoinTokenEnv::new();
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    let mut options = options("ws://127.0.0.1:1".to_string(), false);
    let mut candidates = Vec::new();
    let hour = Duration::from_secs(3600);

    let stopped = discover_join_candidates_once_online(
        &mut options,
        true,
        &mut candidates,
        false,
        false,
        hour,
        std::future::ready(()),
    )
    .await
    .unwrap();
    assert!(stopped.is_break());

    let (_stop, receiver) = tokio::sync::watch::channel(false);
    let error = crate::sdk::embedded_shutdown::SHUTDOWN
        .scope(
            receiver,
            discover_join_candidates_once_online(
                &mut options,
                true,
                &mut candidates,
                false,
                false,
                hour,
                std::future::pending(),
            ),
        )
        .await
        .unwrap_err();
    assert!(error.is::<NoRelayAnswered>(), "{error:#}");
}

#[test]
fn a_node_that_waits_for_its_network_says_how_to_use_its_own_model() {
    let mut options = options("ws://127.0.0.1:1".to_string(), false);
    let message = |options: &RuntimeOptions, serves_alone| {
        waiting_for_network_message(options, serves_alone, OFFLINE_DISCOVERY_RETRY)
    };
    let identity = ". The node then gets a new identity";
    assert!(!message(&options, false).contains("your model"));
    assert!(message(&options, true).contains("is downloaded and fits on this computer"));
    assert!(message(&options, true).ends_with(&format!("start without --auto{identity}")));

    options.discover = Some("home".into());
    let both = format!("start without --auto and --discover{identity}");
    assert!(message(&options, true).ends_with(&both));

    options.auto = false;
    assert!(message(&options, true).ends_with(&format!("start without --discover{identity}")));

    options.publish = true;
    assert!(message(&options, true).ends_with("start without --discover"));
}

/// The hardware survey runs external tools: a night offline must not repeat it
/// at every round.
#[tokio::test]
#[serial_test::serial]
async fn rounds_without_a_relay_measure_the_hardware_once() {
    let _tokens = NoJoinTokenEnv::new();
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    let mut options = options("ws://127.0.0.1:1".to_string(), false);
    let mut local_fit_gb = None;
    let mut measured = Vec::new();
    // A second survey would see the changed limit.
    for max_vram in [1.0, 0.5] {
        options.max_vram = Some(max_vram);
        let error = maybe_discover_join_candidates(
            &mut options,
            true,
            &mut Vec::new(),
            false,
            &mut local_fit_gb,
        )
        .await
        .unwrap_err();
        assert!(error.is::<NoRelayAnswered>(), "{error:#}");
        measured.push(local_fit_gb.expect("a round measures when nothing did yet"));
    }
    assert_eq!(measured[0], measured[1]);
}

/// A relay that accepts and then stays silent holds a round until its deadline.
/// A stop does not wait for it.
#[tokio::test]
#[serial_test::serial]
async fn a_stop_ends_a_round_that_a_silent_relay_holds() {
    let _tokens = NoJoinTokenEnv::new();
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let connection = listener.accept().await.unwrap();
        stop.send(tokio::time::Instant::now()).unwrap();
        std::future::pending::<()>().await;
        drop(connection);
    });
    let mut options = options(url, false);
    let mut candidates = Vec::new();
    let mut asked = None;
    let discovery = discover_join_candidates_once_online(
        &mut options,
        true,
        &mut candidates,
        false,
        false,
        Duration::from_secs(3600),
        async { asked = Some(stopped.await.unwrap()) },
    )
    .await
    .unwrap();
    server.abort();
    assert!(discovery.is_break());
    let waited = asked.unwrap().elapsed();
    assert!(waited < Duration::from_secs(2), "stopped after {waited:?}");
}

#[tokio::test]
#[serial_test::serial]
async fn completed_empty_discovery_allows_serving_and_client_startup() {
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    for client in [false, true] {
        let (url, server) = relay(vec![], true).await;
        let mut options = options(url, client);
        let mut candidates = Vec::new();
        discover_nostr_join_candidates(&mut options, true, &mut candidates, 0.0, None)
            .await
            .unwrap();
        server.await.unwrap();
        assert!(options.nostr_discovery);
        assert!(candidates.is_empty());
    }
}

#[tokio::test]
#[serial_test::serial]
async fn incomplete_or_truncated_ineligible_results_cannot_start_a_serving_mesh() {
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    for (count, eose) in [(1, false), (100, true)] {
        for client in [false, true] {
            let (url, server) = relay((0..count).map(|_| listing("other")).collect(), eose).await;
            let mut options = options(url, client);
            let mut candidates = Vec::new();
            let result =
                discover_nostr_join_candidates(&mut options, true, &mut candidates, 0.0, None)
                    .await;
            if client {
                result.unwrap();
            } else {
                let error = result.unwrap_err();
                assert!(error.to_string().contains("incomplete"), "{error}");
            }
            server.await.unwrap();
            assert!(options.join.is_empty());
            assert!(options.model.is_empty());
            assert!(candidates.is_empty());
        }
    }
}

#[tokio::test]
#[serial_test::serial]
async fn partial_eligible_results_remain_joinable_for_serving_and_clients() {
    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    for client in [false, true] {
        let (url, server) = relay(vec![listing("mesh-llm")], false).await;
        let mut options = options(url, client);
        let mut candidates = Vec::new();
        discover_nostr_join_candidates(&mut options, true, &mut candidates, 0.0, None)
            .await
            .unwrap();
        server.await.unwrap();
        if client {
            assert_eq!(options.join.len(), 1);
        } else {
            assert_eq!(candidates.len(), 1);
        }
        assert!(options.model.is_empty());
    }
}

/// A client and a `serve` node on one account each go back to their own mesh.
#[tokio::test]
#[serial_test::serial]
async fn a_client_and_a_saved_node_each_prefer_the_mesh_they_last_used() {
    let home = tempfile::tempdir().unwrap();
    let _env = [
        EnvVarGuard::set("MESH_LLM_TEST_HOME", home.path().to_str().unwrap()),
        EnvVarGuard::remove("MESH_LLM_NODE_KEY_PATH"),
        EnvVarGuard::remove("MESH_LLM_EPHEMERAL_KEY"),
    ];
    let state = home.path().join(".mesh-llm");
    std::fs::create_dir_all(&state).unwrap();
    for (last_node_mesh, last_client_mesh) in [("mesh-1", "mesh-2"), ("mesh-2", "mesh-1")] {
        std::fs::write(state.join("last-mesh"), last_node_mesh).unwrap();
        std::fs::write(state.join("client-last-mesh"), last_client_mesh).unwrap();
        for (client, preferred) in [(false, last_node_mesh), (true, last_client_mesh)] {
            let tokens = [("mesh-1", invite_token(1)), ("mesh-2", invite_token(2))];
            let listings = tokens
                .iter()
                .map(|(id, token)| listing_of(id, "mesh-llm", token.clone()));
            let (url, server) = relay(listings.collect(), true).await;
            let mut options = options(url, client);
            let mut candidates = Vec::new();
            discover_nostr_join_candidates(&mut options, true, &mut candidates, 0.0, None)
                .await
                .unwrap();
            server.await.unwrap();
            let first = if client {
                &options.join[0]
            } else {
                &candidates[0].0
            };
            let (joined, _) = tokens.iter().find(|(_, token)| token == first).unwrap();
            assert_eq!(*joined, preferred, "client: {client}");
        }
    }
}
