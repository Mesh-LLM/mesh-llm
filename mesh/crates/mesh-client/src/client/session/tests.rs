use super::*;
use crate::protocol::{ALPN_V1, STREAM_TUNNEL_HTTP};
use anyhow::ensure;
use iroh::endpoint::RecvStream;
use mesh_llm_protocol::{
    proto::node::{GossipFrame, NodeRole, PeerAnnouncement},
    protocol::{NODE_PROTOCOL_GENERATION, STREAM_GOSSIP, read_len_prefixed, write_len_prefixed},
};
use prost::Message;
mod dispatch;
mod tunnel;

async fn endpoint() -> Endpoint {
    Endpoint::builder(iroh::endpoint::presets::Minimal)
        .alpns(vec![ALPN_V1.to_vec()])
        .relay_mode(iroh::RelayMode::Disabled)
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
        .unwrap()
        .bind()
        .await
        .unwrap()
}

pub(super) async fn peer(hints: &[EndpointAddr]) -> Endpoint {
    gossip_peer(hints, &[], None).await
}

async fn gossip_peer(
    hints: &[EndpointAddr],
    models: &[&str],
    reply_limit: Option<usize>,
) -> Endpoint {
    let ep = endpoint().await;
    serve_peer(&ep, gossip_frame(&ep, hints, models), reply_limit, None);
    ep
}

fn gossip_frame(ep: &Endpoint, hints: &[EndpointAddr], models: &[&str]) -> GossipFrame {
    let entry = |addr: EndpointAddr| PeerAnnouncement {
        endpoint_id: addr.id.as_bytes().to_vec(),
        serialized_addr: serde_json::to_vec(&addr).unwrap(),
        mesh_id: Some("test-mesh".into()),
        role: NodeRole::Host.into(),
        http_port: Some(9337),
        serving_models: models.iter().map(|s| (*s).to_owned()).collect(),
        ..Default::default()
    };
    GossipFrame {
        r#gen: NODE_PROTOCOL_GENERATION,
        sender_id: ep.id().as_bytes().to_vec(),
        peers: std::iter::once(ep.addr())
            .chain(hints.iter().cloned())
            .map(entry)
            .collect(),
        ..Default::default()
    }
}

fn serve_peer(
    ep: &Endpoint,
    frame: GossipFrame,
    reply_limit: Option<usize>,
    tunnels: Option<tunnel::Incoming>,
) {
    let frame = frame.encode_to_vec();
    let server = ep.clone();
    tokio::spawn(async move {
        while let Some(incoming) = server.accept().await {
            let frame = frame.clone();
            let tunnels = tunnels.clone();
            tokio::spawn(async move {
                let conn = incoming.await?;
                let mut remaining = reply_limit;
                while let Ok((mut send, mut recv)) = conn.accept_bi().await {
                    let mut kind = [0];
                    recv.read_exact(&mut kind).await?;
                    if kind == [STREAM_TUNNEL_HTTP] {
                        let Some(tunnels) = &tunnels else {
                            anyhow::bail!("unexpected tunnel")
                        };
                        tunnels
                            .send((send, recv))
                            .map_err(|_| anyhow!("tunnel receiver closed"))?;
                        continue;
                    }
                    ensure!(kind == [STREAM_GOSSIP]);
                    read_len_prefixed(&mut recv).await?;
                    if let Some(replies) = &mut remaining {
                        if *replies == 0 {
                            conn.closed().await;
                            break;
                        }
                        *replies -= 1;
                    }
                    write_len_prefixed(&mut send, &frame).await?;
                    send.finish()?;
                }
                Ok::<_, anyhow::Error>(())
            });
        }
    });
}

async fn join(addresses: Vec<EndpointAddr>) -> ClientSession {
    let session = ClientSession::start(&[]).await.unwrap();
    session
        .join(Invite {
            addresses,
            scope: Scope::default(),
        })
        .await
        .unwrap();
    session
}

#[tokio::test]
async fn gossip_rejects_a_sender_over_the_decode_budget() {
    let server = endpoint().await;
    let mut frame = gossip_frame(&server, &[], &["tiny"]);
    frame.peers[0].available_model_metadata = vec![Default::default(); 256];
    serve_peer(&server, frame, None, None);
    let client = endpoint().await;
    let result = observe(&client, server.addr(), None, &Scope::default(), 0).await;
    let error = result.err().expect("over-budget announcement was accepted");
    assert!(error.to_string().contains("too much memory"), "{error:#}");
}

#[tokio::test]
async fn start_keeps_a_reachable_invite_and_rejects_other_meshes() {
    use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
    let token = |addr: &EndpointAddr| URL_SAFE_NO_PAD.encode(serde_json::to_vec(addr).unwrap());
    let seed = gossip_peer(&[], &["online-model"], None).await;
    let offline = token(&EndpointAddr::new(iroh::SecretKey::generate().public()));
    let online = token(&seed.addr());
    for invites in [
        [offline.clone(), online.clone()],
        [online.clone(), offline.clone()],
    ] {
        let session = ClientSession::start(&invites).await.unwrap();
        assert!(
            session
                .get("online-model")
                .await
                .unwrap()
                .providers
                .iter()
                .any(|p| p.available)
        );
        session.close().await;
    }
    assert!(ClientSession::start(&[offline]).await.is_err());

    let foreign = endpoint().await;
    let mut frame = gossip_frame(&foreign, &[], &[]);
    frame.peers[0].mesh_id = Some("another-mesh".into());
    serve_peer(&foreign, frame, None, None);
    let error = ClientSession::start(&[online, token(&foreign.addr())])
        .await
        .err()
        .unwrap();
    assert!(error.to_string().contains("different mesh"));
    foreign.close().await;
    seed.close().await;
}

#[tokio::test]
async fn joining_again_keeps_the_existing_invite_relay_configuration() {
    let seed = peer(&[]).await;
    let relay: iroh::RelayUrl = "https://127.0.0.1:1".parse().unwrap();
    let addr = seed.addr().with_relay_url(relay.clone());
    let session = join(vec![addr.clone()]).await;
    let map = session.directory.lock().await.invite_relays.clone();
    let original = map.get(&relay).unwrap();
    session
        .join(Invite {
            addresses: vec![addr],
            scope: Scope::default(),
        })
        .await
        .unwrap();
    assert!(std::sync::Arc::ptr_eq(&original, &map.get(&relay).unwrap()));
    session.close().await;
    seed.close().await;
}

#[tokio::test]
async fn alternate_seed_is_retained_after_the_first_seed_accepts() {
    let first = peer(&[]).await;
    let second = peer(&[]).await;
    let client = join(vec![first.addr(), second.addr()]).await;
    client.models().await.unwrap();
    {
        let directory = client.directory.lock().await;
        assert!(directory.peers.contains_key(&first.id()));
        assert!(directory.peers.contains_key(&second.id()));
    }
    first.close().await;
    // Exercise the cache hit path immediately after observing a closed link.
    {
        let mut d = client.directory.lock().await;
        d.peers[&first.id()].link.connection.closed().await;
        d.refreshed = Some(Instant::now());
    }
    client.models().await.unwrap();
    {
        let directory = client.directory.lock().await;
        assert!(!directory.peers.contains_key(&first.id()));
        assert!(directory.peers.contains_key(&second.id()));
        assert!(directory.retry_after.contains_key(&first.id()));
    }
    client.close().await;
    second.close().await;
}

#[tokio::test]
async fn a_missing_seed_is_retried_after_backoff_while_another_seed_is_live() {
    let first = gossip_peer(&[], &["live-model"], None).await;
    let late = endpoint().await;
    let session = join(vec![first.addr(), late.addr()]).await;
    let mut directory = session.directory.lock().await;
    directory
        .refresh(&session.endpoint, DISCOVERY_TIMEOUT)
        .await
        .unwrap();
    let retry_at = directory.retry_after[&late.id()];
    serve_peer(&late, gossip_frame(&late, &[], &["late-model"]), None, None);
    directory.refreshed = None;
    directory
        .refresh(&session.endpoint, DISCOVERY_TIMEOUT)
        .await
        .unwrap();
    assert_eq!(directory.retry_after.get(&late.id()), Some(&retry_at));
    assert!(!directory.peers.contains_key(&late.id()));

    directory.retry_after.insert(late.id(), Instant::now());
    directory.refreshed = None;
    drop(directory);
    assert!(session.get("late-model").await.is_ok());
    session.close().await;
    first.close().await;
    late.close().await;
}

#[tokio::test]
async fn recovery_discovers_a_slow_provider_through_a_nonserving_seed() {
    let provider = endpoint().await;
    let seed = peer(&[provider.addr()]).await;
    let client = join(vec![seed.addr()]).await;

    let (model, ()) = tokio::join!(client.get("slow-model"), async {
        tokio::time::sleep(Duration::from_secs(4)).await;
        serve_peer(
            &provider,
            gossip_frame(&provider, &[], &["slow-model"]),
            None,
            None,
        );
    });
    assert!(model.unwrap().providers.iter().any(|p| p.available));
    client.close().await;
    seed.close().await;
    provider.close().await;
}

#[tokio::test]
async fn recovery_retries_a_trusted_seed_immediately_after_an_outage() {
    let first = peer(&[]).await;
    let alternate = endpoint().await;
    let client = join(vec![first.addr(), alternate.addr()]).await;
    first.close().await;
    {
        let mut directory = client.directory.lock().await;
        directory.peers[&first.id()].link.connection.closed().await;
        assert!(
            directory
                .refresh(&client.endpoint, Duration::from_millis(200))
                .await
                .is_err()
        );
    }

    serve_peer(
        &alternate,
        gossip_frame(&alternate, &[], &["recovered-model"]),
        None,
        None,
    );
    let model = client.get("recovered-model").await.unwrap();
    assert!(model.providers.iter().any(|p| p.available));
    client.close().await;
    alternate.close().await;
}

#[tokio::test]
async fn validated_provider_survives_bootstrap_loss_and_an_optional_probe_deadline() {
    let silent = gossip_peer(&[], &[], Some(0)).await;
    let provider = gossip_peer(&[silent.addr()], &["live-model"], None).await;
    let seed = peer(&[provider.addr(), silent.addr()]).await;
    let client = join(vec![seed.addr()]).await;
    let mut directory = client.directory.lock().await;
    tokio::time::timeout(
        Duration::from_secs(8),
        directory.refresh(&client.endpoint, DISCOVERY_TIMEOUT),
    )
    .await
    .expect("optional gossip cannot hold refresh until its 15-second peer timeout")
    .unwrap();
    assert!(directory.peers.contains_key(&seed.id()));
    assert!(directory.peers.contains_key(&provider.id()));
    let retry = directory.retry_after[&silent.id()];
    // A second discovery pass does not redial the same silent hint during its cooldown.
    directory.refreshed = None;
    directory
        .refresh(&client.endpoint, Duration::from_secs(2))
        .await
        .unwrap();
    assert_eq!(directory.retry_after.get(&silent.id()), Some(&retry));
    assert!(directory.refreshed.is_some());
    seed.close().await;
    directory.refreshed = None;
    tokio::time::timeout(
        Duration::from_secs(8),
        directory.refresh(&client.endpoint, Duration::from_secs(2)),
    )
    .await
    .expect("optional gossip cannot hold refresh until its 15-second peer timeout")
    .unwrap();
    assert!(directory.peers.contains_key(&provider.id()));
    assert!(!directory.peers.contains_key(&seed.id()));
    drop(directory);
    client.close().await;
    provider.close().await;
    silent.close().await;
}

#[tokio::test]
async fn a_slow_link_can_renew_its_models_after_another_provider_answers() {
    let fast = gossip_peer(&[], &["other"], None).await;
    let slow = endpoint().await;
    let client = join(vec![fast.addr()]).await;
    let serve = async {
        let connection = slow.accept().await.unwrap().await.unwrap();
        for model in ["old", "new"] {
            let (mut send, mut recv) = connection.accept_bi().await.unwrap();
            let mut kind = [0];
            recv.read_exact(&mut kind).await.unwrap();
            assert_eq!(kind, [STREAM_GOSSIP]);
            read_len_prefixed(&mut recv).await.unwrap();
            if model == "new" {
                tokio::time::sleep(Duration::from_secs(4)).await;
            }
            let frame = gossip_frame(&slow, &[], &[model]);
            write_len_prefixed(&mut send, &frame.encode_to_vec())
                .await
                .unwrap();
            send.finish().unwrap();
        }
        connection
    };
    let refresh = async {
        client
            .join(Invite {
                addresses: vec![slow.addr()],
                scope: Scope::default(),
            })
            .await
            .unwrap();
        assert!(client.get("new").await.unwrap().providers[0].available);
        assert!(client.get("old").await.is_err());
    };
    tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(serve, refresh)
    })
    .await
    .unwrap();
    client.close().await;
}

#[tokio::test]
async fn unfinished_probe_retains_a_live_provider_without_a_cooldown() {
    let slow = gossip_peer(&[], &["rare"], Some(1)).await;
    let fast = gossip_peer(&[], &["other"], None).await;
    let client = join(vec![slow.addr()]).await;
    client
        .join(Invite {
            addresses: vec![fast.addr()],
            scope: Scope::default(),
        })
        .await
        .unwrap();
    let mut directory = client.directory.lock().await;
    directory
        .refresh(&client.endpoint, Duration::from_secs(1))
        .await
        .unwrap();
    assert!(directory.peers.contains_key(&fast.id()));
    assert!(directory.peers.contains_key(&slow.id()));
    assert!(!directory.retry_after.contains_key(&slow.id()));
    drop(directory);
    assert!(client.get("rare").await.unwrap().providers[0].available);
    // A silent connection cannot keep advertising a stale model indefinitely.
    let mut directory = client.directory.lock().await;
    Arc::get_mut(directory.peers.get_mut(&slow.id()).unwrap())
        .unwrap()
        .observed_at -= Duration::from_secs(60);
    directory
        .refresh(&client.endpoint, Duration::from_secs(1))
        .await
        .unwrap();
    assert!(!directory.peers.contains_key(&slow.id()));
    drop(directory);
    client.close().await;
}

#[tokio::test]
async fn silent_established_link_leaves_time_to_dial_an_alternate_seed() {
    let silent = gossip_peer(&[], &[], Some(1)).await;
    let alternate = peer(&[]).await;
    let client = join(vec![silent.addr(), alternate.addr()]).await;
    let mut directory = client.directory.lock().await;
    directory
        .refresh(&client.endpoint, Duration::from_secs(3))
        .await
        .unwrap();
    assert!(directory.peers.contains_key(&alternate.id()));
    drop(directory);
    client.close().await;
    silent.close().await;
    alternate.close().await;
}

#[tokio::test]
async fn reachable_nonserving_peer_does_not_hide_an_alternate_seed() {
    let observer = peer(&[]).await;
    let seed = peer(&[observer.addr()]).await;
    let alternate = gossip_peer(&[], &["alternate-model"], None).await;
    let client = join(vec![seed.addr(), alternate.addr()]).await;
    let mut directory = client.directory.lock().await;
    directory
        .refresh(&client.endpoint, Duration::from_secs(3))
        .await
        .unwrap();
    assert!(directory.peers.contains_key(&observer.id()));
    seed.close().await;
    directory.refreshed = None;
    directory
        .refresh(&client.endpoint, Duration::from_secs(3))
        .await
        .unwrap();
    assert!(directory.peers.contains_key(&observer.id()));
    let models = catalog::snapshot("client", directory.peers.values());
    assert!(
        models
            .iter()
            .any(|m| m.id == "alternate-model" && m.providers.iter().any(|p| p.available))
    );
    drop(directory);
    client.close().await;
    observer.close().await;
    alternate.close().await;
}

#[test]
fn responses_query_needs_a_provider_that_supports_responses() {
    use mesh_llm_types::models::discovery::catalog::insert_automatic_directive;
    let mut models = BTreeMap::new();
    insert_automatic_directive(&mut models, "test");
    let mut provider = models.into_values().next().unwrap().providers.remove(0);
    provider.operations = vec!["chat".into()];
    assert!(!supports_path(&provider, "/v1/responses?trace=1"));
    provider.operations.push("responses".into());
    assert!(supports_path(&provider, "/v1/responses?trace=1"));
    provider.workload_class = None;
    provider.operations.clear();
    assert!(supports_path(&provider, "/v1/chat/completions"));
    assert!(!supports_path(&provider, "/v1/embeddings"));
    assert!(!supports_path(&provider, "/v1/rerank"));
}

#[test]
fn selected_artifact_routes_to_the_providers_own_runtime_name() {
    use mesh_llm_protocol::proto::node::{ModelSourceKind, ServedModelIdentity};
    let identity = |model: &str, file: &str| ServedModelIdentity {
        model_name: model.into(),
        repository: Some("org/model".into()),
        artifact: Some(file.into()),
        source_kind: ModelSourceKind::HuggingFace.into(),
        ..Default::default()
    };
    let mut announcement = PeerAnnouncement {
        serving_models: vec!["base#small".into(), "instruct#small".into()],
        served_model_identities: vec![
            identity("base", "base-Q4.gguf"),
            identity("instruct", "instruct-Q4.gguf"),
        ],
        ..Default::default()
    };
    let requested = "org/model:instruct-Q4.gguf#small";
    let wire_id = |ann: &PeerAnnouncement| {
        catalog::wire_id(
            ann,
            &catalog::advertised_descriptors(ann).unwrap(),
            requested,
            |p| supports_path(p, "/v1/responses"),
        )
    };
    assert_eq!(wire_id(&announcement), "instruct#small");
    announcement.served_model_identities[1].model_name = "instruct#small".into();
    assert_eq!(wire_id(&announcement), "instruct#small");
    announcement.hosted_models_known = Some(true);
    assert_eq!(wire_id(&announcement), requested);
    announcement.hosted_models = announcement.serving_models.clone();
    announcement.served_model_identities[0].model_name = "instruct".into();
    assert_eq!(wire_id(&announcement), requested);
}

#[tokio::test]
async fn rejected_last_provider_is_evicted_even_when_its_connection_stays_open() {
    for background in [false, true] {
        let server = endpoint().await;
        let serve = async {
            let connection = server.accept().await.unwrap().await.unwrap();
            // Admit the provider, then reject both its linked probe and seed retry.
            for mesh in ["test-mesh", "other-mesh", "other-mesh"] {
                let (mut send, mut recv) = connection.accept_bi().await.unwrap();
                let mut kind = [0];
                recv.read_exact(&mut kind).await.unwrap();
                assert_eq!(kind, [STREAM_GOSSIP]);
                read_len_prefixed(&mut recv).await.unwrap();
                let mut frame = gossip_frame(&server, &[], &["tiny"]);
                frame.peers[0].mesh_id = Some(mesh.into());
                write_len_prefixed(&mut send, &frame.encode_to_vec())
                    .await
                    .unwrap();
                send.finish().unwrap();
            }
            connection
        };
        let refresh = async {
            let client = join(vec![server.addr()]).await;
            let link = client.directory.lock().await.link(server.id()).unwrap();
            let request = super::dispatch::Request::new(
                "/v1/chat/completions",
                r#"{"model":"tiny","messages":[]}"#,
                false,
            )
            .unwrap();
            if background {
                assert!(!client.replicas(&request).await.unwrap().is_empty());
                // The background task acquires the writer before it is spawned.
                drop(client.writer.lock().await);
            } else {
                let error = client.get("tiny").await.unwrap_err();
                assert!(error.to_string().contains("different mesh"), "{error:#}");
            }
            let directory = client.directory.lock().await;
            assert!(link.connection.close_reason().is_none());
            assert!(
                request
                    .replicas(client.endpoint.id(), &directory, true)
                    .is_empty()
            );
            assert!(directory.refreshed.is_none());
            assert!(directory.seeds.contains_key(&server.id()));
            drop(directory);
            client.close().await;
        };
        tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(serve, refresh)
        })
        .await
        .unwrap();
    }
}
