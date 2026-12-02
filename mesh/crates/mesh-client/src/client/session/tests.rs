use super::*;
use crate::protocol::ALPN_V1;
use mesh_llm_protocol::{
    proto::node::{GossipFrame, NodeRole, PeerAnnouncement},
    protocol::{NODE_PROTOCOL_GENERATION, STREAM_GOSSIP, read_len_prefixed, write_len_prefixed},
};
use prost::Message;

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

async fn peer(hints: &[EndpointAddr]) -> Endpoint {
    let ep = endpoint().await;
    let entry = |addr: EndpointAddr| PeerAnnouncement {
        endpoint_id: addr.id.as_bytes().to_vec(),
        serialized_addr: serde_json::to_vec(&addr).unwrap(),
        mesh_id: Some("test-mesh".into()),
        role: NodeRole::Host.into(),
        http_port: Some(9337),
        ..Default::default()
    };
    let frame = GossipFrame {
        r#gen: NODE_PROTOCOL_GENERATION,
        sender_id: ep.id().as_bytes().to_vec(),
        peers: std::iter::once(ep.addr())
            .chain(hints.iter().cloned())
            .map(entry)
            .collect(),
        ..Default::default()
    }
    .encode_to_vec();
    let server = ep.clone();
    tokio::spawn(async move {
        while let Some(incoming) = server.accept().await {
            let frame = frame.clone();
            tokio::spawn(async move {
                let conn = incoming.await?;
                while let Ok((mut send, mut recv)) = conn.accept_bi().await {
                    let mut kind = [0];
                    recv.read_exact(&mut kind).await?;
                    ensure!(kind == [STREAM_GOSSIP]);
                    read_len_prefixed(&mut recv).await?;
                    write_len_prefixed(&mut send, &frame).await?;
                    send.finish()?;
                }
                Ok::<_, anyhow::Error>(())
            });
        }
    });
    ep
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
async fn alternate_seed_is_retained_after_the_first_seed_accepts() {
    let first = peer(&[]).await;
    let second = peer(&[]).await;
    let client = join(vec![first.addr(), second.addr()]).await;
    first.close().await;
    client.models().await.unwrap();
    assert!(
        client
            .directory
            .lock()
            .await
            .peers
            .contains_key(&second.id())
    );
    client.close().await;
    second.close().await;
}

#[tokio::test]
async fn validated_provider_survives_bootstrap_loss_and_an_optional_probe_deadline() {
    let silent = endpoint().await;
    let provider = peer(&[silent.addr()]).await;
    let seed = peer(&[provider.addr(), silent.addr()]).await;
    let client = join(vec![seed.addr()]).await;
    let mut directory = client.directory.lock().await;
    directory
        .refresh(&client.endpoint, Duration::from_secs(2))
        .await
        .unwrap();
    assert!(directory.peers.contains_key(&seed.id()));
    assert!(directory.peers.contains_key(&provider.id()));
    assert!(directory.refreshed.is_some());
    seed.close().await;
    directory.refreshed = None;
    directory
        .refresh(&client.endpoint, Duration::from_secs(2))
        .await
        .unwrap();
    assert!(directory.peers.contains_key(&provider.id()));
    assert!(!directory.peers.contains_key(&seed.id()));
    drop(directory);
    client.close().await;
    provider.close().await;
    silent.close().await;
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
    assert_eq!(catalog::wire_id(&announcement, requested), "instruct#small");
    announcement.served_model_identities[1].model_name = "instruct#small".into();
    assert_eq!(catalog::wire_id(&announcement, requested), "instruct#small");
    announcement.hosted_models_known = Some(true);
    assert_eq!(catalog::wire_id(&announcement, requested), requested);
    announcement.hosted_models = announcement.serving_models.clone();
    announcement.served_model_identities[0].model_name = "instruct".into();
    assert_eq!(catalog::wire_id(&announcement, requested), requested);
}
