//! Discover providers from authenticated gossip. A relayed address is only a dial hint.

use super::admission::{Scope, signed_hint};
use anyhow::{Context, Result, ensure};
use iroh::{
    Endpoint, EndpointAddr, EndpointId, SecretKey,
    endpoint::{Connection, RecvStream},
};
use mesh_llm_membership::requirements::current_time_unix_ms;
use mesh_llm_protocol::decode_limit::decode_gossip;
use mesh_llm_protocol::proto::node::{self, GossipFrame, PeerAnnouncement};
use mesh_llm_protocol::protocol::{
    NODE_PROTOCOL_GENERATION, STREAM_GOSSIP, ValidateControlFrame, read_len_prefixed,
    write_len_prefixed,
};
use mesh_llm_types::mesh::ServedModelDescriptor;
use prost::Message;
use std::{sync::Arc, time::Duration};

const PEER_TIMEOUT: Duration = Duration::from_secs(15);

pub(super) struct Observation {
    pub observed_at: tokio::time::Instant,
    pub announcement: PeerAnnouncement,
    pub descriptors: Vec<ServedModelDescriptor>,
    pub link: Arc<PeerLink>,
}

/// Answer a peer's periodic gossip on an established session without opening an
/// inbound listener or exposing inference, configuration or other host services.
pub(super) struct PeerLink {
    pub connection: Connection,
    responder: tokio::task::JoinHandle<()>,
}

impl Drop for PeerLink {
    fn drop(&mut self) {
        self.responder.abort();
    }
}

pub(super) async fn observe(
    endpoint: &Endpoint,
    addr: EndpointAddr,
    previous: Option<Arc<PeerLink>>,
    scope: &Scope,
    hint_offset: usize,
) -> Result<(Observation, Vec<EndpointAddr>)> {
    tokio::time::timeout(PEER_TIMEOUT, async {
        let previous = previous.filter(|p| p.connection.close_reason().is_none());
        let connection = match &previous {
            Some(peer) => peer.connection.clone(),
            None => endpoint.connect(addr, crate::protocol::ALPN_V1).await?,
        };
        let (mut send, mut recv) = connection.open_bi().await?;
        send.write_all(&[STREAM_GOSSIP]).await?;
        write_len_prefixed(&mut send, &self_frame(endpoint.secret_key(), scope)?).await?;
        send.finish()?;
        let remote = connection.remote_id();
        let mut frame = read_gossip(&mut recv, remote).await?;
        let (announcement, descriptors) = take_sender(&mut frame, remote, scope)?;
        let hints = peer_hints(frame, scope, hint_offset);
        let link = previous.unwrap_or_else(|| {
            let mut scope = scope.clone();
            scope.mesh_id.clone_from(&announcement.mesh_id);
            let responder = tokio::spawn(respond(
                connection.clone(),
                endpoint.secret_key().clone(),
                scope,
            ));
            Arc::new(PeerLink {
                connection,
                responder,
            })
        });
        Ok((
            Observation {
                observed_at: tokio::time::Instant::now(),
                link,
                announcement,
                descriptors,
            },
            hints,
        ))
    })
    .await
    .context("timed out waiting for mesh gossip")?
}

async fn read_gossip(recv: &mut RecvStream, remote: EndpointId) -> Result<GossipFrame> {
    let bytes = read_len_prefixed(recv).await?;
    decode_gossip(remote.as_bytes(), &bytes)
}

fn self_frame(key: &SecretKey, scope: &Scope) -> Result<Vec<u8>> {
    let entry = scope.announce(key)?;
    Ok(GossipFrame {
        r#gen: NODE_PROTOCOL_GENERATION,
        sender_id: entry.endpoint_id.clone(),
        peers: vec![entry],
        ..Default::default()
    }
    .encode_to_vec())
}

fn take_sender(
    frame: &mut GossipFrame,
    remote: EndpointId,
    scope: &Scope,
) -> Result<(PeerAnnouncement, Vec<ServedModelDescriptor>)> {
    frame.validate_frame()?;
    ensure!(
        frame.sender_id == remote.as_bytes(),
        "gossip sender does not match the connection"
    );
    let index = frame
        .peers
        .iter()
        .position(|p| p.endpoint_id == remote.as_bytes())
        .context("missing direct peer announcement")?;
    let mut entry = frame.peers.swap_remove(index);
    ensure!(
        !frame
            .peers
            .iter()
            .any(|p| p.endpoint_id == remote.as_bytes()),
        "ambiguous peer announcement"
    );
    scope.validate(remote, &entry)?;
    use mesh_llm_membership::model_descriptors::{
        MAX_REMOTE_MODEL_LIST_LEN, can_name_a_model, cap_remote_model_names, remote_model_source,
    };
    // Reject excessive structured claims as a unit: truncating requirements could open a gated route.
    ensure!(
        [
            entry.served_model_descriptors.len(),
            entry.served_model_identities.len(),
            entry.served_model_runtime.len(),
            entry.legacy_lightning_offers.len()
        ]
        .into_iter()
        .all(|count| count <= MAX_REMOTE_MODEL_LIST_LEN),
        "peer advertised too many model records"
    );
    if remote_model_source(&entry).is_none() {
        entry.model_source = None;
    }
    entry
        .served_model_runtime
        .retain(|runtime| can_name_a_model(&runtime.model_name));
    // A legacy peer may omit the flag. If filtering empties a supplied list,
    // it is still authoritative: do not fall back to all serving models.
    entry
        .hosted_models_known
        .get_or_insert(!entry.hosted_models.is_empty());
    entry.hosted_models = cap_remote_model_names(&entry.hosted_models);
    entry.serving_models = cap_remote_model_names(&entry.serving_models);
    let descriptors = super::catalog::advertised_descriptors(&entry)
        .context("invalid model descriptors or legacy gates in peer announcement")?;
    // Catalog and routing retain the validated local descriptors for this observation.
    entry.served_model_descriptors.clear();
    entry.served_model_identities.clear();
    entry.legacy_lightning_offers.clear();
    Ok((entry, descriptors))
}

pub(super) fn peer_hints(frame: GossipFrame, scope: &Scope, offset: usize) -> Vec<EndpointAddr> {
    use super::discovery::MAX_CANDIDATES;
    fn rotated<T>(items: &[T], offset: usize) -> impl Iterator<Item = &T> {
        let start = offset % items.len().max(1);
        items[start..].iter().chain(&items[..start])
    }
    if scope.requires_signed_gossip() {
        let now = current_time_unix_ms();
        // Bound signature checks even if every record is invalid.
        rotated(&frame.signed_records, offset)
            .take(MAX_CANDIDATES)
            .filter_map(|record| signed_hint(record, now))
            .collect()
    } else {
        rotated(&frame.peers, offset)
            .filter(|p| p.role() == node::NodeRole::Host)
            .filter_map(peer_address)
            .take(MAX_CANDIDATES)
            .collect()
    }
}

async fn respond(connection: Connection, key: SecretKey, scope: Scope) {
    while let Ok((mut send, mut recv)) = connection.accept_bi().await {
        let exchange = async {
            let mut kind = [0];
            recv.read_exact(&mut kind).await?;
            if kind == [STREAM_GOSSIP] {
                let remote = connection.remote_id();
                let mut frame = read_gossip(&mut recv, remote).await?;
                take_sender(&mut frame, remote, &scope)?;
                drop(frame);
                write_len_prefixed(&mut send, &self_frame(&key, &scope)?).await?;
                send.finish()?;
            }
            Ok::<(), anyhow::Error>(())
        };
        let _ = tokio::time::timeout(PEER_TIMEOUT, exchange).await;
    }
}

fn peer_address(peer: &PeerAnnouncement) -> Option<EndpointAddr> {
    let addr: EndpointAddr = serde_json::from_slice(&peer.serialized_addr).ok()?;
    (addr.id.as_bytes().as_slice() == peer.endpoint_id && !addr.addrs.is_empty()).then_some(addr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(key: &SecretKey) -> GossipFrame {
        GossipFrame::decode(self_frame(key, &Scope::default()).unwrap().as_slice()).unwrap()
    }

    #[test]
    fn clients_and_unusable_addresses_do_not_consume_the_host_window() {
        let mut frame = GossipFrame::default();
        for _ in 0..super::super::discovery::MAX_HINTS {
            let addr = EndpointAddr::new(SecretKey::generate().public())
                .with_ip_addr("127.0.0.1:9337".parse().unwrap());
            frame.peers.push(PeerAnnouncement {
                role: node::NodeRole::Client.into(),
                endpoint_id: addr.id.as_bytes().to_vec(),
                serialized_addr: serde_json::to_vec(&addr).unwrap(),
                ..Default::default()
            });
            frame.peers.push(PeerAnnouncement {
                role: node::NodeRole::Host.into(),
                ..Default::default()
            });
        }
        let addr = EndpointAddr::new(SecretKey::generate().public())
            .with_ip_addr("127.0.0.1:9337".parse().unwrap());
        frame.peers.push(PeerAnnouncement {
            role: node::NodeRole::Host.into(),
            endpoint_id: addr.id.as_bytes().to_vec(),
            serialized_addr: serde_json::to_vec(&addr).unwrap(),
            ..Default::default()
        });
        assert_eq!(peer_hints(frame, &Scope::default(), 0), [addr]);
    }

    #[test]
    fn successive_refreshes_sample_beyond_the_first_window_of_hints() {
        use super::super::discovery::MAX_CANDIDATES;
        let mut frame = GossipFrame::default();
        for _ in 0..MAX_CANDIDATES * 2 {
            let addr = EndpointAddr::new(SecretKey::generate().public())
                .with_ip_addr("127.0.0.1:9337".parse().unwrap());
            frame.peers.push(PeerAnnouncement {
                role: node::NodeRole::Host.into(),
                endpoint_id: addr.id.as_bytes().to_vec(),
                serialized_addr: serde_json::to_vec(&addr).unwrap(),
                ..Default::default()
            });
        }
        let scope = Scope::default();
        let first = peer_hints(frame.clone(), &scope, 0);
        let next = peer_hints(frame, &scope, MAX_CANDIDATES);
        assert_eq!(first.len(), MAX_CANDIDATES);
        assert_eq!(next.len(), MAX_CANDIDATES);
        assert!(next.iter().all(|addr| !first.contains(addr)));
    }

    #[test]
    fn dropping_the_first_legacy_name_does_not_move_its_source_to_another_model() {
        let key = SecretKey::generate();
        let mut message = frame(&key);
        let entry = &mut message.peers[0];
        let hidden = "first\u{1b}".to_owned();
        entry.serving_models = vec![hidden.clone(), "second".into()];
        entry.hosted_models_known = None;
        entry.hosted_models = vec![hidden.clone()];
        entry.model_source = Some("org/first-GGUF:Q4_K_M".into());
        entry
            .served_model_runtime
            .push(node::ModelRuntimeDescriptor {
                model_name: hidden,
                ..Default::default()
            });

        let (peer, descriptors) =
            take_sender(&mut message, key.public(), &Scope::default()).unwrap();
        assert_eq!(peer.serving_models, ["second"]);
        assert!(peer.hosted_models.is_empty());
        assert_eq!(peer.hosted_models_known, Some(true));
        assert_eq!(peer.model_source, None);
        assert!(peer.served_model_runtime.is_empty());
        assert_eq!(descriptors.len(), 1);
        assert_eq!(descriptors[0].identity.model_name, "second");
        assert_eq!(descriptors[0].identity.repository, None);
    }

    #[test]
    fn a_hidden_model_name_does_not_discard_the_peers_other_descriptors() {
        let key = SecretKey::generate();
        let mut message = frame(&key);
        let entry = &mut message.peers[0];
        entry.serving_models = vec!["good".into(), "bad\u{200e}".into(), "restricted".into()];
        entry.hosted_models = entry.serving_models.clone();
        entry.served_model_descriptors = entry
            .serving_models
            .iter()
            .map(|name| node::ServedModelDescriptor {
                identity: Some(node::ServedModelIdentity {
                    model_name: name.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect();
        let gate = node::LegacyModelGate {
            model: "restricted".into(),
        }
        .encode_to_vec();
        entry.legacy_lightning_offers.push(gate.clone());

        let (peer, descriptors) =
            take_sender(&mut message, key.public(), &Scope::default()).unwrap();
        assert_eq!(peer.serving_models, ["good", "restricted"]);
        assert_eq!(peer.hosted_models, peer.serving_models);
        assert_eq!(descriptors.len(), 2);
        assert_eq!(descriptors[0].identity.model_name, "good");
        assert!(descriptors[0].requires.is_empty());
        assert_eq!(descriptors[1].identity.model_name, "restricted");
        assert_eq!(descriptors[1].requires[0].terms, gate);
    }

    #[test]
    fn a_descriptor_without_a_model_identity_still_rejects_the_announcement() {
        let key = SecretKey::generate();
        for identity in [None, Some(node::ServedModelIdentity::default())] {
            let mut message = frame(&key);
            let entry = &mut message.peers[0];
            entry.serving_models.push("restricted".into());
            entry
                .served_model_descriptors
                .push(node::ServedModelDescriptor {
                    identity,
                    requires: vec![node::ChannelRequirement {
                        channel: "paid".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                });
            assert!(take_sender(&mut message, key.public(), &Scope::default()).is_err());
        }
    }

    #[test]
    fn client_matches_legacy_gates_before_removing_hidden_public_ids() {
        let key = SecretKey::generate();
        let mut message = frame(&key);
        let entry = &mut message.peers[0];
        let id = "org/restricted\u{202e}";
        entry.served_model_identities = vec![
            node::ServedModelIdentity {
                model_name: "restricted".into(),
                source_kind: node::ModelSourceKind::HuggingFace.into(),
                repository: Some(id.into()),
                ..Default::default()
            },
            node::ServedModelIdentity {
                model_name: "other\u{1b}".into(),
                ..Default::default()
            },
        ];
        let gate = node::LegacyModelGate { model: id.into() }.encode_to_vec();
        entry.legacy_lightning_offers.push(gate.clone());

        let (_, descriptors) = take_sender(&mut message, key.public(), &Scope::default()).unwrap();
        assert_eq!(descriptors.len(), 1);
        assert_eq!(descriptors[0].identity.repository, None);
        assert_eq!(descriptors[0].requires[0].terms, gate);
    }

    #[test]
    fn admission_counts_scoped_legacy_descriptors_before_accepting_the_peer() {
        use mesh_llm_membership::model_descriptors::MAX_REMOTE_MODEL_LIST_LEN;
        let key = SecretKey::generate();
        let announcement = |count| {
            let mut message = frame(&key);
            let entry = &mut message.peers[0];
            entry.served_model_identities = (0..count)
                .map(|i| node::ServedModelIdentity {
                    model_name: format!("runtime-{i}"),
                    ..Default::default()
                })
                .collect();
            entry.legacy_lightning_offers = vec![
                node::LegacyModelGate {
                    model: "runtime-0#small".into(),
                }
                .encode_to_vec(),
            ];
            message
        };
        let mut at_limit = announcement(MAX_REMOTE_MODEL_LIST_LEN - 1);
        let (_, descriptors) = take_sender(&mut at_limit, key.public(), &Scope::default()).unwrap();
        assert_eq!(descriptors.len(), MAX_REMOTE_MODEL_LIST_LEN);
        assert!(!descriptors.last().unwrap().requires.is_empty());

        let mut too_many = announcement(MAX_REMOTE_MODEL_LIST_LEN);
        assert!(take_sender(&mut too_many, key.public(), &Scope::default()).is_err());
    }

    #[test]
    fn only_the_authenticated_senders_own_announcement_can_establish_a_provider() {
        let peer = SecretKey::generate();
        let other = SecretKey::generate();
        let mut message = frame(&peer);
        assert!(take_sender(&mut message.clone(), other.public(), &Scope::default()).is_err());
        message.peers.push(message.peers[0].clone());
        assert!(take_sender(&mut message, peer.public(), &Scope::default()).is_err());
        let mut missing = frame(&peer);
        missing.peers.clear();
        assert!(take_sender(&mut missing, peer.public(), &Scope::default()).is_err());
    }

    #[test]
    fn address_hints_cannot_replace_the_announced_endpoint_id() {
        let key = SecretKey::generate();
        let mut peer = frame(&key).peers.pop().unwrap();
        let addr = EndpointAddr::new(SecretKey::generate().public())
            .with_ip_addr("127.0.0.1:9337".parse().unwrap());
        peer.serialized_addr = serde_json::to_vec(&addr).unwrap();
        assert!(peer_address(&peer).is_none());
        peer.endpoint_id = addr.id.as_bytes().to_vec();
        assert_eq!(peer_address(&peer), Some(addr));
    }
}
