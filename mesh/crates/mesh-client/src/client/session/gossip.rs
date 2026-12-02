//! Discover providers from authenticated gossip. A relayed address is only a dial hint.

use super::admission::{Scope, signed_hint};
use anyhow::{Context, Result, ensure};
use iroh::{Endpoint, EndpointAddr, EndpointId, SecretKey, endpoint::Connection};
use mesh_llm_membership::requirements::current_time_unix_ms;
use mesh_llm_protocol::proto::node::{self, GossipFrame, PeerAnnouncement};
use mesh_llm_protocol::protocol::{
    NODE_PROTOCOL_GENERATION, STREAM_GOSSIP, ValidateControlFrame, read_len_prefixed,
    write_len_prefixed,
};
use prost::Message;
use std::{sync::Arc, time::Duration};

const PEER_TIMEOUT: Duration = Duration::from_secs(15);

pub(super) struct Observation {
    pub announcement: PeerAnnouncement,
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
) -> Result<(Observation, Vec<EndpointAddr>)> {
    tokio::time::timeout(PEER_TIMEOUT, async {
        let previous = previous.filter(|p| p.connection.close_reason().is_none());
        let connection = match &previous {
            Some(peer) => peer.connection.clone(),
            None => {
                for url in addr.relay_urls() {
                    endpoint
                        .insert_relay(url.clone(), Arc::new(url.clone().into()))
                        .await;
                }
                endpoint.connect(addr, crate::protocol::ALPN_V1).await?
            }
        };
        let (mut send, mut recv) = connection.open_bi().await?;
        send.write_all(&[STREAM_GOSSIP]).await?;
        write_len_prefixed(&mut send, &self_frame(endpoint.secret_key(), scope)?).await?;
        send.finish()?;
        let frame = GossipFrame::decode(read_len_prefixed(&mut recv).await?.as_slice())?;
        let (announcement, hints) = decode(frame, connection.remote_id(), scope)?;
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
        Ok((Observation { link, announcement }, hints))
    })
    .await
    .context("timed out waiting for mesh gossip")?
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
) -> Result<PeerAnnouncement> {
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
        MAX_REMOTE_MODEL_LIST_LEN, cap_remote_model_names,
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
    entry.hosted_models = cap_remote_model_names(&entry.hosted_models);
    entry.serving_models = cap_remote_model_names(&entry.serving_models);
    Ok(entry)
}

fn decode(
    mut frame: GossipFrame,
    remote: EndpointId,
    scope: &Scope,
) -> Result<(PeerAnnouncement, Vec<EndpointAddr>)> {
    let announcement = take_sender(&mut frame, remote, scope)?;
    let hints = if scope.requires_signed_gossip() {
        let now = current_time_unix_ms();
        frame
            .signed_records
            .into_iter()
            .filter_map(|record| signed_hint(record, now))
            .collect()
    } else {
        frame
            .peers
            .iter()
            .filter(|p| p.role() == node::NodeRole::Host)
            .filter_map(peer_address)
            .collect()
    };
    Ok((announcement, hints))
}

async fn respond(connection: Connection, key: SecretKey, scope: Scope) {
    while let Ok((mut send, mut recv)) = connection.accept_bi().await {
        let exchange = async {
            let mut kind = [0];
            recv.read_exact(&mut kind).await?;
            if kind == [STREAM_GOSSIP] {
                let mut frame =
                    GossipFrame::decode(read_len_prefixed(&mut recv).await?.as_slice())?;
                take_sender(&mut frame, connection.remote_id(), &scope)?;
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
