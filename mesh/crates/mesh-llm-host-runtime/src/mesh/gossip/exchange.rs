//! One gossip exchange on one stream: what each side sends, reads, and applies.

use super::AnnouncedPeerContext;
use crate::mesh::{Node, pre_admission::read_pre_admission_frame};
use crate::protocol::{
    ControlProtocol, GossipWithPluginKeys, NODE_PROTOCOL_GENERATION, OutboundGossip, STREAM_GOSSIP,
    connection_protocol, read_len_prefixed, write_gossip_payload,
};
use anyhow::Result;
use iroh::EndpointId;
use iroh::endpoint::{Connection, RecvStream, SendStream};
use tokio::sync::OwnedSemaphorePermit;

impl Node {
    /// One gossip exchange: the remote's announcements and verified plugin
    /// keys, and the round-trip time. Validates the direct sender before
    /// retaining signed records; the caller stores plugin keys only once
    /// the remote is admitted (`store_plugin_keys_if_admitted`), and keeps
    /// the permit until it has applied the announcements.
    pub(crate) async fn gossip_round_trip(
        &self,
        conn: &Connection,
        remote: EndpointId,
    ) -> Result<(Option<OwnedSemaphorePermit>, GossipWithPluginKeys, u32)> {
        let protocol = connection_protocol(conn);
        let t0 = std::time::Instant::now();
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(&[STREAM_GOSSIP]).await?;

        // Whether the remote is admitted shows only in its answer. The rest of
        // the table follows with the next exchange.
        let outbound = if self.may_receive_mesh_data(remote).await {
            self.collect_outbound_gossip().await
        } else {
            self.collect_own_outbound_gossip().await
        };
        write_gossip_payload(
            &mut send,
            protocol,
            &outbound,
            self.endpoint.id(),
            &self.plugin_keys.own_announced(),
            &self.gossip_encoder,
            remote,
        )
        .await?;
        send.finish()?;

        let buf = read_len_prefixed(&mut recv).await?;
        let rtt_ms = t0.elapsed().as_millis() as u32;
        // Before the decode, so that the decoded message never waits for the remote.
        let _ = recv.read_to_end(0).await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        let (turn, inbound, their_plugin_keys) = self
            .decode_direct_gossip(protocol, remote, &buf, true)
            .await?;
        let their_announcements = self.resolve_inbound_gossip(remote, inbound).await;
        Ok((turn, (their_announcements, their_plugin_keys), rtt_ms))
    }

    /// A remote that isn't admitted gets only our own announcement. One that
    /// reconnects in a loop gets the whole table a few times per interval, and
    /// after that the same (#3070).
    pub(in crate::mesh) async fn collect_gossip_reply(&self, remote: EndpointId) -> OutboundGossip {
        if self.may_receive_mesh_data(remote).await
            && self.gossip_reply_limiter.allow_full_reply(remote)
        {
            tracing::debug!("Inbound gossip from {}", remote.fmt_short());
            return self.collect_outbound_gossip().await;
        }
        tracing::debug!(
            remote = %remote.fmt_short(),
            "Inbound gossip: not admitted, or full replies used up for this interval; replying with own announcement only"
        );
        self.collect_own_outbound_gossip().await
    }

    async fn answer_gossip(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        outbound: &OutboundGossip,
        send: &mut SendStream,
        recv: &mut RecvStream,
    ) -> Result<()> {
        write_gossip_payload(
            send,
            protocol,
            outbound,
            self.endpoint.id(),
            &self.plugin_keys.own_announced(),
            &self.gossip_encoder,
            remote,
        )
        .await?;
        send.finish()?;

        let _ = recv.read_to_end(0).await;
        Ok(())
    }

    pub(in crate::mesh) async fn handle_gossip_stream(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        mut send: SendStream,
        mut recv: RecvStream,
    ) -> Result<()> {
        let buf = read_pre_admission_frame(&mut recv).await?;
        let (turn, inbound, their_plugin_keys) = self
            .decode_direct_gossip(protocol, remote, &buf, false)
            .await?;
        drop(buf);
        let their_announcements = self.resolve_inbound_gossip(remote, inbound).await;
        let negotiated_protocol_generation = match protocol {
            ControlProtocol::ProtoV1 => Some(NODE_PROTOCOL_GENERATION),
        };
        let context = AnnouncedPeerContext::direct(remote, negotiated_protocol_generation);
        self.validate_and_capture_inbound_gossip(protocol, &their_announcements, context)
            .await?;

        let apply = async move {
            // Declared first, so that it's released only once the message is gone.
            let (_turn, their_announcements) = (turn, their_announcements);
            self.apply_announced_peers(
                remote,
                &their_announcements,
                None,
                negotiated_protocol_generation,
                true,
            )
            .await?;
            self.store_plugin_keys_if_admitted(remote, their_plugin_keys)
                .await;
            self.refresh_gossip_path_rtt(remote, None).await;
            self.enqueue_inbound_discovery(&their_announcements).await;
            anyhow::Ok(())
        };
        // Each answer goes out while the message is applied, so that a peer that
        // never takes its answer doesn't keep its message in memory.
        if self.may_receive_mesh_data(remote).await {
            let outbound = self.collect_gossip_reply(remote).await;
            let answer = self.answer_gossip(remote, protocol, &outbound, &mut send, &mut recv);
            let (answered, applied) = tokio::join!(answer, apply);
            return answered.and(applied);
        }
        // Where peers are screened, a new one gets its answer once its message is
        // applied. It then has the whole table, so that joining takes one exchange.
        apply.await?;
        let outbound = self.collect_gossip_reply(remote).await;
        self.answer_gossip(remote, protocol, &outbound, &mut send, &mut recv)
            .await
    }
}
