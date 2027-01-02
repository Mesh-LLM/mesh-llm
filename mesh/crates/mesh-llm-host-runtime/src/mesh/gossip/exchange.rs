//! One gossip exchange on one stream: what each side sends, reads, and applies.
//!
//! The initiator sends first and the responder replies. Between two nodes that
//! know the peer index (`docs/design/message_protocol.md`), the first frame may
//! hold the index instead of the peers, and the initiator then pushes what the
//! responder's index shows to be missing.

use super::AnnouncedPeerContext;
use crate::mesh::requirements::current_time_unix_ms;
use crate::mesh::signed_records::{Detail, NamedRecords, describe_copies};
use crate::mesh::{
    Node, PeerAnnouncement, plugin_keys::Announced, pre_admission::read_pre_admission_frame,
};
use crate::proto::node::NodeRecord;
use crate::protocol::{
    ControlProtocol, InboundGossip, NODE_PROTOCOL_GENERATION, OutboundGossip, STREAM_GOSSIP,
    connection_protocol, decode_gossip_frame, read_len_prefixed, write_gossip_payload,
};
use anyhow::Result;
use iroh::endpoint::{Connection, RecvStream, SendStream};
use iroh::{EndpointAddr, EndpointId};
use mesh_llm_membership::peer_index::PeerIndex;
use mesh_llm_membership::peer_state::PeerInfo;
use mesh_llm_membership::state::DirectSnapshot;
use mesh_llm_protocol::COMPACT_GOSSIP_SUBPROTOCOL;
use prost::Message;
use std::time::Duration;
use tokio::sync::OwnedSemaphorePermit;

/// Bounds everything after the reply. It runs apart from the exchange, which
/// already succeeded, and what it misses goes out with a later exchange.
/// Tests get longer, so that they don't depend on the speed of the machine.
const PUSH_TIMEOUT: Duration = Duration::from_secs(if cfg!(test) { 120 } else { 10 });

/// This node has left the mesh. It gossips no more, since a peer lists whoever
/// gossips with it. This says nothing about the peer.
#[derive(Debug)]
pub(crate) struct NodeHasLeft;

impl std::fmt::Display for NodeHasLeft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("this node has left the mesh")
    }
}

impl std::error::Error for NodeHasLeft {}

/// Validated by the decoder, but no records have been admitted for relay yet.
/// A replacement holds this only until it wins or loses the connection swap.
pub(in crate::mesh) struct PendingReply {
    inbound: InboundGossip,
    plugin_keys: Announced,
    rtt_ms: u32,
    // Keep the decode permit until the frame or its resolved form is dropped.
    turn: Option<OwnedSemaphorePermit>,
}

impl Node {
    async fn ensure_not_left(&self) -> Result<()> {
        if self.state.lock().await.left {
            return Err(NodeHasLeft.into());
        }
        Ok(())
    }

    /// One gossip exchange: the remote's validated reply, for the caller to
    /// apply (`apply_gossip_reply`), and the round-trip time.
    pub(crate) async fn gossip_round_trip(
        &self,
        conn: &Connection,
        remote: EndpointId,
    ) -> Result<(ReceivedGossip, u32)> {
        let pending = self.request_gossip_reply(conn, remote).await?;
        Ok(self.resolve_reply(remote, conn, pending).await)
    }

    async fn request_gossip_reply(
        &self,
        conn: &Connection,
        remote: EndpointId,
    ) -> Result<PendingReply> {
        self.ensure_not_left().await?;
        let protocol = connection_protocol(conn);
        let t0 = std::time::Instant::now();
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(&[STREAM_GOSSIP]).await?;

        // The copies go before the wait for the reply. What stays is the index,
        // if the frame had only that.
        let sent = {
            let outbound = self.collect_first_gossip(remote).await;
            self.write_gossip(&mut send, protocol, &outbound, remote)
                .await?;
            outbound.peer_index.filter(PeerIndex::is_complete)
        };
        if sent.is_none() {
            send.finish()?;
        }

        let buf = read_len_prefixed(&mut recv).await?;
        let rtt_ms = t0.elapsed().as_millis() as u32;
        // Before the decode, so that the decoded message never waits for the remote.
        let _ = recv.read_to_end(0).await;

        let (turn, inbound, plugin_keys) = self
            .decode_direct_gossip(protocol, remote, &buf, true)
            .await?;
        drop(buf);
        if let Some(sent) = sent {
            self.follow_up(conn, send, remote, &sent, inbound.peer_index.clone())
                .await;
        }
        Ok(PendingReply {
            inbound,
            plugin_keys,
            rtt_ms,
            turn,
        })
    }

    async fn resolve_reply(
        &self,
        remote: EndpointId,
        conn: &Connection,
        pending: PendingReply,
    ) -> (ReceivedGossip, u32) {
        let reply = self
            .resolve_direct_gossip(
                remote,
                conn.stable_id(),
                pending.turn,
                pending.inbound,
                pending.plugin_keys,
            )
            .await;
        (reply, pending.rtt_ms)
    }

    pub(in crate::mesh) async fn probe_replacement(
        &self,
        conn: &Connection,
    ) -> Result<PendingReply> {
        let remote = conn.remote_id();
        let pending = self.request_gossip_reply(conn, remote).await?;
        let sender = super::admission::direct_announcement(&pending.inbound.announcements, remote)?;
        anyhow::ensure!(
            super::version_allowed_for_rebroadcast(sender.version.as_deref()),
            "replacement peer is below the supported version floor"
        );
        Ok(pending)
    }

    /// Apply only after the guarded swap. In particular, do not admit a
    /// losing connection's signed route to the relay cache during its probe.
    pub(in crate::mesh) async fn apply_replacement_reply(
        &self,
        conn: &Connection,
        pending: PendingReply,
    ) -> bool {
        let remote = conn.remote_id();
        let (reply, rtt_ms) = self.resolve_reply(remote, conn, pending).await;
        if let Err(error) = self.apply_gossip_reply(remote, reply, rtt_ms, false).await {
            tracing::debug!(peer = %remote.fmt_short(), %error, "Replacement gossip failed after installation");
            self.remove_connection_if_stable_id(remote, conn).await;
            conn.close(0u32.into(), b"replacement-gossip-failed");
            self.release_direct_rescue_endpoint(remote, conn.stable_id())
                .await;
            return false;
        }
        true
    }

    /// Validates the responder's reply and admits its records. Nothing else is
    /// applied yet. Also returns the reply's index, if it has one.
    #[cfg(test)]
    pub(in crate::mesh) async fn receive_gossip_reply(
        &self,
        remote: EndpointId,
        connection_id: usize,
        protocol: ControlProtocol,
        buf: &[u8],
    ) -> Result<(ReceivedGossip, Option<PeerIndex>)> {
        let (turn, inbound, plugin_keys) = self
            .decode_direct_gossip(protocol, remote, buf, true)
            .await?;
        let theirs = inbound.peer_index.clone();
        let reply = self
            .resolve_direct_gossip(remote, connection_id, turn, inbound, plugin_keys)
            .await;
        Ok((reply, theirs))
    }

    async fn resolve_direct_gossip(
        &self,
        remote: EndpointId,
        connection_id: usize,
        turn: Option<OwnedSemaphorePermit>,
        inbound: InboundGossip,
        plugin_keys: Announced,
    ) -> ReceivedGossip {
        let (announcements, named, snapshot) = self
            .resolve_gossip_records(remote, inbound, Some(connection_id))
            .await;
        ReceivedGossip {
            announcements,
            snapshot,
            plugin_keys,
            named,
            _turn: turn,
        }
    }

    pub(in crate::mesh) async fn apply_gossip_reply(
        &self,
        remote: EndpointId,
        reply: ReceivedGossip,
        rtt_ms: u32,
        discover_peers: bool,
    ) -> Result<()> {
        self.apply_gossip_announcements(
            remote,
            rtt_ms,
            &reply.announcements,
            discover_peers,
            reply.snapshot,
        )
        .await?;
        self.store_plugin_keys_if_admitted(remote, reply.plugin_keys)
            .await;
        drop(reply.announcements);
        let context = AnnouncedPeerContext {
            discover_peers,
            ..AnnouncedPeerContext::direct(remote, Some(NODE_PROTOCOL_GENERATION))
        };
        self.apply_named_records(reply.named, context, true).await
    }

    /// Applies the records that the sender's index named, after the rest of the
    /// frame.
    ///
    /// An entry of 64 bytes stands for a whole record, so what limits the frames
    /// of a peer doesn't cover the work. The records need a turn of their own
    /// instead. The exchange never waits for that: its callers have deadlines,
    /// and missing one can cost a healthy peer its place. If the turn doesn't
    /// come in time, this exchange mentions nobody.
    async fn apply_named_records(
        &self,
        named: NamedRecords,
        context: AnnouncedPeerContext,
        answer: bool,
    ) -> Result<()> {
        if named.is_empty() {
            return Ok(());
        }
        let bytes = named.bytes();
        let decodes = &self.unadmitted_decodes;
        if let Some(turn) = decodes.try_claim_named_records(bytes, answer) {
            return self.apply_records_in_turn(named, context, turn).await;
        }
        let node = self.clone();
        tokio::spawn(async move {
            let turn = node.unadmitted_decodes.claim_named_records(bytes, answer);
            let applied = match turn.await {
                Ok(turn) => node.apply_records_in_turn(named, context, turn).await,
                Err(error) => Err(error),
            };
            if let Err(error) = applied {
                tracing::debug!(
                    sender = %context.remote.fmt_short(),
                    "gossip: skipped the records that the index names: {error:#}"
                );
            }
        });
        Ok(())
    }

    /// They count only from an admitted sender. The rest of the frame may have
    /// made it one, and it may have left while they waited.
    async fn apply_records_in_turn(
        &self,
        named: NamedRecords,
        context: AnnouncedPeerContext,
        _turn: OwnedSemaphorePermit,
    ) -> Result<()> {
        let remote = context.remote;
        let copies = {
            let state = self.state.lock().await;
            if !state.peers.get(&remote).is_some_and(PeerInfo::is_admitted) {
                return Ok(());
            }
            named.copy_from(&state, current_time_unix_ms())
        };
        let announcements = describe_copies(remote, copies);
        self.apply_validated_announcements(&announcements, context)
            .await
    }

    async fn is_admitted(&self, id: EndpointId) -> bool {
        let state = self.state.lock().await;
        state.peers.get(&id).is_some_and(PeerInfo::is_admitted)
    }

    /// The first frame: only the index if the remote's own record says that it
    /// knows the index, and every copy otherwise.
    ///
    /// Whether the remote is admitted shows only in its answer. Until then it
    /// gets this node's own entry, and the rest follows with the next exchange.
    pub(in crate::mesh) async fn collect_first_gossip(&self, remote: EndpointId) -> OutboundGossip {
        if !self.may_receive_mesh_data(remote).await {
            let own = self.collect_own_outbound_gossip().await;
            return own.with_index(PeerIndex::default());
        }
        let compact = self
            .state
            .lock()
            .await
            .node_records
            .fresh(&remote, current_time_unix_ms())
            .and_then(|record| NodeRecord::decode(record.body()).ok())
            .is_some_and(|record| {
                record.subprotocols.iter().any(|subprotocol| {
                    subprotocol.name == COMPACT_GOSSIP_SUBPROTOCOL && subprotocol.major == 1
                })
            });
        if compact {
            self.collect_indexed_gossip(remote, Detail::Index).await
        } else {
            self.collect_full_gossip().await
        }
    }

    async fn collect_indexed_gossip(
        &self,
        remote: EndpointId,
        detail: Detail<'_>,
    ) -> OutboundGossip {
        let outbound = self.collect_gossip_for(remote, detail).await;
        if outbound
            .peer_index
            .as_ref()
            .is_some_and(PeerIndex::is_complete)
        {
            outbound
        } else {
            // More peers than an index may list.
            self.collect_full_gossip().await
        }
    }

    /// Every copy, and an empty index to say that this node knows the index.
    pub(in crate::mesh) async fn collect_full_gossip(&self) -> OutboundGossip {
        let outbound = self.collect_outbound_gossip().await;
        outbound.with_index(PeerIndex::default())
    }

    /// Every gossip frame goes out here: the first one, the reply and the push.
    async fn write_gossip(
        &self,
        send: &mut SendStream,
        protocol: ControlProtocol,
        outbound: &OutboundGossip,
        remote: EndpointId,
    ) -> Result<()> {
        self.ensure_not_left().await?;
        write_gossip_payload(
            send,
            protocol,
            outbound,
            self.endpoint.id(),
            &self.plugin_keys.own_announced(),
            &self.gossip_encoder,
            remote,
        )
        .await
    }

    /// Delivers what a first frame with only the index left out. The reply
    /// already proved that the remote is alive, so this never fails an exchange.
    async fn follow_up(
        &self,
        conn: &Connection,
        mut send: SendStream,
        remote: EndpointId,
        sent: &PeerIndex,
        theirs: Option<PeerIndex>,
    ) {
        let node = self.clone();
        let protocol = connection_protocol(conn);
        let Some(theirs) = theirs else {
            // The remote no longer knows the index, so it learned about no peer.
            let conn = conn.clone();
            tokio::spawn(async move {
                let _ =
                    tokio::time::timeout(PUSH_TIMEOUT, node.send_full_gossip(&conn, remote)).await;
            });
            return;
        };
        let Some(outbound) = self.collect_push(remote, sent, &theirs).await else {
            return;
        };
        tokio::spawn(async move {
            let _ = tokio::time::timeout(PUSH_TIMEOUT, async {
                node.write_gossip(&mut send, protocol, &outbound, remote)
                    .await?;
                drop(outbound);
                send.finish()?;
                // If this holds the last handle, dropping it closes the connection
                // and loses what is still on its way.
                send.stopped().await?;
                anyhow::Ok(())
            })
            .await;
        });
    }

    /// What the remote's reply shows to be missing there. Collected before the
    /// reply is applied, so nothing the remote just told this node is repeated
    /// to it as if this node had known it.
    pub(in crate::mesh) async fn collect_push(
        &self,
        remote: EndpointId,
        sent: &PeerIndex,
        theirs: &PeerIndex,
    ) -> Option<OutboundGossip> {
        if !theirs.is_complete() {
            return None;
        }
        // An older record is no mention in a strict mesh, so having listed one
        // gives nothing to repeat.
        let nothing = PeerIndex::default();
        let strict = self.requires_signed_gossip().await;
        let sent = if strict { &nothing } else { sent };
        let outbound = self
            .collect_gossip_for(remote, Detail::Push { theirs, sent })
            .await;
        (!outbound.is_empty()).then_some(outbound)
    }

    /// A second exchange with every copy. Its reply repeats the one just
    /// handled, but an older node applies a frame only once the reply is read.
    async fn send_full_gossip(&self, conn: &Connection, remote: EndpointId) -> Result<()> {
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(&[STREAM_GOSSIP]).await?;
        let outbound = self.collect_full_gossip().await;
        self.write_gossip(&mut send, connection_protocol(conn), &outbound, remote)
            .await?;
        drop(outbound);
        send.finish()?;
        read_len_prefixed(&mut recv).await?;
        let _ = recv.read_to_end(0).await;
        Ok(())
    }

    /// What this node tells `remote` about other peers now. Counts a full reply,
    /// so it's asked once per exchange.
    pub(in crate::mesh) async fn reply_scope(&self, remote: EndpointId) -> ReplyScope {
        if !self.may_receive_mesh_data(remote).await {
            ReplyScope::NotAdmitted
        } else if self.gossip_reply_limiter.allow_full_reply(remote) {
            ReplyScope::Full
        } else {
            ReplyScope::PastLimit
        }
    }

    /// A remote that isn't admitted gets only our own announcement. One that
    /// reconnects in a loop gets the whole table a few times per interval, and
    /// after that the same (#3070). `theirs` is what the remote holds, if it
    /// knows the index.
    pub(in crate::mesh) async fn collect_gossip_reply(
        &self,
        remote: EndpointId,
        scope: ReplyScope,
        theirs: Option<PeerIndex>,
    ) -> OutboundGossip {
        if scope != ReplyScope::Full {
            return self
                .collect_own_reply(remote, scope, theirs.is_some())
                .await;
        }
        tracing::debug!("Inbound gossip from {}", remote.fmt_short());
        match &theirs {
            Some(theirs) => {
                self.collect_indexed_gossip(remote, Detail::Missing { theirs })
                    .await
            }
            None => self.collect_outbound_gossip().await,
        }
    }

    async fn collect_own_reply(
        &self,
        remote: EndpointId,
        scope: ReplyScope,
        knows_index: bool,
    ) -> OutboundGossip {
        tracing::debug!(
            remote = %remote.fmt_short(),
            "Inbound gossip: not admitted, or full replies used up for this interval; replying with own announcement only"
        );
        let own = self.collect_own_outbound_gossip().await;
        match scope {
            _ if !knows_index => own,
            // Its entries don't count now, so it has to send every copy.
            ReplyScope::PastLimit => own.with_index(PeerIndex::complete(Vec::new())),
            _ => own.with_index(PeerIndex::default()),
        }
    }

    async fn answer_gossip(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        outbound: &OutboundGossip,
        send: &mut SendStream,
        recv: &mut RecvStream,
        expects_push: bool,
    ) -> Result<()> {
        self.write_gossip(send, protocol, outbound, remote).await?;
        send.finish()?;

        if !expects_push {
            let _ = recv.read_to_end(0).await;
        }
        Ok(())
    }

    pub(in crate::mesh) async fn handle_gossip_stream(
        &self,
        conn: &Connection,
        mut send: SendStream,
        mut recv: RecvStream,
    ) -> Result<()> {
        let remote = conn.remote_id();
        let protocol = connection_protocol(conn);
        let buf = read_pre_admission_frame(&mut recv).await?;
        let (mut first, theirs) = self
            .receive_first_gossip(remote, conn.stable_id(), protocol, &buf)
            .await?;
        drop(buf);
        let expects_push = theirs.as_ref().is_some_and(PeerIndex::is_complete);
        let mut scope = self.reply_scope(remote).await;
        // Each answer goes out while the message is applied, so that a peer that
        // never takes its answer doesn't keep its message in memory.
        if scope != ReplyScope::NotAdmitted {
            first.limit_to(scope);
            let apply = self.apply_first_gossip(remote, first);
            let outbound = self.collect_gossip_reply(remote, scope, theirs).await;
            let answer = self.answer_gossip(
                remote,
                protocol,
                &outbound,
                &mut send,
                &mut recv,
                expects_push,
            );
            let (answered, applied) = tokio::join!(answer, apply);
            answered.and(applied)?;
        } else {
            // Where peers are screened, a new one gets its answer once its message
            // is applied. It then has the whole table, so that joining takes one
            // exchange.
            self.apply_first_gossip(remote, first).await?;
            scope = self.reply_scope(remote).await;
            let outbound = self.collect_gossip_reply(remote, scope, theirs).await;
            self.answer_gossip(
                remote,
                protocol,
                &outbound,
                &mut send,
                &mut recv,
                expects_push,
            )
            .await?;
        }

        if expects_push
            && let Ok(Ok(buf)) =
                tokio::time::timeout(PUSH_TIMEOUT, read_len_prefixed(&mut recv)).await
        {
            self.receive_push(remote, protocol, &buf, scope).await?;
        }
        Ok(())
    }

    /// Validates the initiator's first frame and admits its records. Nothing
    /// else is applied yet. Also returns what the initiator holds, if it knows
    /// the index.
    pub(in crate::mesh) async fn receive_first_gossip(
        &self,
        remote: EndpointId,
        connection_id: usize,
        protocol: ControlProtocol,
        buf: &[u8],
    ) -> Result<(ReceivedGossip, Option<PeerIndex>)> {
        let (turn, inbound, plugin_keys) = self
            .decode_direct_gossip(protocol, remote, buf, false)
            .await?;
        let theirs = records_held_by_sender(&inbound);
        let first = self
            .resolve_direct_gossip(remote, connection_id, turn, inbound, plugin_keys)
            .await;
        let context = AnnouncedPeerContext::direct(remote, Some(NODE_PROTOCOL_GENERATION));
        self.validate_and_capture_inbound_gossip(protocol, &first.announcements, context)
            .await?;
        Ok((first, theirs))
    }

    pub(in crate::mesh) async fn apply_first_gossip(
        &self,
        remote: EndpointId,
        first: ReceivedGossip,
    ) -> Result<()> {
        self.apply_announced_peers_with_context(
            &first.announcements,
            AnnouncedPeerContext {
                snapshot: first.snapshot,
                ..AnnouncedPeerContext::direct(remote, Some(NODE_PROTOCOL_GENERATION))
            },
        )
        .await?;
        self.store_plugin_keys_if_admitted(remote, first.plugin_keys)
            .await;
        self.refresh_gossip_path_rtt(remote, None).await;
        self.enqueue_inbound_discovery(&first.announcements).await;
        drop(first.announcements);
        let context = AnnouncedPeerContext::direct(remote, Some(NODE_PROTOCOL_GENERATION));
        self.apply_named_records(first.named, context, false).await
    }

    /// Applies what the initiator pushed after the reply. It is about third
    /// parties only: the initiator may have left since its first frame, and
    /// nothing here may bring it back.
    pub(in crate::mesh) async fn receive_push(
        &self,
        remote: EndpointId,
        protocol: ControlProtocol,
        buf: &[u8],
        scope: ReplyScope,
    ) -> Result<()> {
        if !self.is_admitted(remote).await {
            return Ok(());
        }
        let mut inbound = decode_gossip_frame(protocol, remote, buf)?;
        drop_entries_about(remote, &mut inbound);
        if scope != ReplyScope::Full {
            inbound.peer_index = None;
        }
        let (announcements, named) = self.resolve_inbound_gossip(remote, inbound).await;
        let context = AnnouncedPeerContext::direct(remote, Some(NODE_PROTOCOL_GENERATION));
        self.apply_validated_announcements(&announcements, context)
            .await?;
        self.enqueue_inbound_discovery(&announcements).await;
        drop(announcements);
        self.apply_named_records(named, context, false).await
    }
}

/// A first frame or a reply, validated but not yet applied to the peer table.
pub(crate) struct ReceivedGossip {
    pub(super) announcements: Vec<(EndpointAddr, PeerAnnouncement)>,
    snapshot: Option<DirectSnapshot>,
    /// Stored only once the sender is admitted.
    pub(super) plugin_keys: Announced,
    /// Applied after the rest.
    named: NamedRecords,
    // Declared last, so that it's released only once the message is gone.
    _turn: Option<OwnedSemaphorePermit>,
}

impl ReceivedGossip {
    /// Entries cost no signature quota, so the limit on replies covers them.
    pub(in crate::mesh) fn limit_to(&mut self, scope: ReplyScope) {
        if scope == ReplyScope::PastLimit {
            self.named = NamedRecords::default();
        }
    }

    #[cfg(test)]
    pub(super) fn new_for_tests(announcements: Vec<(EndpointAddr, PeerAnnouncement)>) -> Self {
        Self {
            announcements,
            snapshot: None,
            plugin_keys: Announced::default(),
            named: NamedRecords::default(),
            _turn: None,
        }
    }
}

/// How much of an exchange the initiator gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::mesh) enum ReplyScope {
    Full,
    /// It used up its full replies for now. What it sends still counts.
    PastLimit,
    /// It learns nothing about other peers.
    NotAdmitted,
}

/// What the sender of a first frame holds: its index, or the records the frame
/// carries in full. `None` if the sender doesn't know the index.
fn records_held_by_sender(inbound: &InboundGossip) -> Option<PeerIndex> {
    let index = inbound.peer_index.as_ref()?;
    Some(if index.is_complete() {
        index.clone()
    } else {
        PeerIndex::of_records(&inbound.signed_records, &inbound.signed_cache_affinity)
    })
}

fn drop_entries_about(remote: EndpointId, inbound: &mut InboundGossip) {
    let is_other = |signed: &[u8]| !signed.starts_with(remote.as_bytes());
    inbound.announcements.retain(|(addr, _)| addr.id != remote);
    inbound
        .signed_records
        .retain(|record| is_other(&record.signed));
    inbound
        .signed_cache_affinity
        .retain(|record| is_other(&record.signed));
}
