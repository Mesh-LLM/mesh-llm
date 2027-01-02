//! Gossip exchanges between product nodes, with frames passed in memory in the
//! order `Node::gossip_round_trip` and `Node::handle_gossip_stream` use.

use super::*;
use crate::crypto::{OwnerKeypair, TrustPolicy, sign_node_ownership};
use crate::mesh::gossip::exchange::ReplyScope;
use crate::mesh::tests::{
    install_requirement_policy, requirement_policy_without_release_attestation,
};
use crate::proto::node::NodeRecord;
use crate::protocol::{ControlProtocol, OutboundGossip};
use iroh::{Endpoint, endpoint::presets};
use mesh_llm_membership::peer_index::PeerIndex;
use mesh_llm_membership::peer_state::PeerInfo;
use mesh_llm_membership::requirements::test_clock;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[path = "compact_hostile.rs"]
mod hostile;
#[path = "compact_mesh.rs"]
mod mesh;
#[path = "compact_quic.rs"]
mod quic;
#[path = "route_order.rs"]
mod route_order;

const V1: ControlProtocol = ControlProtocol::ProtoV1;
const MINUTE_MS: i64 = 60_000;

/// A node whose endpoint is closed, so that only `exchange` moves frames.
struct SimNode {
    node: Node,
    key: ed25519_dalek::SigningKey,
    /// Neither sends nor reads the peer index.
    old: bool,
    /// How far this node's wall clock is off.
    clock_ms: i64,
    _clock: ClockReset,
}

impl SimNode {
    async fn new(seed: u16, old: bool) -> Self {
        let mut secret = [0x5a; 32];
        secret[..2].copy_from_slice(&seed.to_be_bytes());
        let endpoint = Endpoint::builder(presets::Minimal)
            .secret_key(SecretKey::from_bytes(&secret))
            .relay_mode(iroh::endpoint::RelayMode::Disabled)
            // Only the loopback address: the tables compare how many a peer has.
            .clear_ip_transports()
            .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .bind()
            .await
            .unwrap();
        endpoint.close().await;
        // Read before any node's clock is off.
        base_ms();
        Self {
            node: Node::new_test_node_from_endpoint(
                NodeRole::Worker,
                endpoint,
                SecretKey::from_bytes(&secret),
            ),
            key: ed25519_dalek::SigningKey::from_bytes(&secret),
            old,
            clock_ms: 0,
            _clock: ClockReset,
        }
    }

    fn id(&self) -> EndpointId {
        self.node.id()
    }

    fn use_clock(&self) {
        test_clock::set_node_offset_ms(self.clock_ms);
    }

    /// Takes out what v0.81.0 doesn't send.
    fn as_old(&self, mut outbound: OutboundGossip) -> OutboundGossip {
        outbound.peer_index = None;
        for wire in &mut outbound.signed_records {
            let record =
                VerifiedRecord::verify(NODE_RECORD, &wire.signed, &wire.signature).unwrap();
            if record.endpoint_id() != self.id() {
                continue;
            }
            let mut body = NodeRecord::decode(record.body()).unwrap();
            body.subprotocols
                .retain(|marker| marker.name != mesh_llm_protocol::COMPACT_GOSSIP_SUBPROTOCOL);
            let header = record.header();
            let record = VerifiedRecord::sign(
                NODE_RECORD,
                &self.key,
                header.seq,
                header.issued_at_unix_ms,
                &body.encode_to_vec(),
            );
            wire.signed = record.signed_bytes().to_vec();
            wire.signature = record.signature().to_vec();
        }
        outbound
    }

    async fn first_frame(&self, remote: EndpointId) -> OutboundGossip {
        if !self.old {
            return self.node.collect_first_gossip(remote).await;
        }
        // As it is without the index: every copy, or only the own entry for a
        // peer that isn't admitted where peers are screened.
        self.as_old(if self.node.may_receive_mesh_data(remote).await {
            self.node.collect_outbound_gossip().await
        } else {
            self.node.collect_own_outbound_gossip().await
        })
    }

    fn readable(&self, frame: &[u8]) -> Vec<u8> {
        let mut decoded = crate::proto::node::GossipFrame::decode(frame).unwrap();
        if self.old {
            decoded.peer_index = None;
        }
        decoded.encode_to_vec()
    }

    /// The responder's side: the reply, and how much of it `remote` got.
    async fn answer(&self, remote: EndpointId, frame: &[u8]) -> (Vec<u8>, ReplyScope) {
        self.use_clock();
        let node = &self.node;
        let (mut first, theirs) = node
            .receive_first_gossip(remote, 1, V1, &self.readable(frame))
            .await
            .unwrap();
        let mut scope = node.reply_scope(remote).await;
        let reply = if scope != ReplyScope::NotAdmitted {
            first.limit_to(scope);
            let reply = node.collect_gossip_reply(remote, scope, theirs).await;
            node.apply_first_gossip(remote, first).await.unwrap();
            reply
        } else {
            node.apply_first_gossip(remote, first).await.unwrap();
            scope = node.reply_scope(remote).await;
            node.collect_gossip_reply(remote, scope, theirs).await
        };
        let reply = if self.old { self.as_old(reply) } else { reply };
        (encode(node, &reply, remote), scope)
    }

    async fn knows(&self, id: EndpointId) -> bool {
        self.node.state.lock().await.peers.contains_key(&id)
    }
}

fn encode(sender: &Node, outbound: &OutboundGossip, remote: EndpointId) -> Vec<u8> {
    let keys = sender.plugin_keys.own_announced();
    crate::protocol::encode_gossip_payload(
        outbound,
        sender.id(),
        &keys,
        &sender.gossip_encoder,
        remote,
    )
    .unwrap()
}

/// What went over the wire in one exchange.
struct Frames {
    first: Vec<u8>,
    reply: Vec<u8>,
    scope: ReplyScope,
    /// Sent after the reply, and not delivered by `exchange_without_push`.
    push: Option<Vec<u8>>,
}

async fn exchange(initiator: &SimNode, responder: &SimNode) -> Frames {
    let frames = exchange_without_push(initiator, responder).await;
    if let Some(push) = &frames.push {
        responder.use_clock();
        responder
            .node
            .receive_push(initiator.id(), V1, push, frames.scope)
            .await
            .unwrap();
    }
    frames
}

async fn exchange_without_push(initiator: &SimNode, responder: &SimNode) -> Frames {
    let (node, remote) = (&initiator.node, responder.id());
    initiator.use_clock();
    let outbound = initiator.first_frame(remote).await;
    let sent = outbound.peer_index.clone().filter(PeerIndex::is_complete);
    let first = encode(node, &outbound, remote);
    let (reply, scope) = responder.answer(initiator.id(), &first).await;

    initiator.use_clock();
    let (received, theirs) = node
        .receive_gossip_reply(remote, 1, V1, &initiator.readable(&reply))
        .await
        .unwrap();
    let push = match (&sent, &theirs) {
        (Some(sent), Some(theirs)) => node.collect_push(remote, sent, theirs).await,
        _ => None,
    };
    let push = push.map(|push| encode(node, &push, remote));
    node.apply_gossip_reply(remote, received, 5, false)
        .await
        .unwrap();
    if sent.is_some() && theirs.is_none() {
        let full = node.collect_full_gossip().await;
        let full = encode(node, &full, remote);
        responder.answer(initiator.id(), &full).await;
    }
    Frames {
        first,
        reply,
        scope,
        push,
    }
}

/// Lets `by` pass for these nodes. Stored instants move back, because they
/// can't be paused; the wall clock and Tokio's clock move forward.
async fn advance(nodes: &[SimNode], by: Duration) {
    for SimNode { node, .. } in nodes {
        for sim in nodes {
            node.gossip_reply_limiter.age_for_tests(sim.id(), by);
        }
    }
    move_instants(nodes, |at| {
        at.checked_sub(by).expect("the system clock is this old")
    })
    .await;
    test_clock::advance_ms(by.as_millis() as i64);
    tokio::time::advance(by).await;
}

async fn move_instants(nodes: &[SimNode], to: impl Fn(Instant) -> Instant) {
    let update = |at: &mut Instant| *at = to(*at);
    for SimNode { node, .. } in nodes {
        let mut state = node.state.lock().await;
        for peer in state.peers.values_mut() {
            update(&mut peer.last_seen);
            update(&mut peer.last_mentioned);
            peer.display_rtt
                .iter_mut()
                .for_each(|it| update(&mut it.observed_at));
            peer.propagated_latency
                .iter_mut()
                .for_each(|it| update(&mut it.received_at));
        }
        state.dead_peers.values_mut().for_each(update);
        state.departed_peers.values_mut().for_each(update);
    }
}

struct Peer {
    seed: u8,
    seq_age_ms: u64,
    model: &'static str,
}

/// A third party's signed record and the unsigned copy a relay adds to it.
type Relayed = (
    crate::proto::node::SignedNodeRecord,
    (EndpointAddr, PeerAnnouncement),
);

fn third_party(peer: Peer, edit: impl Fn(&mut NodeRecord)) -> Relayed {
    let mut body = NodeRecord {
        role: crate::proto::node::NodeRole::Worker as i32,
        version: crate::VERSION.to_string(),
        serving_models: vec![peer.model.to_string()],
        hosted_models: vec![peer.model.to_string()],
        ..Default::default()
    };
    edit(&mut body);
    let id = test_endpoint_id(peer.seed);
    let unsigned = crate::protocol::node_record::node_record_to_local(id, &body, None).unwrap();
    let issued_at = base_ms() - peer.seq_age_ms;
    let record = VerifiedRecord::sign(
        NODE_RECORD,
        &signing_key(peer.seed),
        issued_at,
        issued_at,
        &body.encode_to_vec(),
    );
    let signed = crate::proto::node::SignedNodeRecord {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
        hop: None,
    };
    (signed, unsigned)
}

thread_local! {
    static BASE_MS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// One reading of the clock per test, so that records made apart are equal.
fn base_ms() -> u64 {
    if BASE_MS.get() == 0 {
        BASE_MS.set(current_time_unix_ms());
    }
    BASE_MS.get()
}

/// Tests may share a thread, so the clock is put back with the nodes.
struct ClockReset;

impl Drop for ClockReset {
    fn drop(&mut self) {
        BASE_MS.set(0);
        test_clock::reset();
    }
}

fn owner() -> OwnerKeypair {
    OwnerKeypair::from_bytes(&[0x31; 32], &[0x32; 32]).unwrap()
}

fn attestation(id: EndpointId, valid_ms: u64) -> crate::crypto::SignedNodeOwnership {
    let expires = base_ms() + valid_ms;
    sign_node_ownership(&owner(), id.as_bytes(), expires, None, None).unwrap()
}

fn owned(body: &mut NodeRecord, seed: u8, valid_ms: u64) {
    let mut ann = test_announcement(None);
    ann.addr = test_addr(seed);
    ann.owner_attestation = Some(attestation(ann.addr.id, valid_ms));
    body.owner_attestation = crate::protocol::local_ann_to_proto_ann(&ann).owner_attestation;
}

/// Puts these nodes into a mesh that requires signed gossip. Returns what each
/// member of it puts into its record.
async fn require_signed_gossip(nodes: &[SimNode]) -> impl Fn(&mut NodeRecord) + use<> {
    let mut policy = requirement_policy_without_release_attestation();
    policy.requirements.require_signed_gossip = true;
    for sim in nodes {
        install_requirement_policy(&sim.node, &policy)
            .await
            .unwrap();
    }
    let mesh_id = policy.policy_derived_mesh_id().unwrap();
    let policy_hash = policy.canonical_hash_hex().unwrap();
    move |body| {
        body.mesh_id.clone_from(&mesh_id);
        body.mesh_policy_hash.clone_from(&policy_hash);
    }
}

fn worker(seed: u8, seq_age_ms: u64, model: &'static str) -> Relayed {
    third_party(
        Peer {
            seed,
            seq_age_ms,
            model,
        },
        |_| {},
    )
}

async fn relay_to(node: &SimNode, relay_seed: u8, peers: Vec<Relayed>) {
    node.use_clock();
    let (signed, mut unsigned): (Vec<_>, Vec<_>) = peers.into_iter().unzip();
    // Some of these nodes let only owned peers in.
    let (addr, mut relay) = unsigned_worker(relay_seed, "relay-model");
    relay.owner_attestation = Some(attestation(addr.id, 86_400_000));
    unsigned.push((addr, relay));
    receive(&node.node, relay_seed, unsigned, signed).await;
}

/// The peer table without exact times and relayed latency estimates. Ages are
/// in steps of 50 seconds, so a mention in the last exchange shows.
async fn table(sim: &SimNode, epoch: Instant) -> BTreeMap<String, String> {
    let state = sim.node.state.lock().await;
    let mut table: BTreeMap<_, _> = state
        .peers
        .iter()
        .map(|(id, peer)| {
            let ages = [peer.last_seen, peer.last_mentioned].map(|at| at.elapsed().as_secs() / 50);
            let cache = peer
                .cache_affinity
                .as_ref()
                .map(|cache| (cache.epoch, cache.entries.len()));
            let owner = &peer.owner_summary.status;
            let addresses = peer.addr.addrs.len();
            let peer = PeerInfo {
                // The two nodes listen on other ports in each run.
                addr: EndpointAddr::new(peer.id),
                last_seen: epoch,
                last_mentioned: epoch,
                display_rtt: None,
                propagated_latency: None,
                cache_affinity: None,
                first_joined_mesh_ts: None,
                // These hold a random certificate id.
                owner_attestation: None,
                owner_summary: OwnershipSummary::default(),
                ..peer.clone()
            };
            (
                id.to_string(),
                format!("{ages:?} {addresses} {cache:?} {owner:?} {peer:?}"),
            )
        })
        .collect();
    for (name, ids) in [
        ("dead", &state.dead_peers),
        ("departed", &state.departed_peers),
    ] {
        let mut ids: Vec<_> = ids.keys().map(ToString::to_string).collect();
        ids.sort();
        table.insert(name.into(), ids.join(" "));
    }
    table
}

/// Makes `sim` hold a record, whatever its clock says.
async fn hold(sim: &SimNode, sender: EndpointId, record: VerifiedRecord) {
    let mut state = sim.node.state.lock().await;
    let _ = state
        .node_records
        .admit_verified(sim.id(), sender, record, (), base_ms());
}

fn as_idle_client(body: &mut NodeRecord) {
    body.role = crate::proto::node::NodeRole::Client as i32;
    body.serving_models.clear();
    body.hosted_models.clear();
}

/// Both nodes hold the record of this hostname-less client, but only the first
/// one has met it.
async fn meet_idle_client([a, b]: &[SimNode; 2], (signed, (addr, ann)): Relayed) {
    let id = addr.id;
    a.use_clock();
    a.node.add_peer(id, addr, &ann, Some(1)).await;
    a.node.update_peer_rtt(id, 7).await;
    for sim in [a, b] {
        let record =
            VerifiedRecord::verify(NODE_RECORD, &signed.signed, &signed.signature).unwrap();
        hold(sim, test_endpoint_id(0x30), record).await;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Case {
    strict: bool,
    /// Only nodes of one owner are allowed.
    owned: bool,
    responder_clock_ms: i64,
    /// The node with the wrong clock starts the exchange.
    swapped: bool,
}

/// Puts both nodes under one owner and lets no other in.
async fn require_owner(pair: &mut [SimNode; 2]) {
    let owner = owner();
    for sim in pair {
        let id = sim.id();
        sim.node.trust_policy = TrustPolicy::RequireOwned;
        let mut trusted = sim.node.trust_store.lock().await;
        trusted.add_trusted_owner(owner.owner_id(), None);
        *sim.node.owner_attestation.lock().await = Some(attestation(id, 86_400_000));
    }
}

/// Makes a peer's records from its seed, their age, its model, and an edit.
type Member<'a> = dyn Fn(u8, u64, &'static str, &dyn Fn(&mut NodeRecord)) -> Relayed + 'a;

/// What each of two nodes knows about third parties.
fn different_records(member: &Member<'_>) -> [Vec<Relayed>; 2] {
    let worker = |seed, seq_age_ms, model| member(seed, seq_age_ms, model, &|_| {});
    let owned_worker =
        |seed, valid_ms| member(seed, 0, "owned", &|body| owned(body, seed, valid_ms));
    let shared = vec![
        worker(0x20, 0, "same"),
        worker(0x26, 0, "dead-at-b"),
        worker(0x27, 0, "departed-at-b"),
        owned_worker(0x29, 86_400_000),
        // Accepted now, and refused by the time of the last exchange.
        owned_worker(0x2a, 50_000),
    ];
    let mut at_a = shared.clone();
    at_a.extend([
        worker(0x21, 0, "newer-at-a"),
        worker(0x22, 90_000, "older-at-a"),
        worker(0x23, 0, "only-a"),
        worker(0x25, 0, "conflict-a"),
    ]);
    let mut at_b = shared;
    at_b.extend([
        worker(0x21, 90_000, "older-at-b"),
        worker(0x22, 0, "newer-at-b"),
        worker(0x24, 0, "only-b"),
        worker(0x25, 0, "conflict-b"),
    ]);
    [at_a, at_b]
}

/// Two nodes that know each other, with tables that differ in every way the
/// protocol distinguishes. Returns both tables after one more exchange.
async fn tables_after_an_exchange(
    case: Case,
    old: bool,
    epoch: Instant,
) -> ([BTreeMap<String, String>; 2], Frames) {
    let mut pair = [SimNode::new(1, old).await, SimNode::new(2, old).await];
    if case.owned {
        require_owner(&mut pair).await;
    }
    pair[1].clock_ms = case.responder_clock_ms;
    let strict = if case.strict {
        Some(require_signed_gossip(&pair).await)
    } else {
        None
    };
    let [a, b] = &pair;
    exchange(a, b).await;
    exchange(b, a).await;

    let member = |seed, seq_age_ms, model, edit: &dyn Fn(&mut NodeRecord)| {
        let peer = Peer {
            seed,
            seq_age_ms,
            model,
        };
        third_party(peer, |body| {
            edit(body);
            if let Some(strict) = &strict {
                strict(body);
            }
        })
    };
    let [at_a, at_b] = different_records(&member);
    relay_to(a, 0x30, at_a).await;
    relay_to(b, 0x31, at_b).await;
    meet_idle_client(&pair, member(0x28, 0, "", &as_idle_client)).await;
    {
        let mut state = b.node.state.lock().await;
        for seed in [0x26, 0x27] {
            state.peers.remove(&test_endpoint_id(seed));
        }
        let now = Instant::now();
        state.dead_peers.insert(test_endpoint_id(0x26), now);
        state.departed_peers.insert(test_endpoint_id(0x27), now);
    }
    advance(&pair, Duration::from_secs(100)).await;
    let [a, b] = &pair;
    let frames = if case.swapped {
        exchange(b, a).await
    } else {
        exchange(a, b).await
    };
    let tables = [table(a, epoch).await, table(b, epoch).await];
    (tables, frames)
}

/// Without the index, an older unsigned copy can replace what a node learned
/// more recently. Keeping the news is allowed. And where only signed descriptions
/// count, the initiator's news comes back to it only with a later exchange.
fn with_allowed_differences(expected: &str, actual: &str, name: &str, case: Case) -> String {
    let news = [("older-at-a", "newer-at-b"), ("older-at-b", "newer-at-a")];
    let Some((older, newer)) = news.into_iter().find(|(_, newer)| actual.contains(newer)) else {
        return expected.to_string();
    };
    let expected = expected.replace(older, newer);
    let initiator = if case.swapped { "b" } else { "a" };
    if case.strict && name == initiator && newer.ends_with(initiator) {
        // Mentioned 100 seconds ago instead of now.
        expected.replacen(", 0]", ", 2]", 1)
    } else {
        expected
    }
}

#[tokio::test(start_paused = true)]
#[serial] // Other tests change MESH_LLM_ARTIFACT_TRANSFER, which a node announces.
async fn an_exchange_with_the_index_leaves_the_same_tables_as_one_without() {
    let epoch = Instant::now();
    let clocks = [0, -30 * MINUTE_MS, -12 * MINUTE_MS, 120 * MINUTE_MS];
    let peers = |tables: &[BTreeMap<_, _>; 2]| tables.iter().map(BTreeMap::len).sum::<usize>();
    let mut differences = String::new();
    for (strict, owned) in [(false, false), (true, false), (false, true)] {
        // A strict mesh refuses a direct peer whose clock is this far off.
        for responder_clock_ms in clocks.into_iter().filter(|clock| !strict || *clock == 0) {
            for swapped in [false, true] {
                let case = Case {
                    strict,
                    owned,
                    responder_clock_ms,
                    swapped,
                };
                let (expected, full) = tables_after_an_exchange(case, true, epoch).await;
                let (actual, compact) = tables_after_an_exchange(case, false, epoch).await;
                for (name, expected, actual) in [
                    ("a", &expected[0], &actual[0]),
                    ("b", &expected[1], &actual[1]),
                ] {
                    assert_eq!(
                        expected.keys().collect::<Vec<_>>(),
                        actual.keys().collect::<Vec<_>>(),
                        "peers of {name}, {case:?}"
                    );
                    for (id, expected) in expected {
                        let actual = &actual[id];
                        let expected = with_allowed_differences(expected, actual, name, case);
                        if &expected != actual {
                            differences += &format!(
                                "{id} at {name}, {case:?}\nwithout: {expected}\nwith: {actual}\n"
                            );
                        }
                    }
                }
                assert!(peers(&actual) > 10, "{case:?}");
                if responder_clock_ms == 0 && !owned {
                    assert!(compact.first.len() < full.first.len() / 2, "{case:?}");
                    assert!(compact.reply.len() < full.reply.len(), "{case:?}");
                    assert!(compact.push.is_some(), "{case:?}");
                }
            }
        }
    }
    assert!(differences.is_empty(), "{differences}");
}

/// A receiver may refuse a record that the sender accepted, as one from before
/// a limit was raised. The unsigned copy still describes the peer.
#[tokio::test(start_paused = true)]
async fn a_peer_whose_record_is_refused_is_still_mentioned() {
    for old in [true, false] {
        for refuser_starts in [true, false] {
            let pair = [SimNode::new(1, old).await, SimNode::new(2, old).await];
            let [holder, refuser] = &pair;
            exchange(holder, refuser).await;
            exchange(refuser, holder).await;
            let refused = VerifiedRecord::sign(
                NODE_RECORD,
                &signing_key(0x20),
                current_time_unix_ms(),
                current_time_unix_ms(),
                &[0xff],
            );
            for sim in &pair {
                relay_to(sim, 0x30, vec![worker(0x20, 90_000, "model")]).await;
            }
            hold(holder, test_endpoint_id(0x30), refused).await;
            refuser
                .node
                .state
                .lock()
                .await
                .node_records
                .remove(&test_endpoint_id(0x20));
            advance(&pair, Duration::from_secs(100)).await;
            let [holder, refuser] = &pair;
            if refuser_starts {
                exchange(refuser, holder).await;
            } else {
                exchange(holder, refuser).await;
            }
            let state = refuser.node.state.lock().await;
            let age = state.peers[&test_endpoint_id(0x20)]
                .last_mentioned
                .elapsed();
            assert!(age < Duration::from_secs(50), "old: {old}, age: {age:?}");
        }
    }
}

/// Usually, the other node has yet to hear the news. But a peer that restarted
/// with an earlier clock signs newer content with a lower sequence, which its
/// own neighbors accept and others can't.
#[tokio::test(start_paused = true)]
async fn an_older_copy_replaces_news_only_once_the_news_had_time_to_travel() {
    let id = test_endpoint_id(0x20);
    // Nobody knows how long a record from the future has been out.
    for (clock_ahead_ms, seconds, model) in [
        (0, 60, "before-restart"),
        (0, 210, "after-restart"),
        (540_000, 60, "after-restart"),
    ] {
        let now = base_ms();
        BASE_MS.set(now + clock_ahead_ms);
        let before = worker(0x20, 0, "before-restart");
        BASE_MS.set(now);
        let after = worker(0x20, 90_000, "after-restart");
        let pair = acquainted_pair().await;
        let [far, neighbor] = &pair;
        relay_to(far, 0x30, vec![before]).await;
        advance(&pair, Duration::from_secs(seconds - 50)).await;
        let record =
            VerifiedRecord::verify(NODE_RECORD, &after.0.signed, &after.0.signature).unwrap();
        hold(neighbor, id, record).await;
        relay_to(neighbor, 0x31, vec![after]).await;
        advance(&pair, Duration::from_secs(50)).await;

        exchange(far, neighbor).await;

        assert!(last_mentioned(far, 0x20).await < Duration::from_secs(50));
        let state = far.node.state.lock().await;
        assert_eq!(state.peers[&id].serving_models, [model], "{seconds} s");
    }
}

/// The throughput in this node's own signed record, and the record's sequence.
async fn signed_throughput(sim: &SimNode) -> (Vec<u64>, u64) {
    sim.use_clock();
    let own = sim.node.collect_own_outbound_gossip().await;
    let [own] = own.signed_records.as_slice() else {
        panic!("one record");
    };
    let record = VerifiedRecord::verify(NODE_RECORD, &own.signed, &own.signature).unwrap();
    let body = NodeRecord::decode(record.body()).unwrap();
    let samples = body.throughput.iter().map(|hint| hint.throughput_samples);
    (samples.collect(), record.header().seq)
}

fn serve_request(sim: &SimNode) {
    use crate::network::metrics::{AttemptOutcome, AttemptTarget};
    sim.node.routing_metrics.record_attempt(
        Some("model"),
        AttemptTarget::Local("127.0.0.1:9337".into()),
        Duration::from_millis(1),
        Duration::from_secs(1),
        AttemptOutcome::Success,
        Some(100),
    );
}

/// Other nodes refuse a record from the future until its time comes.
#[tokio::test(start_paused = true)]
async fn a_busy_node_whose_clock_went_back_replaces_its_record_from_the_future() {
    let mut busy = SimNode::new(1, false).await;
    busy.node.set_hosted_models(vec!["model".into()]).await;
    serve_request(&busy);
    busy.clock_ms = 7_200_000;
    let (samples, ahead) = signed_throughput(&busy).await;
    assert_eq!(samples, [1]);

    busy.clock_ms = 0;
    serve_request(&busy);

    let (samples, seq) = signed_throughput(&busy).await;
    assert_eq!(samples, [2]);
    assert!(seq > ahead);
}

#[tokio::test(start_paused = true)]
#[serial] // Other tests change MESH_LLM_ARTIFACT_TRANSFER, which a node announces.
async fn a_busy_node_signs_new_throughput_once_a_minute_and_other_changes_at_once() {
    let nodes = [SimNode::new(1, false).await];
    let [busy] = &nodes;
    busy.node.set_hosted_models(vec!["model".into()]).await;
    serve_request(busy);
    let (samples, first) = signed_throughput(busy).await;
    assert_eq!(samples, [1]);

    serve_request(busy);
    advance(&nodes, Duration::from_secs(50)).await;
    assert_eq!(signed_throughput(busy).await, (vec![1], first));
    let unsigned = busy.node.collect_own_outbound_gossip().await.announcements;
    assert_eq!(
        unsigned[0].advertised_model_throughput[0].throughput_samples,
        2
    );

    advance(&nodes, Duration::from_secs(10)).await;
    let (samples, second) = signed_throughput(busy).await;
    assert_eq!(samples, [2]);
    assert!(second > first);

    serve_request(busy);
    busy.node.set_serving_models(vec!["other".into()]).await;
    let (samples, third) = signed_throughput(busy).await;
    assert_eq!(samples, [3], "a change to anything else is signed at once");
    assert!(third > second);
}

async fn acquainted_pair() -> [SimNode; 2] {
    let pair = [SimNode::new(1, false).await, SimNode::new(2, false).await];
    exchange(&pair[0], &pair[1]).await;
    exchange(&pair[1], &pair[0]).await;
    pair
}

/// In a large mesh, most exchanges are between nodes that know each other only
/// through relays. They must not leave a third party without a mention.
#[tokio::test(start_paused = true)]
async fn the_first_exchange_of_two_nodes_mentions_the_peers_that_both_hold() {
    let pair = [SimNode::new(1, false).await, SimNode::new(2, false).await];
    let [a, b] = &pair;
    for (sim, other) in [(a, b), (b, a)] {
        other.use_clock();
        let own = other.node.collect_own_outbound_gossip().await;
        let (signed, ann) = (own.signed_records[0].clone(), own.announcements[0].clone());
        let other = (signed, (ann.addr.clone(), ann));
        relay_to(sim, 0x30, vec![other, worker(0x20, 0, "third-party")]).await;
    }
    advance(&pair, Duration::from_secs(100)).await;
    for (sim, other) in [(a, b), (b, a)] {
        let state = sim.node.state.lock().await;
        assert!(!state.peers[&other.id()].is_admitted(), "never met");
    }

    let frames = exchange(a, b).await;

    for frame in [&frames.first, &frames.reply] {
        let frame = crate::proto::node::GossipFrame::decode(frame.as_slice()).unwrap();
        assert_eq!(frame.signed_records.len(), 1, "only the sender's own");
    }
    assert!(frames.push.is_none());
    for sim in &pair {
        assert!(last_mentioned(sim, 0x20).await < Duration::from_secs(50));
    }
}

async fn last_mentioned(sim: &SimNode, seed: u8) -> Duration {
    let state = sim.node.state.lock().await;
    state.peers[&test_endpoint_id(seed)]
        .last_mentioned
        .elapsed()
}

/// A client without a hostname stays only while somebody measures it directly.
#[tokio::test(start_paused = true)]
async fn an_entry_carries_the_senders_own_measurement() {
    let pair = acquainted_pair().await;
    let client = Peer {
        seed: 0x28,
        seq_age_ms: 0,
        model: "",
    };
    meet_idle_client(&pair, third_party(client, as_idle_client)).await;
    let [a, b] = &pair;

    // The first exchange brings `b` the copies.
    exchange(a, b).await;
    let frames = exchange(a, b).await;

    assert!(frames.push.is_none(), "the entry was all that `b` got");
    let state = b.node.state.lock().await;
    let client = state.peers.get(&test_endpoint_id(0x28)).expect("kept");
    assert_eq!(client.propagated_latency.as_ref().unwrap().latency_ms, 7);
}

/// Two nodes of a strict mesh that know a third. The first holds a newer record.
async fn strict_pair_with_news(old: bool) -> [SimNode; 2] {
    let pair = [SimNode::new(1, old).await, SimNode::new(2, old).await];
    let member = require_signed_gossip(&pair).await;
    let [a, b] = &pair;
    exchange(a, b).await;
    exchange(b, a).await;
    for (sim, seq_age_ms) in [(a, 0), (b, 90_000)] {
        let peer = Peer {
            seed: 0x20,
            seq_age_ms,
            model: "leaves",
        };
        relay_to(sim, 0x30, vec![third_party(peer, &member)]).await;
    }
    pair
}

/// A record stays stored when its peer is gone. An older entry about that peer is
/// no mention.
#[tokio::test(start_paused = true)]
async fn an_older_entry_in_a_reply_does_not_bring_a_peer_back() {
    let id = test_endpoint_id(0x20);
    for old in [true, false] {
        let [a, b] = strict_pair_with_news(old).await;
        a.node.state.lock().await.peers.remove(&id);

        exchange(&a, &b).await;

        assert!(b.knows(id).await && !a.knows(id).await, "old: {old}");
    }
}

/// In a strict mesh, an older record is no mention, and neither is its entry. So a
/// peer that left expires, even if another node keeps repeating the entry.
#[tokio::test(start_paused = true)]
async fn an_older_entry_does_not_keep_a_peer_that_left() {
    let id = test_endpoint_id(0x20);
    let minute = Duration::from_secs(60);
    for said_goodbye in [false, true] {
        let pair = strict_pair_with_news(false).await;
        let [a, b] = &pair;
        b.use_clock();
        let mut older = b.first_frame(a.id()).await;
        advance(&pair, minute).await;
        hostile::replay(b, a, &mut older).await;
        let age = last_mentioned(a, 0x20).await;
        assert!(age >= minute, "{age:?}");

        if said_goodbye {
            let reason = crate::mesh::operational_logging::MeshPeerRemovalReason::CleanShutdown;
            a.node.handle_peer_death_with_reason(id, reason).await;
        }
        for minutes in 2..=10 {
            advance(&pair, minute).await;
            hostile::replay(b, a, &mut older).await;
            if said_goodbye {
                // `b` also sends the older record itself.
                exchange(b, a).await;
                exchange(a, b).await;
                assert!(!a.knows(id).await, "back after {minutes} minutes");
            }
            a.node.prune_stale_heartbeat_peers().await;
            a.node.gc_heartbeat_state().await;
        }
        assert!(!a.knows(id).await, "said goodbye: {said_goodbye}");
    }
}

/// The push can get lost, and the other node may refuse the newer record. So its
/// older entry counts for nothing until it lists that record itself.
#[tokio::test(start_paused = true)]
async fn news_comes_back_as_a_mention_only_once_it_arrived() {
    let minute = Duration::from_secs(60);
    let pair = strict_pair_with_news(false).await;
    let [a, b] = &pair;
    advance(&pair, minute).await;

    exchange_without_push(a, b).await;
    assert!(last_mentioned(a, 0x20).await >= minute);
    exchange(a, b).await;
    assert!(last_mentioned(a, 0x20).await >= minute);

    exchange(a, b).await;
    assert!(last_mentioned(a, 0x20).await < Duration::from_secs(50));
}

#[tokio::test(start_paused = true)]
async fn nodes_with_the_same_news_send_only_their_own_records() {
    let pair = acquainted_pair().await;
    for sim in &pair {
        relay_to(sim, 0x30, vec![worker(0x20, 0, "third-party")]).await;
    }
    advance(&pair, Duration::from_secs(60)).await;
    let [a, b] = &pair;

    let frames = exchange(a, b).await;

    for frame in [&frames.first, &frames.reply] {
        let frame = crate::proto::node::GossipFrame::decode(frame.as_slice()).unwrap();
        assert_eq!(frame.signed_records.len(), 1);
        let listed = frame.peer_index.unwrap().len();
        assert_eq!(listed, 1 + 64, "the third party, and not the reader");
    }
    assert!(frames.push.is_none());
    assert!(last_mentioned(a, 0x20).await < Duration::from_secs(50));
    assert!(last_mentioned(b, 0x20).await < Duration::from_secs(50));
}

#[tokio::test(start_paused = true)]
async fn a_cache_record_travels_without_its_unchanged_node_record() {
    let pair = acquainted_pair().await;
    let [a, b] = &pair;
    for (sim, epoch, seq) in [(b, 1, 100_000), (a, 2, 200_000)] {
        sim.use_clock();
        receive_frame(
            &sim.node,
            0x30,
            InboundGossip {
                announcements: Vec::new(),
                signed_records: vec![worker(0x20, 0, "model").0],
                signed_cache_affinity: vec![signed_cache_affinity(0x20, seq, "model", epoch)],
                peer_index: None,
            },
        )
        .await;
    }
    assert_eq!(cache_epoch(&b.node, 0x20).await, Some(1));

    let frames = exchange(a, b).await;

    assert_eq!(cache_epoch(&b.node, 0x20).await, Some(2));
    let push = crate::proto::node::GossipFrame::decode(frames.push.unwrap().as_slice()).unwrap();
    assert_eq!(push.signed_cache_affinity.len(), 1);
    assert!(
        push.signed_records
            .iter()
            .all(|record| !record.signed.starts_with(test_endpoint_id(0x20).as_bytes()))
    );
}
