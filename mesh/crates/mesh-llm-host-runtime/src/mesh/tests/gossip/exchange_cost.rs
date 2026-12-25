//! What gossip costs at mesh sizes that are too large for ordinary tests. It
//! prints measurements over loopback QUIC and only checks that they are sound.
//! Use a release build and one test per process, because peak memory is read
//! from the process. `minstr` is millions of instructions:
//!
//! ```text
//! ulimit -n 8192
//! MESH_GOSSIP_COST_PEERS=800 cargo test --release --locked -p mesh-llm-host-runtime \
//!     --lib exchange_cost::a_heartbeat -- --ignored --exact --nocapture
//! ```

use super::*;
use crate::proto::node::{GossipFrame, SignedCacheAffinity, SignedNodeRecord};
use crate::protocol::node_record::node_record_from_wire_ann;
use crate::protocol::{ControlProtocol, read_len_prefixed, write_len_prefixed};
use iroh::endpoint::Connection;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Barrier, Semaphore};

const ROUNDS: u32 = 5;
/// The receiver's quota for signed records of one sender starts anew.
const QUOTA_WINDOW: Duration = Duration::from_millis(10_500);

fn peer_count() -> u32 {
    std::env::var("MESH_GOSSIP_COST_PEERS").map_or(100, |count| count.parse().unwrap())
}

fn secret(index: u32) -> [u8; 32] {
    let mut bytes = [7u8; 32];
    bytes[..4].copy_from_slice(&index.to_le_bytes());
    bytes
}

/// What this process has used so far.
#[derive(Clone, Copy)]
struct Usage {
    cpu: Duration,
    /// Unlike time, these hardly depend on what else the machine does. Only
    /// macOS counts them for a process; 0 elsewhere.
    instructions: u64,
    peak_memory: u64,
}

fn usage() -> Usage {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage` fills the struct it is given and keeps no pointer.
    let usage = unsafe {
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()), 0);
        usage.assume_init()
    };
    let time = |at: libc::timeval| {
        Duration::from_secs(at.tv_sec as u64) + Duration::from_micros(at.tv_usec as u64)
    };
    Usage {
        cpu: time(usage.ru_utime) + time(usage.ru_stime),
        instructions: instructions(),
        peak_memory: usage.ru_maxrss as u64 * if cfg!(target_os = "macos") { 1 } else { 1024 },
    }
}

#[cfg(target_os = "macos")]
fn instructions() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: the flavor names the struct that the call fills.
    unsafe {
        let buffer = usage.as_mut_ptr().cast();
        let pid = std::process::id() as libc::c_int;
        assert_eq!(libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, buffer), 0);
        usage.assume_init().ri_instructions
    }
}

#[cfg(not(target_os = "macos"))]
fn instructions() -> u64 {
    0
}

/// The signed description of a peer that serves one model.
struct Description {
    node: Vec<u8>,
    cache: Vec<u8>,
}

async fn description(template: &Node) -> Description {
    let mut ann = template.collect_own_outbound_gossip().await.announcements[0].clone();
    let model = "Qwen3-8B-Q4_K_M";
    ann.hostname = Some("workstation-17.local".into());
    ann.gpu_name = Some("NVIDIA GeForce RTX 4090".into());
    ann.serving_models = vec![model.into()];
    ann.hosted_models = Some(vec![model.into()]);
    ann.served_model_descriptors =
        crate::mesh::infer_remote_served_descriptors(model, &ann.serving_models, None);
    let wire = crate::protocol::local_ann_to_proto_ann(&ann);
    let mut body = node_record_from_wire_ann(&wire, &ann.addr);
    // Three addresses and the mesh ids that a joined node publishes.
    body.addrs = (0..3).flat_map(|_| body.addrs.first().cloned()).collect();
    body.mesh_id = "b".repeat(64);
    body.mesh_policy_hash = "c".repeat(64);
    body.subprotocols.push(crate::proto::node::MeshSubprotocol {
        name: "compact-gossip".into(),
        major: 1,
        features: Vec::new(),
    });
    Description {
        node: body.encode_to_vec(),
        cache: wire.cache_affinity.unwrap().encode_to_vec(),
    }
}

fn signed_node(index: u32, seq: u64, body: &[u8]) -> SignedNodeRecord {
    let key = ed25519_dalek::SigningKey::from_bytes(&secret(index));
    let record = VerifiedRecord::sign(NODE_RECORD, &key, seq, seq, body);
    SignedNodeRecord {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
        hop: None,
    }
}

fn signed_cache(index: u32, seq: u64, body: &[u8]) -> SignedCacheAffinity {
    let key = ed25519_dalek::SigningKey::from_bytes(&secret(index));
    let record = VerifiedRecord::sign(CACHE_AFFINITY_RECORD, &key, seq, seq, body);
    SignedCacheAffinity {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
    }
}

/// Gives `node` new records of these peers through a relay it then forgets.
async fn learn(node: &Node, peers: std::ops::Range<u32>, seq: u64, description: &Description) {
    for (relay, start) in peers.clone().step_by(1_000).enumerate() {
        let relay_id = test_endpoint_id(0xf0 - relay as u8);
        let chunk = start..peers.end.min(start + 1_000);
        let mut frame = crate::protocol::build_gossip_frame(&[], relay_id);
        for index in chunk {
            frame
                .signed_records
                .push(signed_node(index, seq, &description.node));
            frame
                .signed_cache_affinity
                .push(signed_cache(index, seq, &description.cache));
        }
        let inbound = crate::protocol::decode_gossip_frame(
            ControlProtocol::ProtoV1,
            relay_id,
            &frame.encode_to_vec(),
        )
        .unwrap();
        receive_frame(node, 0xf0 - relay as u8, inbound).await;
        node.state.lock().await.peers.remove(&relay_id);
    }
}

fn loopback(endpoint: &iroh::Endpoint) -> EndpointAddr {
    let sockets = endpoint.bound_sockets();
    let socket = sockets.into_iter().find(|addr| addr.is_ipv4()).unwrap();
    EndpointAddr::new(endpoint.id()).with_ip_addr(socket)
}

/// Two connected nodes that know each other and the same `peers`.
async fn acquainted_pair(
    peers: u32,
    seq: u64,
) -> (Node, Node, Connection, tokio::task::JoinHandle<()>) {
    let [a, b] = [
        Node::new_for_tests(NodeRole::Worker).await.unwrap(),
        Node::new_for_tests(NodeRole::Worker).await.unwrap(),
    ];
    let description = description(&a).await;
    for node in [&a, &b] {
        learn(node, 0..peers, seq, &description).await;
    }
    let accepting = b.clone();
    let listener = tokio::spawn(async move { accepting.accept_loop().await });
    b.start_accepting();
    let address = loopback(&b.endpoint);
    let connection = a
        .endpoint
        .connect(address, crate::protocol::ALPN_V1)
        .await
        .unwrap();
    for _ in 0..2 {
        a.initiate_gossip_inner(connection.clone(), b.id(), false)
            .await
            .unwrap();
        tokio::time::sleep(QUOTA_WINDOW).await;
    }
    (a, b, connection, listener)
}

async fn measure_heartbeats(peers: u32, changed_percent: u32) {
    let seq = current_time_unix_ms();
    let (a, b, connection, listener) = acquainted_pair(peers, seq).await;
    let description = description(&a).await;
    let (mut cpu, mut instructions, mut sent, mut received) = (Duration::ZERO, 0, 0, 0);
    for round in 1..=u64::from(ROUNDS) {
        let changed = peers * changed_percent / 100;
        learn(&b, 0..changed, seq + round, &description).await;
        b.gossip_reply_limiter.age_for_tests(
            a.id(),
            crate::mesh::gossip::reply_limit::FULL_REPLY_INTERVAL,
        );
        let usage_before = usage();
        let before = connection.stats();
        a.initiate_gossip_inner(connection.clone(), b.id(), false)
            .await
            .unwrap();
        // The responder still applies what it received, also on a busy machine.
        tokio::time::sleep(QUOTA_WINDOW).await;
        let after = connection.stats();
        let usage_after = usage();
        cpu += usage_after.cpu - usage_before.cpu;
        instructions += usage_after.instructions - usage_before.instructions;
        sent += after.udp_tx.bytes - before.udp_tx.bytes;
        received += after.udp_rx.bytes - before.udp_rx.bytes;
    }
    for node in [&a, &b] {
        assert_eq!(node.state.lock().await.peers.len(), peers as usize + 1);
    }
    println!(
        "HEARTBEAT peers={peers} changed={changed_percent}% cpu_ms={:.2} minstr={} sent={} received={} peak_mb={}",
        cpu.as_secs_f64() * 1_000.0 / f64::from(ROUNDS),
        instructions / 1_000_000 / u64::from(ROUNDS),
        sent / u64::from(ROUNDS),
        received / u64::from(ROUNDS),
        usage().peak_memory / 1_000_000,
    );
    a.close_endpoint().await;
    b.close_endpoint().await;
    listener.await.unwrap();
}

#[tokio::test]
#[ignore = "prints measurements for minutes; run it alone in a release build"]
async fn a_heartbeat() {
    for changed_percent in [0, 20] {
        measure_heartbeats(peer_count(), changed_percent).await;
    }
}

/// Waits until this process has next to nothing left to do. The last answers are
/// still being processed when their senders are done.
async fn idle() {
    loop {
        let before = usage().cpu;
        tokio::time::sleep(Duration::from_secs(1)).await;
        if usage().cpu - before < Duration::from_millis(100) {
            return;
        }
    }
}

/// One peer of the regossiping node. It answers with the frame that it got,
/// under its own name, once every other peer has received its first frame.
struct Responder {
    endpoint: iroh::Endpoint,
    own_record: SignedNodeRecord,
    all_received: Arc<Barrier>,
    replying: Arc<Semaphore>,
    /// The first responder keeps the frame and the others only its size.
    template: Arc<tokio::sync::OnceCell<GossipFrame>>,
    hub: EndpointId,
}

impl Responder {
    async fn answer(self, connection: Connection) -> usize {
        let (mut send, mut recv) = connection.accept_bi().await.unwrap();
        recv.read_exact(&mut [0]).await.unwrap();
        let bytes = read_len_prefixed(&mut recv).await.unwrap();
        let size = bytes.len();
        self.template
            .get_or_init(async || GossipFrame::decode(bytes.as_slice()).unwrap())
            .await;
        drop(bytes);
        self.all_received.wait().await;
        self.all_received.wait().await;

        let _permit = self.replying.acquire().await.unwrap();
        let id = self.endpoint.id();
        let mut reply = self.template.get().unwrap().clone();
        reply.sender_id = id.as_bytes().to_vec();
        reply.peers.retain(|peer| {
            peer.endpoint_id != self.hub.as_bytes() && peer.endpoint_id != id.as_bytes()
        });
        let mut own = test_announcement(None);
        own.addr = EndpointAddr::new(id);
        own.version = Some(crate::VERSION.into());
        reply
            .peers
            .push(crate::protocol::local_ann_to_proto_ann(&own));
        reply.signed_records.push(self.own_record);
        write_len_prefixed(&mut send, &reply.encode_to_vec())
            .await
            .unwrap();
        send.finish().unwrap();
        let _ = recv.read_to_end(usize::MAX).await;
        size
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "opens a connection per peer and prints measurements; run it alone in a release build"]
async fn a_regossip() {
    let peers = peer_count();
    let hub = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let description = description(&hub).await;
    let seq = current_time_unix_ms();
    learn(&hub, 0..peers, seq, &description).await;
    let all_received = Arc::new(Barrier::new(peers as usize + 1));
    let replying = Arc::new(Semaphore::new(32));
    let template = Arc::default();
    let mut responders = Vec::new();
    for index in 0..peers {
        let endpoint = iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
            .secret_key(SecretKey::from_bytes(&secret(index)))
            .alpns(vec![crate::protocol::ALPN_V1.to_vec()])
            .relay_mode(iroh::endpoint::RelayMode::Disabled)
            .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .bind()
            .await
            .unwrap();
        let address = loopback(&endpoint);
        let accepting = endpoint.clone();
        let accepted = tokio::spawn(async move { accepting.accept().await.unwrap().await });
        let connection = hub
            .endpoint
            .connect(address, crate::protocol::ALPN_V1)
            .await
            .unwrap();
        hub.state
            .lock()
            .await
            .connections
            .insert(endpoint.id(), connection);
        let responder = Responder {
            endpoint,
            own_record: signed_node(index, seq, &description.node),
            all_received: all_received.clone(),
            replying: replying.clone(),
            template: Arc::clone(&template),
            hub: hub.id(),
        };
        responders.push(tokio::spawn(
            responder.answer(accepted.await.unwrap().unwrap()),
        ));
    }

    let before = usage();
    let started = std::time::Instant::now();
    hub.regossip().await;
    all_received.wait().await;
    let waiting = usage();
    all_received.wait().await;
    let mut sent = 0;
    for responder in responders {
        sent += responder.await.unwrap();
    }
    idle().await;
    let after = usage();
    println!(
        "REGOSSIP peers={peers} secs={} cpu_ms={:.0} minstr={} first_frames={sent} peak_mb: before={} waiting={} after={}",
        started.elapsed().as_secs(),
        (after.cpu - before.cpu).as_secs_f64() * 1_000.0,
        (after.instructions - before.instructions) / 1_000_000,
        before.peak_memory / 1_000_000,
        waiting.peak_memory / 1_000_000,
        after.peak_memory / 1_000_000,
    );
    assert_eq!(hub.state.lock().await.peers.len(), peers as usize);
}
