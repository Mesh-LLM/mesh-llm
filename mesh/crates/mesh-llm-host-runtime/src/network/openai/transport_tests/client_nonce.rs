//! One nonce across nodes joined over real QUIC: the routing node, every node
//! it asks, and the client all see the same one, and a node takes the word of
//! an admitted peer, and of nobody else, that the peer minted it.
use super::duplicate_alias_repro::duplicate_peer;
use super::*;
use crate::plugin::selected_attempt_test_support::{AttemptProbe, PolicyDeny, policy_probe};
use serde_json::Value;
use std::sync::{Arc, Mutex, atomic::AtomicBool};

const MODEL: &str = "acme/chat:Q4_K_M";
const NONCE: &str = "11111111-1111-4111-8111-111111111111";
const NONCE_HEADER: &str = "x-capsule-client-nonce";
const ORIGIN_HEADER: &str = "x-capsule-nonce-origin";
const REPLY: &str = r#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
const CHUNK: &str = r#"{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}"#;

/// One node, the exchanges its plugin saw, and the request heads its backend
/// received.
struct Side {
    node: mesh::Node,
    probe: AttemptProbe,
    heads: Arc<Mutex<Vec<String>>>,
    backend: tokio::task::JoinHandle<()>,
    _tunnel: TunnelManager,
    _targets: watch::Sender<election::ModelTargets>,
    _config: tempfile::TempDir,
}

/// Answers a chat request whole, or streams until the caller leaves.
async fn answer_chat(mut stream: tokio::net::TcpStream, heads: Arc<Mutex<Vec<String>>>) {
    let mut request = Vec::new();
    while !request.ends_with(b"}") {
        if stream.read_buf(&mut request).await.unwrap_or(0) == 0 {
            return;
        }
    }
    let request = String::from_utf8(request).unwrap();
    let (head, body) = request.split_once("\r\n\r\n").unwrap();
    heads.lock().unwrap().push(head.to_owned());
    if !body.contains(r#""stream":true"#) {
        let answer = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{REPLY}",
            REPLY.len()
        );
        let _ = stream.write_all(answer.as_bytes()).await;
        return;
    }
    let head =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
    let frame = format!("data: {CHUNK}\n\n");
    let chunk = format!("{:x}\r\n{frame}\r\n", frame.len());
    let mut sent = stream.write_all(head.as_bytes()).await;
    while sent.is_ok() {
        sent = stream.write_all(chunk.as_bytes()).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

impl Side {
    async fn start(deny: Option<PolicyDeny>) -> Self {
        let (node, channels, config) = start_http_tunnel_test_node().await;
        let (probe, _) = policy_probe(None, false, deny.unwrap_or_default()).await;
        node.set_plugin_manager(probe.manager.clone()).await;
        node.set_hosted_models(vec![MODEL.to_owned()]).await;
        node.set_served_model_descriptors(vec![descriptor()]).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut targets = election::ModelTargets::default();
        let port = listener.local_addr().unwrap().port();
        targets.targets.insert(
            MODEL.to_owned(),
            vec![election::InferenceTarget::Local(port)],
        );
        let heads = Arc::<Mutex<Vec<String>>>::default();
        let received = heads.clone();
        let backend = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(answer_chat(stream, received.clone()));
            }
        });
        let (sender, receiver) = watch::channel(targets);
        let tunnel =
            TunnelManager::start(node.clone(), channels.rpc, channels.http, channels.stage)
                .await
                .unwrap();
        tunnel.set_http_ingress(receiver, AffinityRouter::new());
        node.start_accepting();
        Self {
            node,
            probe,
            heads,
            backend,
            _tunnel: tunnel,
            _targets: sender,
            _config: config,
        }
    }

    /// The headers of this node's one `exchange_finished` event.
    async fn terminal(&self) -> Value {
        tokio::time::timeout(Duration::from_secs(20), async {
            while self.probe.terminals.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the exchange ends");
        let terminals = self.probe.terminals.lock().unwrap();
        assert_eq!(terminals.len(), 1, "{terminals:#?}");
        terminals[0].clone()
    }

    /// Forgets what was seen so far.
    fn clear(&self) {
        self.probe.terminals.lock().unwrap().clear();
        self.heads.lock().unwrap().clear();
    }

    async fn stop(self) {
        self.node.close_endpoint().await;
        self.backend.abort();
    }
}

fn descriptor() -> mesh::ServedModelDescriptor {
    mesh::ServedModelDescriptor {
        identity: mesh::ServedModelIdentity {
            model_name: MODEL.to_owned(),
            ..Default::default()
        },
        metadata: Some(mesh::ServedModelMetadata {
            workload_class: Some(mesh::ModelWorkloadClass::CausalGeneration),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// A node that serves nothing itself, joined to `hosts`.
async fn gateway_to(hosts: &[&Side]) -> Side {
    let gateway = Side::start(None).await;
    for host in hosts {
        gateway
            .node
            .connect_to_peer(host.node.endpoint_addr_for_advertisement())
            .await
            .expect("join the host");
        let mut peer = duplicate_peer(host.node.id(), MODEL);
        peer.served_model_descriptors = vec![descriptor()];
        gateway.node.insert_test_peer(peer).await;
        host.node
            .insert_test_peer(duplicate_peer(gateway.node.id(), MODEL))
            .await;
    }
    gateway
}

fn chat(headers: &str, stream: bool) -> String {
    let body = serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
    })
    .to_string();
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

/// The head a local client of `gateway` gets for `raw`. It leaves right after.
async fn ask(gateway: &Side, hosts: &[&Side], raw: &str) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        MODEL.to_owned(),
        hosts
            .iter()
            .map(|host| election::InferenceTarget::Remote(host.node.id()))
            .collect(),
    );
    let (_targets, receiver) = watch::channel(targets);
    let proxy = tokio::spawn(crate::network::openai::ingress::api_proxy(
        gateway.node.clone(),
        port,
        receiver,
        Some(listener.into()),
        false,
        AffinityRouter::new(),
    ));
    let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    client.write_all(raw.as_bytes()).await.unwrap();
    let mut answer = Vec::new();
    while !answer.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
        let read = tokio::time::timeout(Duration::from_secs(20), client.read_buf(&mut answer));
        assert_ne!(read.await.expect("an answer").unwrap(), 0, "no head");
    }
    if raw.contains(r#""stream":true"#) {
        client.set_zero_linger().unwrap();
    } else {
        let read = client.read_to_end(&mut answer);
        let _ = tokio::time::timeout(Duration::from_secs(20), read).await;
    }
    drop(client);
    gateway.terminal().await;
    proxy.abort();
    let answer = String::from_utf8_lossy(&answer).into_owned();
    answer.split_once("\r\n\r\n").unwrap().0.to_owned()
}

fn values<'a>(head: &'a str, name: &str) -> Vec<&'a str> {
    head.lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(header, _)| header.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.trim())
        .collect()
}

/// The nonce and origin marker a terminal event names.
fn named(terminal: &Value) -> (String, Option<String>) {
    let header = |name: &str| terminal["headers"][name].as_str().map(str::to_owned);
    (
        header(NONCE_HEADER).unwrap_or_else(|| panic!("no nonce: {terminal}")),
        header(ORIGIN_HEADER),
    )
}

/// The nonce and origin marker an HTTP head carries.
fn carried(head: &str) -> (String, Option<String>) {
    let nonce = values(head, NONCE_HEADER);
    let origin = values(head, ORIGIN_HEADER);
    assert!(nonce.len() == 1 && origin.len() <= 1, "{head}");
    (nonce[0].to_owned(), origin.first().map(|v| (*v).to_owned()))
}

const MINTED: Option<&str> = Some("frontend");

/// What a client sends, and whether this mesh then has to mint the nonce. A
/// public origin marker counts for nothing, with or without a nonce.
fn client_headers() -> [(String, bool); 4] {
    [
        (String::new(), true),
        (format!("{NONCE_HEADER}: {NONCE}\r\n"), false),
        (
            format!("{NONCE_HEADER}: {NONCE}\r\n{ORIGIN_HEADER}: frontend\r\n"),
            false,
        ),
        (
            format!("{NONCE_HEADER}: not-a-nonce\r\n{ORIGIN_HEADER}: client\r\n"),
            true,
        ),
    ]
}

#[tokio::test]
async fn a_free_exchange_has_one_nonce_on_both_nodes_and_for_the_client() {
    let host = Side::start(None).await;
    let gateway = gateway_to(&[&host]).await;
    for stream in [false, true] {
        for (headers, minted) in client_headers() {
            let head = ask(&gateway, &[&host], &chat(&headers, stream)).await;
            assert!(head.starts_with("HTTP/1.1 200"), "{head}");
            let routed = gateway.terminal().await;
            let served = host.terminal().await;
            assert_eq!(
                served["requested_by_node_id"],
                gateway.node.id().to_string()
            );
            let nonce = named(&routed);
            assert_eq!(nonce.1.as_deref(), MINTED.filter(|_| minted), "{headers}");
            assert!(minted || nonce.0 == NONCE);
            assert_eq!(named(&served), nonce, "{headers}");
            assert_eq!(carried(&head), nonce, "{headers}");
            assert_eq!(carried(&host.heads.lock().unwrap()[0]), nonce, "{headers}");
            if stream {
                for terminal in [&routed, &served] {
                    assert_eq!(terminal["execution_outcome"], "client_cancelled");
                }
            }
            gateway.clear();
            host.clear();
        }
    }
    gateway.stop().await;
    host.stop().await;
}

/// Two hosts ask for payment, or only whichever is asked first does. The
/// routing node tries the other one either way.
#[tokio::test]
async fn a_paid_exchange_keeps_its_nonce_on_every_host_it_tries() {
    for first_only in [false, true] {
        let deny = PolicyDeny {
            at_received: true,
            status: Some(402),
            first_only: first_only.then(|| Arc::new(AtomicBool::new(true))),
            ..Default::default()
        };
        let hosts = [
            Side::start(Some(deny.clone())).await,
            Side::start(Some(deny)).await,
        ];
        let [one, two] = &hosts;
        let gateway = gateway_to(&[one, two]).await;
        let head = ask(&gateway, &[one, two], &chat("", false)).await;
        let status = if first_only { "200" } else { "402" };
        assert_eq!(head.split(' ').nth(1), Some(status), "{head}");
        let nonce = named(&gateway.terminal().await);
        assert_eq!(nonce.1.as_deref(), MINTED);
        assert_eq!(carried(&head), nonce);
        let mut statuses = Vec::new();
        for host in &hosts {
            let terminal = host.terminal().await;
            assert_eq!(named(&terminal), nonce);
            statuses.push(terminal["status"].as_u64().unwrap());
        }
        statuses.sort_unstable();
        assert_eq!(statuses, [if first_only { 200 } else { 402 }, 402]);
        gateway.stop().await;
        for host in hosts {
            host.stop().await;
        }
    }
}

/// What a peer may put on the tunnel. The first two are what a v0.81.0 node
/// sends for a nonce it minted and for one its client sent. A marker counts
/// only when it is the one known value, once, next to one usable nonce.
#[tokio::test]
async fn a_peers_marker_counts_only_when_it_is_unambiguous() {
    let host = Side::start(None).await;
    let peer = gateway_to(&[&host]).await;
    let nonce = format!("{NONCE_HEADER}: {NONCE}\r\n");
    let marker = format!("{ORIGIN_HEADER}: frontend\r\n");
    for (headers, known, origin) in [
        (format!("{nonce}{marker}"), true, MINTED),
        (nonce.clone(), true, None),
        (format!("{nonce}{ORIGIN_HEADER}: client\r\n"), true, None),
        (format!("{nonce}{marker}{marker}"), true, None),
        (format!("{nonce}{nonce}{marker}"), false, MINTED),
        (
            format!("{NONCE_HEADER}: not-a-nonce\r\n{marker}"),
            false,
            MINTED,
        ),
        (marker.clone(), false, MINTED),
    ] {
        let (mut send, mut recv) = peer.node.open_http_tunnel(host.node.id()).await.unwrap();
        send.write_all(chat(&headers, false).as_bytes())
            .await
            .unwrap();
        send.finish().unwrap();
        let answer = recv.read_to_end(64 * 1024).await.unwrap();
        let answer = String::from_utf8(answer).unwrap();
        let head = answer.split_once("\r\n\r\n").unwrap().0;
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        let served = named(&host.terminal().await);
        assert_eq!(served.0 == NONCE, known, "{headers}");
        assert_eq!(served.1.as_deref(), origin, "{headers}");
        assert_eq!(carried(&host.heads.lock().unwrap()[0]), served, "{headers}");
        assert_eq!(carried(head), served, "{headers}");
        host.clear();
    }

    // A caller with a key of its own that never joined the mesh is served, but
    // its marker counts for as little as any client's.
    let stranger = iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
        .relay_mode(iroh::endpoint::RelayMode::Disabled)
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
        .unwrap()
        .bind()
        .await
        .unwrap();
    let address = host.node.endpoint_addr_for_advertisement();
    let connection = stranger
        .connect(address, crate::protocol::ALPN_V1)
        .await
        .unwrap();
    let (mut send, mut recv) = connection.open_bi().await.unwrap();
    send.write_all(&[crate::protocol::STREAM_TUNNEL_HTTP])
        .await
        .unwrap();
    send.write_all(chat(&format!("{nonce}{marker}"), false).as_bytes())
        .await
        .unwrap();
    send.finish().unwrap();
    let answer = recv.read_to_end(64 * 1024).await.unwrap();
    assert!(answer.starts_with(b"HTTP/1.1 200"));
    let served = named(&host.terminal().await);
    assert_eq!(served, (NONCE.to_owned(), None));
    stranger.close().await;
    peer.stop().await;
    host.stop().await;
}
