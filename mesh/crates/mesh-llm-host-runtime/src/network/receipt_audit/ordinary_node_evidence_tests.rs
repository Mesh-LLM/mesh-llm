//! A node started the ordinary way (no scoped identity) keeps the evidence of
//! a failed audit and serves it to a granted plugin by the digest it reported,
//! and a node with no usable state directory keeps none.

use super::enforcement::{Subject, conclude_for};
use super::peer_text::Shown;
use super::test_support::{ASKED_ID, TOY_MODEL, client_key, toy_peer, toy_turn};
use super::verdict::{Proof, Verdict};
use crate::mesh;

fn failed() -> Verdict {
    Verdict::Failed {
        failures: vec![Shown::of("the toy failure")],
        proof: Proof::RefusedReceipt(Box::new(toy_turn(&client_key()).receipt)),
    }
}

#[cfg(unix)]
fn kept_files(state: &std::path::Path) -> Vec<std::path::PathBuf> {
    match std::fs::read_dir(state.join("receipt-evidence")) {
        Ok(entries) => entries.filter_map(|e| e.ok().map(|e| e.path())).collect(),
        Err(_) => Vec::new(),
    }
}

/// The node the host starts without a scoped identity, with its state under
/// a temporary home.
#[cfg(unix)]
async fn ordinary_node(config: &std::path::Path) -> mesh::Node {
    let relay_urls = Vec::new();
    let relay_auths = std::collections::HashMap::new();
    let (node, _channels) = mesh::Node::start(
        mesh::NodeRole::Client,
        mesh::RelayConfig {
            urls: &relay_urls,
            auths: &relay_auths,
            policy: mesh::RelayPolicy::Disabled,
        },
        mesh::QuicBindSelection {
            ip: Some(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)),
            port: Some(0),
        },
        Some(0.0),
        false,
        None,
        Some(config),
        crate::MeshRequirements::unrestricted(),
    )
    .await
    .expect("start an ordinary test node");
    node
}

/// The case the first acceptance test missed: with no scoped identity the
/// failed audit still keeps its evidence, reports the digest, and a granted
/// plugin fetches exactly those bytes by that digest.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ordinary_node_keeps_evidence_and_a_plugin_fetches_it_by_the_reported_digest() {
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncReadExt;
    let home = tempfile::tempdir().expect("home");
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::an_ordinary_node_keeps_evidence_and_a_plugin_fetches_it_by_the_reported_digest"
        ),
        "MESH_LLM_TEST_HOME",
        home.path().to_str().expect("utf-8 path"),
    ) {
        return;
    }
    // the child made its own `home`: the directory it was given is in the environment
    let home = std::path::PathBuf::from(std::env::var_os("MESH_LLM_TEST_HOME").expect("test home"));
    let node = ordinary_node(&home.join("startup.toml")).await;
    let state = node
        .receipt_evidence_dir
        .clone()
        .expect("a state directory");
    assert!(state.starts_with(&home), "{}", state.display());
    assert!(node.identity_state_dir.is_none());

    let subject = Subject::of(toy_peer(), ASKED_ID, TOY_MODEL);
    let outcome = conclude_for(&node, &subject, failed(), None);
    let digest = outcome
        .evidence_digest
        .expect("the failed audit reports a digest");
    let files = kept_files(&state);
    assert_eq!(files.len(), 1, "{files:?}");
    let kept = std::fs::read(&files[0]).expect("the kept file");
    assert_eq!(hex::encode(Sha256::digest(&kept)), digest);

    let config = home.join("granted.toml");
    std::fs::write(
        &config,
        "[[plugin]]\nname = \"audit-reader\"\nallow_receipt_evidence = true\n",
    )
    .expect("write config");
    *node.config_state.lock().await =
        crate::runtime::config_state::ConfigState::load(&config).expect("load config");
    let socket = home.join("evidence.sock");
    let listener = tokio::net::UnixListener::bind(&socket).expect("bind");
    // as the plugin SDK leaves it: the owner's alone
    std::fs::set_permissions(&socket, std::os::unix::fs::PermissionsExt::from_mode(0o600))
        .expect("chmod");
    let request = crate::plugin::proto::ReceiptEvidenceRequest {
        digest,
        stream_id: "evidence".into(),
        transport_kind: crate::plugin::proto::StreamTransportKind::StreamUnixSocket as i32,
        endpoint: socket.display().to_string(),
    };
    let reader = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).await.expect("read");
        bytes
    });
    let served = super::serve_receipt_evidence(&node, "audit-reader".into(), request)
        .await
        .expect("the granted plugin gets the evidence");
    let fetched = reader.await.expect("reader");
    assert_eq!(served.size_bytes, fetched.len() as u64);
    assert_eq!(fetched, kept, "the plugin holds exactly the kept file");
}

/// A node with no usable state directory keeps nothing and reports no digest:
/// nothing here depends on the process environment, the directory is given.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_node_whose_state_directory_cannot_be_written_keeps_no_evidence() {
    use std::os::unix::fs::PermissionsExt;
    let state = tempfile::tempdir().expect("state");
    std::fs::set_permissions(state.path(), std::fs::Permissions::from_mode(0o500))
        .expect("make the state directory read-only");
    if std::fs::create_dir(state.path().join("probe")).is_ok() {
        // the account can write anyway (root): the case cannot be built here
        return;
    }
    let mut node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .expect("a test node");
    node.receipt_evidence_dir = Some(state.path().to_path_buf());
    let subject = Subject::of(toy_peer(), ASKED_ID, TOY_MODEL);
    let outcome = conclude_for(&node, &subject, failed(), None);
    assert_eq!(outcome.evidence_digest, None);
    assert!(kept_files(state.path()).is_empty());
    std::fs::set_permissions(state.path(), std::fs::Permissions::from_mode(0o700))
        .expect("restore");
}

/// An isolated node (a test fixture, a membership node) resolves no
/// directory, so it keeps nothing and writes into no real home.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_isolated_node_keeps_no_evidence() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .expect("a test node");
    assert!(node.receipt_evidence_dir.is_none());
    let subject = Subject::of(toy_peer(), ASKED_ID, TOY_MODEL);
    let outcome = conclude_for(&node, &subject, failed(), None);
    assert_eq!(outcome.evidence_digest, None);
}
