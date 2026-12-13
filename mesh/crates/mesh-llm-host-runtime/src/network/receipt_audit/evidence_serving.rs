//! Serves the kept evidence of a failed audit to a plugin that asks for it by
//! digest (`ReceiptEvidenceRequest`).
//!
//! Evidence holds the audited turn's prompt token ids and activations, so:
//!
//! - the operator must have set `allow_receipt_evidence = true` for that
//!   plugin, read from the live config before the lookup and about every
//!   `GRANT_POLL` after it, so turning it off ends a transfer in flight;
//! - only the plugin's own connection name counts, never one in the request;
//! - nothing but a file the store itself kept is read, found by the digest of
//!   its bytes, and no path is ever sent to the plugin;
//! - one request per plugin at a time, and one deadline over lookup and
//!   transfer, so a stalled plugin cannot hold the node's disk or tasks.
//!
//! The plugin binds a side stream and names its endpoint; the host connects
//! and writes the file, so the plugin never learns where it is kept.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use tokio::io::AsyncReadExt;

use super::evidence_store::{EvidenceStore, LookupStop, OpenEvidence, is_digest};
use crate::mesh;
use crate::plugin::proto::{ErrorResponse, ReceiptEvidenceRequest, ReceiptEvidenceResponse};

/// How often the grant is re-read while a request runs.
const GRANT_POLL: Duration = Duration::from_millis(250);
/// The whole request: lookup, connection and transfer.
const REQUEST_DEADLINE: Duration = Duration::from_secs(10 * 60);
/// How long the plugin may take to accept the stream, and to take each chunk.
const STREAM_STEP_TIMEOUT: Duration = Duration::from_secs(30);
const CHUNK: usize = 256 * 1024;

/// What a request ended with, besides the evidence being sent.
enum Stop {
    Cancelled,
    Failed(String),
}

/// Answers a plugin's request for kept evidence: writes the file to the
/// plugin's side stream and returns its size once the last byte is written.
pub(crate) async fn serve_receipt_evidence(
    node: &mesh::Node,
    plugin_id: String,
    request: ReceiptEvidenceRequest,
) -> Result<ReceiptEvidenceResponse, ErrorResponse> {
    if !granted(node, &plugin_id).await {
        return Err(error(
            "receipt evidence is not granted to this plugin: the operator must set \
             allow_receipt_evidence = true for it",
        ));
    }
    if !is_digest(&request.digest) {
        return Err(error(
            "the digest must be 64 lowercase hex characters, the SHA-256 of the evidence",
        ));
    }
    let Some(_busy) = BusyGuard::take(&plugin_id) else {
        return Err(error(
            "a receipt evidence request is already running for this plugin",
        ));
    };
    let Some(store) = EvidenceStore::under(node.identity_state_dir.as_deref()) else {
        return Err(error("receipt evidence not found"));
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let watcher = tokio::spawn(watch(node.clone(), plugin_id, cancel.clone()));
    let result = serve(store, request, cancel).await;
    watcher.abort();
    match result {
        Ok(size_bytes) => Ok(ReceiptEvidenceResponse { size_bytes }),
        Err(Stop::Cancelled) => Err(error(
            "the receipt evidence transfer was stopped: the grant was revoked or the request \
             ran too long",
        )),
        Err(Stop::Failed(message)) => Err(error(message)),
    }
}

async fn serve(
    store: EvidenceStore,
    request: ReceiptEvidenceRequest,
    cancel: Arc<AtomicBool>,
) -> Result<u64, Stop> {
    let lookup_cancel = cancel.clone();
    let digest = request.digest.clone();
    let found = tokio::task::spawn_blocking(move || {
        store.open_by_digest(&digest, &|| !lookup_cancel.load(Ordering::Relaxed))
    })
    .await
    .map_err(|join| Stop::Failed(format!("evidence lookup failed: {join}")))?;
    let OpenEvidence { file, len } = match found {
        Ok(Some(found)) => found,
        Ok(None) => return Err(Stop::Failed("receipt evidence not found".into())),
        Err(LookupStop::Cancelled) => return Err(Stop::Cancelled),
        Err(LookupStop::Io(message)) => {
            return Err(Stop::Failed(format!("evidence lookup failed: {message}")));
        }
    };
    let mut stream = tokio::time::timeout(
        STREAM_STEP_TIMEOUT,
        crate::plugin::connect_side_stream(&request.endpoint, request.transport_kind),
    )
    .await
    .map_err(|_| Stop::Failed("the plugin did not accept the evidence stream".into()))?
    .map_err(|error| Stop::Failed(format!("evidence stream: {error}")))?;
    let mut file = tokio::fs::File::from_std(file);
    let mut chunk = vec![0u8; CHUNK];
    let mut sent = 0u64;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Stop::Cancelled);
        }
        let read = file
            .read(&mut chunk)
            .await
            .map_err(|error| Stop::Failed(format!("evidence read: {error}")))?;
        if read == 0 {
            break;
        }
        tokio::time::timeout(STREAM_STEP_TIMEOUT, stream.write_all(&chunk[..read]))
            .await
            .map_err(|_| Stop::Failed("the plugin stopped reading the evidence".into()))?
            .map_err(|error| Stop::Failed(format!("evidence stream: {error}")))?;
        sent += read as u64;
    }
    if sent != len {
        return Err(Stop::Failed(
            "the evidence file changed while it was sent".into(),
        ));
    }
    tokio::time::timeout(STREAM_STEP_TIMEOUT, stream.shutdown())
        .await
        .map_err(|_| Stop::Failed("the plugin stopped reading the evidence".into()))?
        .map_err(|error| Stop::Failed(format!("evidence stream: {error}")))?;
    Ok(sent)
}

/// Raises `cancel` when the grant is revoked or the deadline passes.
async fn watch(node: mesh::Node, plugin_id: String, cancel: Arc<AtomicBool>) {
    let deadline = tokio::time::Instant::now() + REQUEST_DEADLINE;
    loop {
        tokio::time::sleep(GRANT_POLL).await;
        if tokio::time::Instant::now() >= deadline || !granted(&node, &plugin_id).await {
            cancel.store(true, Ordering::Relaxed);
            return;
        }
    }
}

/// Whether the operator lets `plugin_id` fetch evidence, from the live config.
/// Only an explicit operator entry grants it: an installed package cannot.
async fn granted(node: &mesh::Node, plugin_id: &str) -> bool {
    plugin_may_fetch(node.config_state.lock().await.config(), plugin_id)
}

fn plugin_may_fetch(config: &crate::plugin::MeshConfig, plugin_id: &str) -> bool {
    config
        .plugins
        .iter()
        .any(|plugin| plugin.name == plugin_id && plugin.receipt_evidence_allowed())
}

fn error(message: impl Into<String>) -> ErrorResponse {
    ErrorResponse {
        code: rmcp::model::ErrorCode::INVALID_PARAMS.0,
        message: message.into(),
        data_json: String::new(),
    }
}

/// Holds a plugin's one request slot until dropped.
struct BusyGuard(String);

impl BusyGuard {
    fn take(plugin_id: &str) -> Option<Self> {
        let mut busy = busy().lock().ok()?;
        busy.insert(plugin_id.to_owned())
            .then(|| Self(plugin_id.to_owned()))
    }
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        if let Ok(mut busy) = busy().lock() {
            busy.remove(&self.0);
        }
    }
}

fn busy() -> &'static Mutex<HashSet<String>> {
    static BUSY: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    BUSY.get_or_init(Mutex::default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn kept(state: &std::path::Path, payload: &str, time: u64) -> (EvidenceStore, String) {
        let store = EvidenceStore::under(Some(state)).unwrap();
        let peer = iroh::EndpointId::from(iroh::SecretKey::from_bytes(&[1; 32]).public());
        let kept = store.keep(&peer, "receipt", &payload, time).unwrap();
        (store, kept.sha256)
    }

    #[cfg(unix)]
    async fn request_for(
        dir: &std::path::Path,
        digest: &str,
    ) -> (ReceiptEvidenceRequest, tokio::net::UnixListener) {
        let path = dir.join("side.sock");
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        let request = ReceiptEvidenceRequest {
            digest: digest.into(),
            stream_id: "s".into(),
            transport_kind: crate::plugin::proto::StreamTransportKind::StreamUnixSocket as i32,
            endpoint: path.display().to_string(),
        };
        (request, listener)
    }

    #[test]
    fn only_a_plugin_the_operator_opted_in_may_fetch_evidence() {
        let config_with = |name: &str, allow: Option<bool>| {
            let mut config = crate::plugin::MeshConfig::default();
            config.plugins.push(crate::plugin::PluginConfigEntry {
                operation_bindings: Vec::new(),
                name: name.into(),
                enabled: None,
                web_ui_enabled: None,
                web_ui_primary_tab: None,
                allow_peer_blocks: Some(true),
                allow_inference_observation: Some(true),
                allow_receipt_evidence: allow,
                exclusive_gpu: None,
                openai_exchange_grant: None,
                command: None,
                args: Vec::new(),
                models: None,
                settings: Default::default(),
                startup: crate::plugin::PluginStartupConfig::default(),
            });
            config
        };
        assert!(!plugin_may_fetch(
            &crate::plugin::MeshConfig::default(),
            "a"
        ));
        // the other grants do not imply this one
        assert!(!plugin_may_fetch(&config_with("a", None), "a"));
        assert!(!plugin_may_fetch(&config_with("a", Some(false)), "a"));
        assert!(plugin_may_fetch(&config_with("a", Some(true)), "a"));
        assert!(!plugin_may_fetch(&config_with("a", Some(true)), "b"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_plugin_receives_exactly_the_kept_bytes() {
        use tokio::io::AsyncReadExt;
        let state = tempfile::tempdir().unwrap();
        let (store, digest) = kept(state.path(), "the evidence", 1);
        let (request, listener) = request_for(state.path(), &digest).await;
        let reader = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut bytes = Vec::new();
            stream.read_to_end(&mut bytes).await.unwrap();
            bytes
        });
        let sent = serve(store, request, Arc::new(AtomicBool::new(false)))
            .await
            .ok()
            .expect("served");
        let bytes = reader.await.unwrap();
        assert_eq!(sent, bytes.len() as u64);
        assert_eq!(hex::encode(Sha256::digest(&bytes)), digest);
        assert_eq!(bytes, br#""the evidence""#);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_unknown_digest_is_not_found_and_connects_to_nothing() {
        let state = tempfile::tempdir().unwrap();
        let (store, _) = kept(state.path(), "kept", 1);
        let (request, _listener) = request_for(state.path(), &"0".repeat(64)).await;
        let stop = serve(store, request, Arc::new(AtomicBool::new(false)))
            .await
            .expect_err("not served");
        assert!(matches!(stop, Stop::Failed(message) if message.contains("not found")));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_revoked_grant_stops_the_request_before_any_byte() {
        let state = tempfile::tempdir().unwrap();
        let (store, digest) = kept(state.path(), "kept", 1);
        let (request, _listener) = request_for(state.path(), &digest).await;
        let cancelled = Arc::new(AtomicBool::new(true));
        let stop = serve(store, request, cancelled).await.expect_err("stopped");
        assert!(matches!(stop, Stop::Cancelled));
    }

    #[test]
    fn a_plugin_has_one_request_at_a_time() {
        let first = BusyGuard::take("plugin-one-slot").expect("free");
        assert!(BusyGuard::take("plugin-one-slot").is_none());
        assert!(BusyGuard::take("another-plugin").is_some());
        drop(first);
        assert!(BusyGuard::take("plugin-one-slot").is_some());
    }
}
