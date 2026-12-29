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

use sha2::{Digest, Sha256};
use tokio::io::AsyncReadExt;
use tokio::sync::Notify;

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

/// Raised when a request must stop: the grant was revoked, the deadline
/// passed, or the plugin no longer waits for the answer.
#[derive(Default)]
struct Cancel {
    stopped: AtomicBool,
    wake: Notify,
}

impl Cancel {
    fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
        self.wake.notify_waiters();
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    /// Runs `work` unless the request is stopped first, so a write that is
    /// stuck on a slow plugin ends as soon as the grant is revoked.
    async fn unless_stopped<T>(
        &self,
        work: impl std::future::Future<Output = T>,
    ) -> Result<T, Stop> {
        let woken = self.wake.notified();
        tokio::pin!(woken);
        // Registered before the flag is read, so a stop in between is seen.
        woken.as_mut().enable();
        if self.is_stopped() {
            return Err(Stop::Cancelled);
        }
        tokio::select! {
            result = work => Ok(result),
            () = woken => Err(Stop::Cancelled),
        }
    }
}

struct StopOnDrop(Arc<Cancel>, tokio::task::JoinHandle<()>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.1.abort();
        self.0.stop();
    }
}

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
    if let Err(why) = check_endpoint(&request) {
        return Err(error(why));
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
    let Some(store) = EvidenceStore::under(node.receipt_evidence_dir.as_deref()) else {
        return Err(error("receipt evidence not found"));
    };
    let cancel = Arc::new(Cancel::default());
    // Dropped with this future: the watcher ends and a running lookup stops,
    // also when the caller stops waiting for the answer.
    let _stop = StopOnDrop(
        cancel.clone(),
        tokio::spawn(watch(node.clone(), plugin_id, cancel.clone())),
    );
    let result = serve(store, request, cancel).await;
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
    cancel: Arc<Cancel>,
) -> Result<u64, Stop> {
    let lookup_cancel = cancel.clone();
    let digest = request.digest.clone();
    let lookup = tokio::task::spawn_blocking(move || {
        store.open_by_digest(&digest, &|| !lookup_cancel.is_stopped())
    });
    // The blocking worker stops at its next check; the request itself ends now.
    let found = cancel
        .unless_stopped(lookup)
        .await?
        .map_err(|join| Stop::Failed(format!("evidence lookup failed: {join}")))?;
    let OpenEvidence { file, len } = match found {
        Ok(Some(found)) => found,
        Ok(None) => return Err(Stop::Failed("receipt evidence not found".into())),
        Err(LookupStop::Cancelled) => return Err(Stop::Cancelled),
        Err(LookupStop::Io(message)) => {
            return Err(Stop::Failed(format!("evidence lookup failed: {message}")));
        }
    };
    let mut stream = cancel
        .unless_stopped(tokio::time::timeout(
            STREAM_STEP_TIMEOUT,
            crate::plugin::connect_side_stream(&request.endpoint, request.transport_kind),
        ))
        .await?
        .map_err(|_| Stop::Failed("the plugin did not accept the evidence stream".into()))?
        .map_err(|error| Stop::Failed(format!("evidence stream: {error}")))?;
    if !connected_to_this_account(&stream) {
        return Err(Stop::Failed(
            "the evidence stream is not held by this account".into(),
        ));
    }
    let mut file = tokio::fs::File::from_std(file);
    let mut chunk = vec![0u8; CHUNK];
    let mut sent = 0u64;
    // The bytes actually sent are hashed too: a file changed in place after
    // the lookup is an error here, not a success the plugin must catch.
    let mut hasher = Sha256::new();
    loop {
        let read = cancel
            .unless_stopped(file.read(&mut chunk))
            .await?
            .map_err(|error| Stop::Failed(format!("evidence read: {error}")))?;
        if read == 0 {
            break;
        }
        // A file that grew after it was opened is not sent past its length.
        if sent + read as u64 > len {
            return Err(Stop::Failed(
                "the evidence file changed while it was sent".into(),
            ));
        }
        hasher.update(&chunk[..read]);
        cancel
            .unless_stopped(tokio::time::timeout(
                STREAM_STEP_TIMEOUT,
                stream.write_all(&chunk[..read]),
            ))
            .await?
            .map_err(|_| Stop::Failed("the plugin stopped reading the evidence".into()))?
            .map_err(|error| Stop::Failed(format!("evidence stream: {error}")))?;
        sent += read as u64;
    }
    if sent != len || hex::encode(hasher.finalize()) != request.digest {
        return Err(Stop::Failed(
            "the evidence file changed while it was sent".into(),
        ));
    }
    cancel
        .unless_stopped(tokio::time::timeout(STREAM_STEP_TIMEOUT, stream.shutdown()))
        .await?
        .map_err(|_| Stop::Failed("the plugin stopped reading the evidence".into()))?
        .map_err(|error| Stop::Failed(format!("evidence stream: {error}")))?;
    Ok(sent)
}

/// Raises `cancel` when the grant is revoked or the deadline passes.
async fn watch(node: mesh::Node, plugin_id: String, cancel: Arc<Cancel>) {
    let deadline = tokio::time::Instant::now() + REQUEST_DEADLINE;
    loop {
        tokio::time::sleep(GRANT_POLL).await;
        if tokio::time::Instant::now() >= deadline || !granted(&node, &plugin_id).await {
            cancel.stop();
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

/// The evidence goes only to a local side stream: a Unix socket path, or a
/// named pipe on this machine. Never to an address that could leave the node.
fn check_endpoint(request: &ReceiptEvidenceRequest) -> Result<(), &'static str> {
    use crate::plugin::proto::StreamTransportKind;
    let endpoint = request.endpoint.as_str();
    match StreamTransportKind::try_from(request.transport_kind) {
        Ok(StreamTransportKind::StreamUnixSocket) => {
            if !std::path::Path::new(endpoint).is_absolute() {
                return Err("the evidence stream must be an absolute Unix socket path");
            }
            owned_by_this_account(std::path::Path::new(endpoint))
        }
        // Closed until the host can check the account of the pipe server it
        // connected to: a named pipe name alone does not say who listens.
        Ok(StreamTransportKind::StreamNamedPipe) => Err(
            "receipt evidence is not served over a named pipe yet: the host cannot check the pipe server's account",
        ),
        _ => Err("the evidence stream must be a local Unix socket"),
    }
}

/// The socket must be this account's own and closed to others, so the bytes
/// go to a listener the node's own user made (the SDK makes it so), not to one
/// another account left at a path it guessed.
#[cfg(unix)]
fn owned_by_this_account(path: &std::path::Path) -> Result<(), &'static str> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let meta =
        std::fs::symlink_metadata(path).map_err(|_| "the evidence stream socket does not exist")?;
    // SAFETY: geteuid takes no arguments and cannot fail.
    let me = unsafe { libc::geteuid() };
    if meta.file_type().is_socket() && meta.uid() == me && meta.mode() & 0o077 == 0 {
        Ok(())
    } else {
        Err("the evidence stream socket must be this account's own, and closed to others")
    }
}

/// Whether the process that accepted the side stream runs as this account,
/// checked on the connection itself, since the path may have been swapped
/// after it was checked.
fn connected_to_this_account(stream: &crate::plugin::LocalStream) -> bool {
    #[cfg(unix)]
    if let crate::plugin::LocalStream::Unix(stream) = stream {
        // SAFETY: geteuid takes no arguments and cannot fail.
        let me = unsafe { libc::geteuid() };
        return stream.peer_cred().is_ok_and(|cred| cred.uid() == me);
    }
    // Anything else cannot be checked, so nothing is sent to it.
    let _ = stream;
    false
}

#[cfg(not(unix))]
fn owned_by_this_account(_path: &std::path::Path) -> Result<(), &'static str> {
    Err("the evidence stream must be a named pipe or a Unix socket this host can check")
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

    #[cfg(unix)]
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
        std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .unwrap();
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
                approve_operations: Vec::new(),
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
        let sent = serve(store, request, Arc::new(Cancel::default()))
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
        let stop = serve(store, request, Arc::new(Cancel::default()))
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
        let cancelled = Arc::new(Cancel::default());
        cancelled.stop();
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

    #[test]
    fn evidence_goes_only_to_a_local_side_stream() {
        use crate::plugin::proto::StreamTransportKind::{
            StreamNamedPipe, StreamTcp, StreamUnixSocket,
        };
        let asking = |kind: crate::plugin::proto::StreamTransportKind, endpoint: &str| {
            check_endpoint(&ReceiptEvidenceRequest {
                digest: "a".repeat(64),
                stream_id: "s".into(),
                transport_kind: kind as i32,
                endpoint: endpoint.into(),
            })
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("evidence.sock");
            let _listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
            let endpoint = path.to_str().unwrap();
            let set = |mode| std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode));
            set(0o600).unwrap();
            assert!(asking(StreamUnixSocket, endpoint).is_ok());
            // open to other accounts, not a socket, or not there: refused
            set(0o666).unwrap();
            assert!(asking(StreamUnixSocket, endpoint).is_err());
            let plain = dir.path().join("plain");
            std::fs::write(&plain, b"x").unwrap();
            std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o600)).unwrap();
            assert!(asking(StreamUnixSocket, plain.to_str().unwrap()).is_err());
            assert!(asking(StreamUnixSocket, "/nonexistent/evidence.sock").is_err());
        }
        assert!(asking(StreamUnixSocket, "evidence.sock").is_err());
        // no named pipe, local or remote, until the pipe server can be checked
        assert!(asking(StreamNamedPipe, r"\\.\pipe\evidence").is_err());
        assert!(asking(StreamNamedPipe, r"\\other-host\pipe\evidence").is_err());
        assert!(asking(StreamTcp, "127.0.0.1:9").is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_revoked_grant_ends_a_transfer_the_plugin_stopped_reading() {
        // evidence larger than the socket buffers, to a plugin that never reads
        let state = tempfile::tempdir().unwrap();
        let (store, digest) = kept(state.path(), &"x".repeat(16 << 20), 1);
        let (request, listener) = request_for(state.path(), &digest).await;
        let (accepted_tx, accepted_rx) = tokio::sync::oneshot::channel();
        let _plugin = tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.unwrap();
            let _ = accepted_tx.send(());
            tokio::time::sleep(Duration::from_secs(120)).await;
        });
        let cancel = Arc::new(Cancel::default());
        let revoker = cancel.clone();
        let revoked_at = Arc::new(std::sync::Mutex::new(None));
        let record = revoked_at.clone();
        tokio::spawn(async move {
            // The host is connected (a generous bound for a busy machine),
            // then given time to fill the socket buffer and block. The check
            // below is the time from the revocation to the end, which holds
            // wherever the transfer is when it arrives.
            tokio::time::timeout(Duration::from_secs(120), accepted_rx)
                .await
                .expect("the host never connected")
                .unwrap();
            tokio::time::sleep(Duration::from_secs(1)).await;
            *record.lock().unwrap() = Some(tokio::time::Instant::now());
            revoker.stop();
        });
        // a generous bound, so a hang fails the test instead of stalling it
        let stop = tokio::time::timeout(Duration::from_secs(300), serve(store, request, cancel))
            .await
            .expect("the transfer never ended")
            .expect_err("stopped");
        let done = tokio::time::Instant::now();
        assert!(matches!(stop, Stop::Cancelled));
        // measured from the revocation, so a slow lookup cannot fail it
        let revoked_at = revoked_at.lock().unwrap().expect("revoked");
        assert!(
            done.duration_since(revoked_at) < Duration::from_secs(10),
            "the revocation waited for the plugin's write timeout"
        );
    }

    #[tokio::test]
    async fn dropping_the_request_stops_its_watcher_and_lookup() {
        let cancel = Arc::new(Cancel::default());
        let watcher = tokio::spawn(std::future::pending::<()>());
        let abort = watcher.abort_handle();
        drop(StopOnDrop(cancel.clone(), watcher));
        assert!(cancel.is_stopped());
        tokio::task::yield_now().await;
        assert!(abort.is_finished());
    }
}
