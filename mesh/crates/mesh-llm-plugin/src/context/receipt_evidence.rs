//! Fetching the kept evidence of a failed receipt audit from the host.

use super::{
    PendingHostResponseGuard, PluginContext, insert_pending_host_response, next_host_request_id,
};
use crate::io::bind_side_stream;
use crate::proto;
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::oneshot;

/// Covers the host's own limit (10 minutes) plus a margin; only catches a host
/// that never answers.
const RECEIPT_EVIDENCE_TIMEOUT: Duration = Duration::from_secs(11 * 60);
/// The largest evidence file the host keeps (384 MiB). A stream that sends
/// more is not evidence, and is never written past this.
const MAX_EVIDENCE_BYTES: u64 = 384 << 20;

impl PluginContext<'_> {
    /// Fetches the kept evidence of a failed receipt audit, named by the
    /// `receipt_evidence_digest` of an `exchange_finished` event (64 lowercase
    /// hex characters), and writes its bytes to `out`. Returns how many.
    ///
    /// The bytes are hashed as they arrive and the call fails, after having
    /// written them, when their SHA-256 is not `digest` or their count is not
    /// the one the host reported, so a caller that sees `Ok` holds exactly the
    /// file the digest names and can archive it for a third party. The file
    /// can be up to 384 MiB, so `out` should be a file, not memory.
    ///
    /// Fails at once, sending nothing, if the host does not list
    /// [`crate::host_capabilities::RECEIPT_EVIDENCE`]. The host refuses the
    /// request unless its operator set `allow_receipt_evidence = true` for
    /// this plugin, answers "not found" for a digest it no longer keeps
    /// (evidence is pruned oldest first, so fetch right after the event), and
    /// stops the transfer if the operator revokes the grant.
    pub async fn request_receipt_evidence<W>(&self, digest: &str, out: &mut W) -> Result<u64>
    where
        W: AsyncWrite + Unpin + Send,
    {
        if !self.host_supports(crate::host_capabilities::RECEIPT_EVIDENCE) {
            bail!(
                "receipt evidence is unsupported by this host: it does not list the `{}` capability",
                crate::host_capabilities::RECEIPT_EVIDENCE
            );
        }
        // unique in this process, and the plugin id and process id keep it apart
        // from other plugins' sockets
        let request_id_hint = next_host_request_id();
        let stream_id = format!("receipt-evidence-{}-{request_id_hint}", std::process::id());
        let listener = bind_side_stream(&self.plugin_id, &stream_id).await?;
        let endpoint = listener.endpoint();
        // The host is handed the endpoint as text, so a path that is not valid
        // UTF-8 cannot be used (and could not be removed afterwards).
        #[cfg(unix)]
        let socket_path = match &listener {
            crate::io::LocalListener::Unix(_, path) if path.to_str().is_some() => path.clone(),
            crate::io::LocalListener::Unix(_, path) => {
                let _ = std::fs::remove_file(path);
                bail!("receipt evidence needs a temporary directory with a UTF-8 path");
            }
        };
        let request = proto::ReceiptEvidenceRequest {
            digest: digest.to_owned(),
            stream_id,
            transport_kind: listener.transport_kind(),
            endpoint: endpoint.clone(),
        };
        // The socket file stays on disk unless the host connects, so it is
        // removed on every way out of this call.
        // closed to every other account before the host is told where it is
        #[cfg(unix)]
        let _socket = {
            use std::os::unix::fs::PermissionsExt;
            let socket = SocketFile(socket_path);
            std::fs::set_permissions(&socket.0, std::fs::Permissions::from_mode(0o600))?;
            socket
        };

        let request_id = next_host_request_id();
        let (tx, rx) = oneshot::channel();
        insert_pending_host_response(&self.pending_host_responses, request_id, tx);
        let mut guard =
            PendingHostResponseGuard::new(request_id, self.pending_host_responses.clone());
        // one deadline for the whole call, queueing the request included
        let deadline = tokio::time::Instant::now() + RECEIPT_EVIDENCE_TIMEOUT;
        tokio::time::timeout_at(
            deadline,
            self.send_payload(
                proto::envelope::Payload::ReceiptEvidenceRequest(request),
                request_id,
            ),
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!("receipt evidence request: the host did not take the request")
        })??;

        let received = async {
            let (mut read, _write) = listener.accept().await?.into_split();
            let mut hasher = Sha256::new();
            let mut total = 0u64;
            let mut chunk = vec![0u8; 256 * 1024];
            loop {
                let count = read.read(&mut chunk).await?;
                if count == 0 {
                    break;
                }
                total += count as u64;
                if total > MAX_EVIDENCE_BYTES {
                    bail!("receipt evidence: the stream is larger than evidence can be");
                }
                hasher.update(&chunk[..count]);
                out.write_all(&chunk[..count]).await?;
            }
            out.flush().await?;
            let sha256: String = hasher
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            anyhow::Ok((sha256, total))
        };
        let answered = async { rx.await?.context("receipt evidence request") };
        tokio::pin!(received);
        tokio::pin!(answered);
        let work = async {
            // The host answers after it closed the stream, but either may be
            // seen first; an answer that is an error ends the wait for bytes.
            tokio::select! {
                answer = &mut answered => {
                    let answer = answer?;
                    if !matches!(
                        answer.payload,
                        Some(proto::envelope::Payload::ReceiptEvidenceResponse(_))
                    ) {
                        // a refusal: the host never connected, so no bytes come
                        return refusal(answer);
                    }
                    Ok::<_, anyhow::Error>((answer, received.await?))
                }
                bytes = &mut received => {
                    let bytes = bytes?;
                    Ok((answered.await?, bytes))
                }
            }
        };
        let (answer, (sha256, total)) = tokio::time::timeout_at(deadline, work)
            .await
            .map_err(|_| anyhow::anyhow!("receipt evidence request: the host did not answer"))??;
        guard.disarm();
        let size_bytes = match answer.payload {
            Some(proto::envelope::Payload::ReceiptEvidenceResponse(response)) => {
                response.size_bytes
            }
            Some(proto::envelope::Payload::ErrorResponse(error)) => bail!(error.message),
            _ => bail!("Host returned an unexpected receipt evidence response"),
        };
        if size_bytes > MAX_EVIDENCE_BYTES || total != size_bytes {
            bail!("receipt evidence: received {total} bytes, the host sent {size_bytes}");
        }
        if sha256 != digest {
            bail!("receipt evidence: the bytes hash to {sha256}, not the requested digest");
        }
        Ok(total)
    }
}

/// The error a host answered with instead of the evidence.
fn refusal<T>(answer: proto::Envelope) -> Result<T> {
    match answer.payload {
        Some(proto::envelope::Payload::ErrorResponse(error)) => bail!(error.message),
        _ => bail!("Host returned an unexpected receipt evidence response"),
    }
}

/// Removes a bound Unix socket's file when dropped.
#[cfg(unix)]
struct SocketFile(std::path::PathBuf);

#[cfg(unix)]
impl Drop for SocketFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
