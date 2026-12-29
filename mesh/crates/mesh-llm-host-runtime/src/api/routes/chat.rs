use super::super::{MeshApi, http::respond_error};
use crate::network::openai::client_nonce::is_nonce_header;
use skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_HEADER;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// Whether the management caller behind a forwarded inference request passed
/// the trusted-local check (loopback peer + local `Host`/`Origin`).
///
/// The console forwards inference to the OpenAI port over a fresh loopback
/// socket, so without this the exchange hook's caller-trust
/// check would see every forwarded caller as local
/// — including remote ones reaching a `--listen-all` console (Loupe #3051).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CallerTrust {
    TrustedLocal,
    Untrusted,
}

impl CallerTrust {
    pub(crate) fn from_trusted_local(trusted: bool) -> Self {
        if trusted {
            Self::TrustedLocal
        } else {
            Self::Untrusted
        }
    }
}

/// Upper bound on the upstream response head we buffer before relaying.
const MAX_UPSTREAM_HEAD_BYTES: usize = 64 * 1024;

/// Headers forced onto every response the console relays from the inference
/// port. The body is produced by whichever mesh peer served the request, so
/// it must never be able to execute on the management console's origin
/// (Loupe #2834): `sandbox` gives it an opaque origin even if it is HTML, and
/// `nosniff` stops browsers from guessing a script/HTML type.
const RELAY_SECURITY_HEADERS: &str =
    "X-Content-Type-Options: nosniff\r\nContent-Security-Policy: sandbox\r\n";

pub(super) async fn handle(
    stream: &mut TcpStream,
    state: &MeshApi,
    method: &str,
    path_only: &str,
    req: &[u8],
    caller: CallerTrust,
) -> anyhow::Result<()> {
    if method != "POST" {
        return respond_error(stream, 405, "Method Not Allowed").await;
    }

    let upstream_path = match path_only {
        "/api/chat" => "/v1/chat/completions",
        "/api/responses" => "/v1/responses",
        _ => return Ok(()),
    };

    let port = state.inner.lock().await.api_port;

    let target = format!("127.0.0.1:{port}");
    match TcpStream::connect(&target).await {
        Ok(mut upstream) => {
            // A remote caller must stay remote across the loopback hop so the
            // exchange hook admits (or refuses) it like any other remote peer.
            let _remote_origin = match caller {
                CallerTrust::TrustedLocal => None,
                CallerTrust::Untrusted => Some(
                    crate::network::management_origin::UntrustedManagementRequest::register(
                        upstream.local_addr()?,
                    )?,
                ),
            };
            let rewritten = String::from_utf8_lossy(req).replacen(path_only, upstream_path, 1);
            let rewritten = without_minted_nonce(rewritten);
            // The upstream loopback connection is ours. Keep remote callers
            // untrusted via the socket registry, not the browser's authority.
            let rewritten = if !stream.peer_addr()?.ip().to_canonical().is_loopback()
                && let Some((head, body)) = rewritten.split_once("\r\n\r\n")
            {
                let kept = head
                    .split("\r\n")
                    .filter(|line| {
                        !line.split_once(':').is_some_and(|(name, _)| {
                            name.eq_ignore_ascii_case("host") || name.eq_ignore_ascii_case("origin")
                        })
                    })
                    .collect::<Vec<_>>();
                format!("{}\r\nHost: {target}\r\n\r\n{body}", kept.join("\r\n"))
            } else {
                rewritten
            };
            upstream.write_all(rewritten.as_bytes()).await?;
            relay_upstream_response(stream, &mut upstream).await?;
        }
        _ => {
            respond_error(stream, 502, "Cannot reach LLM server").await?;
        }
    }
    Ok(())
}

/// Leaves out a nonce this server minted when it read `request`: the OpenAI port
/// would take it for the client's. It mints and marks one itself instead.
fn without_minted_nonce(request: String) -> String {
    fn name(line: &str) -> &str {
        line.split(':').next().unwrap_or(line)
    }
    // Reading the request dropped any marker the client sent.
    let marker = CLIENT_NONCE_ORIGIN_HEADER.as_str();
    match request.split_once("\r\n\r\n") {
        Some((head, body)) if head.lines().any(|line| name(line) == marker) => {
            let kept: Vec<&str> = head
                .split("\r\n")
                .filter(|line| !is_nonce_header(name(line)))
                .collect();
            format!("{}\r\n\r\n{body}", kept.join("\r\n"))
        }
        _ => request,
    }
}

/// Relay the upstream response, splicing [`RELAY_SECURITY_HEADERS`] into its
/// head, then stream the rest bidirectionally (request bodies may still be
/// in flight for streaming clients).
async fn relay_upstream_response(
    client: &mut TcpStream,
    upstream: &mut TcpStream,
) -> anyhow::Result<()> {
    let mut head = Vec::with_capacity(1024);
    loop {
        if let Some(end) = header_end(&head) {
            head.splice(end..end, RELAY_SECURITY_HEADERS.bytes());
            break;
        }
        if head.len() >= MAX_UPSTREAM_HEAD_BYTES {
            anyhow::bail!("upstream response head exceeded {MAX_UPSTREAM_HEAD_BYTES} bytes");
        }
        let mut chunk = [0u8; 4096];
        let n = upstream.read(&mut chunk).await?;
        if n == 0 {
            // Upstream closed without a complete head: pass through whatever
            // arrived so the client sees the same failure it would have.
            client.write_all(&head).await?;
            return Ok(());
        }
        head.extend_from_slice(&chunk[..n]);
    }
    client.write_all(&head).await?;
    tokio::io::copy_bidirectional(client, upstream).await?;
    Ok(())
}

/// Offset of the start of the blank line terminating the response head
/// (the position where an extra header line can be inserted).
fn header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_end_points_at_blank_line() {
        let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html>";
        let end = header_end(head).unwrap();
        assert_eq!(
            &head[..end],
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
        );
        assert_eq!(header_end(b"HTTP/1.1 200 OK\r\nX: y\r\n"), None);
    }

    #[tokio::test]
    async fn relay_forces_sandbox_and_nosniff_on_upstream_html() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let body = "<script>alert(1)</script>";
        let upstream_task = tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            s.write_all(resp.as_bytes()).await.unwrap();
            let _ = s.shutdown().await;
        });
        let client_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client_addr = client_listener.local_addr().unwrap();
        let mut browser = TcpStream::connect(client_addr).await.unwrap();
        let (mut client, _) = client_listener.accept().await.unwrap();
        let mut upstream = TcpStream::connect(addr).await.unwrap();
        browser.shutdown().await.unwrap();
        relay_upstream_response(&mut client, &mut upstream)
            .await
            .unwrap();
        drop(client);
        let mut out = Vec::new();
        browser.read_to_end(&mut out).await.unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
        assert!(
            text.contains("X-Content-Type-Options: nosniff\r\n"),
            "{text}"
        );
        assert!(
            text.contains("Content-Security-Policy: sandbox\r\n"),
            "{text}"
        );
        assert!(text.ends_with(&format!("\r\n\r\n{body}")), "{text}");
        upstream_task.await.unwrap();
    }
}
