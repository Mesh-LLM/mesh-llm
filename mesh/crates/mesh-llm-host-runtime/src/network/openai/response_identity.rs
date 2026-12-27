//! Puts the request's id and client nonce on the head of its response.
//!
//! This sits on the client's own connection, below every relay, adapter, and
//! local error, so a response can't leave without them and an upstream can't
//! replace them. Only the head is held back, until its blank line.
use super::super::client_nonce::is_request_line;
use super::response_wire_bytes::response_status;
use crate::network::http_framing::{CRLF, LF};
use crate::network::openai::request_parse::MAX_HEADER_BYTES;
use std::{
    io,
    pin::Pin,
    task::{Context, Poll, ready},
};
use tokio::io::AsyncWrite;

#[derive(Default)]
pub(crate) enum ResponseIdentity {
    /// Everything passes: the head is out, or no request is known yet, as for
    /// a `100 Continue` and the answer to an unreadable request.
    #[default]
    Passed,
    /// The accepted prefix of a partially written head. The caller still owns
    /// the last LF, so even a head-only write_all drives the prefix to completion.
    Draining {
        head: Vec<u8>,
        sent: usize,
        next: Option<String>,
    },
    /// The head so far, and the lines it still has to get.
    Holding { lines: String, head: Vec<u8> },
}

impl ResponseIdentity {
    /// Hold back the next head and put `lines` on it.
    pub(super) fn holding(lines: String) -> Self {
        Self::Holding {
            lines,
            head: Vec::new(),
        }
    }

    pub(super) fn poll_write<W: AsyncWrite + Unpin>(
        &mut self,
        stream: &mut W,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        if let Self::Holding { lines, head } = self {
            let held = head.len();
            // The blank line may have started in an earlier write.
            let from = held.saturating_sub(3);
            head.extend_from_slice(bytes);
            let Some((end, line_ending)) = head_end(&head[from..]) else {
                // A relayed head is within the limit, and the node adds some lines.
                if head.len() > 2 * MAX_HEADER_BYTES {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "oversized response head",
                    )));
                }
                return Poll::Ready(Ok(bytes.len()));
            };
            let end = from + end;
            let mut outgoing = identified(&head[..end], line_ending, lines);
            // Realtime relays can pass through interim heads. A 101 ends HTTP.
            let interim = matches!(response_status(&head[..end]), Some(100 | 102..=199));
            // Pending accepts none of this call's bytes. A cancelled write
            // can be followed by a completely different buffer.
            head.truncate(held);
            let sent = ready!(Pin::new(&mut *stream).poll_write(cx, &outgoing))?;
            if sent == 0 {
                return Poll::Ready(Err(io::ErrorKind::WriteZero.into()));
            }
            let taken = end - held;
            let next = interim.then(|| std::mem::take(lines));
            if sent == outgoing.len() {
                *self = Self::after_head(next);
                return Poll::Ready(Ok(taken));
            }
            // Only acknowledge the prefix. Send the final LF directly from
            // the caller's buffer once the rest of the prefix is on the wire.
            outgoing.pop();
            *self = Self::Draining {
                head: outgoing,
                sent,
                next,
            };
            if taken > 1 {
                return Poll::Ready(Ok(taken - 1));
            }
        }
        ready!(self.poll_drain(stream, cx))?;
        if let Self::Draining { next, .. } = self {
            if bytes.is_empty() {
                return Poll::Ready(Ok(0));
            }
            if bytes[0] != b'\n' {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected the final newline of the response head",
                )));
            }
            let sent = ready!(Pin::new(stream).poll_write(cx, &bytes[..1]))?;
            if sent == 1 {
                *self = Self::after_head(next.take());
            }
            return Poll::Ready(Ok(sent));
        }
        Pin::new(stream).poll_write(cx, bytes)
    }

    fn after_head(next: Option<String>) -> Self {
        next.map_or(Self::Passed, Self::holding)
    }

    pub(super) fn poll_flush<W: AsyncWrite + Unpin>(
        &mut self,
        stream: &mut W,
        cx: &mut Context<'_>,
    ) -> Poll<io::Result<()>> {
        ready!(self.poll_drain(stream, cx))?;
        Pin::new(stream).poll_flush(cx)
    }

    pub(super) fn poll_shutdown<W: AsyncWrite + Unpin>(
        &mut self,
        stream: &mut W,
        cx: &mut Context<'_>,
    ) -> Poll<io::Result<()>> {
        // A head that never ended goes out as it came, so that nothing is lost.
        if let Self::Holding { head, .. } = self {
            let head = std::mem::take(head);
            *self = Self::Draining {
                head,
                sent: 0,
                next: None,
            };
        }
        ready!(self.poll_drain(stream, cx))?;
        Pin::new(stream).poll_shutdown(cx)
    }

    fn poll_drain<W: AsyncWrite + Unpin>(
        &mut self,
        stream: &mut W,
        cx: &mut Context<'_>,
    ) -> Poll<io::Result<()>> {
        let Self::Draining { head, sent, .. } = self else {
            return Poll::Ready(Ok(()));
        };
        while *sent < head.len() {
            match ready!(Pin::new(&mut *stream).poll_write(cx, &head[*sent..]))? {
                0 => return Poll::Ready(Err(io::ErrorKind::WriteZero.into())),
                count => *sent += count,
            }
        }
        Poll::Ready(Ok(()))
    }
}

/// Where the first blank line ends, and its line ending. A relayed head may mix
/// both endings, as the parser that let it through allows.
fn head_end(bytes: &[u8]) -> Option<(usize, &'static [u8])> {
    let blank = |line_ending: &'static [u8]| {
        let len = 1 + line_ending.len();
        let is_blank = |window: &[u8]| window[0] == b'\n' && &window[1..] == line_ending;
        let at = bytes.windows(len).position(is_blank)?;
        Some((at + len, line_ending))
    };
    [blank(CRLF), blank(LF)]
        .into_iter()
        .flatten()
        .min_by_key(|(end, _)| *end)
}

/// `head` with `lines` before its blank line, and no other header that `lines`
/// replaces, its folded lines included.
fn identified(head: &[u8], line_ending: &[u8], lines: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(head.len() + lines.len());
    let mut replaced = false;
    for line in head[..head.len() - line_ending.len()].split_inclusive(|byte| *byte == b'\n') {
        if !line.starts_with(b" ") && !line.starts_with(b"\t") {
            let name = line.split(|byte| *byte == b':').next().unwrap_or(line);
            replaced = std::str::from_utf8(name).is_ok_and(|name| is_request_line(name.trim()));
        }
        if !replaced {
            out.extend_from_slice(line);
        }
    }
    out.extend_from_slice(lines.as_bytes());
    out.extend_from_slice(line_ending);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::poll_fn;

    const LINES: &str = "x-request-id: mine\r\nx-capsule-client-nonce: mine\r\n";

    /// Writes `chunks` one by one through a connection that takes `room` bytes
    /// at a time, shuts it down, and returns what arrived.
    async fn written(chunks: &[&[u8]], room: usize) -> Vec<u8> {
        use tokio::io::AsyncReadExt;
        let (mut near, mut far) = tokio::io::duplex(room);
        let reader = tokio::spawn(async move {
            let mut out = Vec::new();
            far.read_to_end(&mut out).await.unwrap();
            out
        });
        let mut identity = ResponseIdentity::holding(LINES.into());
        for chunk in chunks {
            let mut chunk = *chunk;
            while !chunk.is_empty() {
                let count = poll_fn(|cx| identity.poll_write(&mut near, cx, chunk))
                    .await
                    .unwrap();
                chunk = &chunk[count..];
            }
        }
        poll_fn(|cx| identity.poll_shutdown(&mut near, cx))
            .await
            .unwrap();
        drop(near);
        reader.await.unwrap()
    }

    #[tokio::test]
    async fn the_requests_own_lines_replace_an_upstreams_however_the_head_is_cut() {
        let sent = b"HTTP/1.1 200 OK\r\nX-Capsule-Client-Nonce: other\r\n folded\r\nA: 1\r\nx-capsule-nonce-origin: frontend\r\nX-Request-Id : other\r\n\r\nbody\r\n\r\nx-request-id: body";
        let expected =
            format!("HTTP/1.1 200 OK\r\nA: 1\r\n{LINES}\r\nbody\r\n\r\nx-request-id: body");
        for size in [1, 3, 7, sent.len()] {
            for room in [1, 5, 4096] {
                let chunks: Vec<&[u8]> = sent.chunks(size).collect();
                let out = written(&chunks, room).await;
                assert_eq!(String::from_utf8_lossy(&out), expected, "{size} {room}");
            }
        }
    }

    #[tokio::test]
    async fn interim_heads_keep_the_identity_until_the_final_head() {
        let interim = "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 103 Early Hints\r\n\r\n";
        for (status, body) in [
            ("101 Switching Protocols", b"\x82\x04\r\n\r\n".as_slice()),
            ("200 OK", b"body\r\n\r\n".as_slice()),
        ] {
            let head =
                format!("{interim}HTTP/1.1 {status}\r\nx-capsule-client-nonce: other\r\n\r\n");
            let sent = [head.as_bytes(), body].concat();
            let expected = format!(
                "HTTP/1.1 100 Continue\r\n{LINES}\r\nHTTP/1.1 103 Early Hints\r\n{LINES}\r\nHTTP/1.1 {status}\r\n{LINES}\r\n"
            );
            for size in [1, 7, sent.len()] {
                let chunks: Vec<_> = sent.chunks(size).collect();
                for room in [1, 4096] {
                    let out = written(&chunks, room).await;
                    assert_eq!(
                        out.strip_prefix(expected.as_bytes()),
                        Some(body),
                        "{size} {room}: {out:?}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn a_cancelled_head_write_cannot_consume_its_replacement() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (mut near, mut far) = tokio::io::duplex(256);
        near.write_all(&[0; 256]).await.unwrap();
        let mut identity = ResponseIdentity::holding(LINES.into());
        let original = b"HTTP/1.1 200 OK\r\n\r\n";
        let mut cx = Context::from_waker(std::task::Waker::noop());
        assert!(
            identity
                .poll_write(&mut near, &mut cx, original)
                .is_pending()
        );
        far.read_exact(&mut [0; 256]).await.unwrap();

        let mut replacement = &b"HTTP/1.1 503 Busy\r\n\r\nretry"[..];
        while !replacement.is_empty() {
            let n = poll_fn(|cx| identity.poll_write(&mut near, cx, replacement))
                .await
                .unwrap();
            assert_ne!(n, 0);
            replacement = &replacement[n..];
        }
        drop(near);
        let mut out = String::new();
        far.read_to_string(&mut out).await.unwrap();
        assert_eq!(out, format!("HTTP/1.1 503 Busy\r\n{LINES}\r\nretry"));
    }

    #[tokio::test]
    async fn a_partial_head_write_leaves_the_last_newline_to_the_caller() {
        use tokio::io::AsyncReadExt;
        let (mut near, mut far) = tokio::io::duplex(8);
        let mut identity = ResponseIdentity::holding(LINES.into());
        let head = b"HTTP/1.1 200 OK\r\n\r\n";
        let mut cx = Context::from_waker(std::task::Waker::noop());
        let first = identity.poll_write(&mut near, &mut cx, head);
        assert!(matches!(first, Poll::Ready(Ok(n)) if n == head.len() - 1));
        assert!(identity.poll_write(&mut near, &mut cx, b"\n").is_pending());

        let reader = tokio::spawn(async move {
            let mut out = String::new();
            far.read_to_string(&mut out).await.unwrap();
            out
        });
        let error = poll_fn(|cx| identity.poll_write(&mut near, cx, b"X"))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        poll_fn(|cx| identity.poll_shutdown(&mut near, cx))
            .await
            .unwrap();
        assert_eq!(
            reader.await.unwrap(),
            format!("HTTP/1.1 200 OK\r\n{LINES}\r")
        );
    }

    #[tokio::test]
    async fn a_head_with_bare_line_feeds_is_completed_too() {
        let out = written(&[b"HTTP/1.1 200 OK\nx-request-id: other\n\nbody"], 4096).await;
        assert_eq!(
            String::from_utf8_lossy(&out),
            format!("HTTP/1.1 200 OK\n{LINES}\nbody")
        );
    }

    /// `httparse` lets such a head through, so a backend's error may have one.
    #[tokio::test]
    async fn a_head_that_mixes_line_endings_is_completed_too() {
        for (sent, expected) in [
            (
                "HTTP/1.1 429 X\r\nA: 1\n\r\nbody\n\n",
                format!("HTTP/1.1 429 X\r\nA: 1\n{LINES}\r\nbody\n\n"),
            ),
            (
                "HTTP/1.1 429 X\r\nA: 1\r\n\nbody\r\n\r\n",
                format!("HTTP/1.1 429 X\r\nA: 1\r\n{LINES}\nbody\r\n\r\n"),
            ),
        ] {
            for size in [1, sent.len()] {
                let chunks: Vec<&[u8]> = sent.as_bytes().chunks(size).collect();
                let out = written(&chunks, 4096).await;
                assert_eq!(String::from_utf8_lossy(&out), expected);
            }
        }
    }

    #[tokio::test]
    async fn a_head_that_is_cut_off_still_reaches_the_client() {
        let sent = b"HTTP/1.1 200 OK\r\nA: 1\r\n";
        assert_eq!(written(&[sent], 4096).await, sent);
    }

    /// A relay writes a stream's head, and nothing else until its first event.
    #[tokio::test]
    async fn a_head_reaches_a_slow_client_before_any_body_does() {
        use tokio::io::AsyncReadExt;
        for room in [1, 5, 4096] {
            let (mut near, mut far) = tokio::io::duplex(room);
            let reader = tokio::spawn(async move {
                let mut out = String::new();
                far.read_to_string(&mut out).await.unwrap();
                out
            });
            let mut identity = ResponseIdentity::holding(LINES.into());
            let mut head = &b"HTTP/1.1 200 OK\r\n\r\n"[..];
            while !head.is_empty() {
                let count = poll_fn(|cx| identity.poll_write(&mut near, cx, head))
                    .await
                    .unwrap();
                head = &head[count..];
            }
            // Neither flushed nor shut down: this ends with what the writes sent.
            drop(near);
            assert_eq!(
                reader.await.unwrap(),
                format!("HTTP/1.1 200 OK\r\n{LINES}\r\n"),
                "{room}"
            );
        }
    }

    /// A head without an end can't grow without bound.
    #[tokio::test]
    async fn a_head_that_never_ends_is_an_error() {
        let mut out = Vec::new();
        let mut identity = ResponseIdentity::holding(LINES.into());
        let line = [b'a'; 1024];
        let mut held = 0;
        let error = loop {
            match poll_fn(|cx| identity.poll_write(&mut out, cx, &line)).await {
                Ok(count) => held += count,
                Err(error) => break error,
            }
        };
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(held <= 2 * MAX_HEADER_BYTES);
        assert!(out.is_empty());
    }

    #[tokio::test]
    async fn nothing_changes_before_a_request_is_known() {
        let mut out = Vec::new();
        let mut identity = ResponseIdentity::default();
        let sent = b"HTTP/1.1 100 Continue\r\n\r\n";
        let count = poll_fn(|cx| identity.poll_write(&mut out, cx, sent))
            .await
            .unwrap();
        assert_eq!((count, out.as_slice()), (sent.len(), sent.as_slice()));
    }
}
