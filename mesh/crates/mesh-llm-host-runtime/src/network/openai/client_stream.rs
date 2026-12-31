use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio::sync::watch;

#[path = "response_identity.rs"]
mod response_identity;
#[path = "response_metadata.rs"]
mod response_metadata;
#[path = "response_wire_bytes.rs"]
pub(crate) mod response_wire_bytes;
use super::response::is_disconnect_kind;
use response_identity::ResponseIdentity;
use response_metadata::ResponseMetadata;
use response_wire_bytes::HttpResponseByteTap;
use skippy_inference_api::wire_bytes::{WireBytesIncomplete, WireBytesObserver};

type QuicBiStream = tokio::io::Join<iroh::endpoint::RecvStream, iroh::endpoint::SendStream>;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TcpReadState {
    Open = 0,
    HalfClosedOrPipelined = 1,
    Disconnected = 2,
}

pub(crate) struct AtomicTcpReadState(std::sync::atomic::AtomicU8);

impl AtomicTcpReadState {
    fn new() -> Self {
        Self(std::sync::atomic::AtomicU8::new(TcpReadState::Open as u8))
    }

    fn load(&self) -> TcpReadState {
        match self.0.load(std::sync::atomic::Ordering::Acquire) {
            0 => TcpReadState::Open,
            1 => TcpReadState::HalfClosedOrPipelined,
            _ => TcpReadState::Disconnected,
        }
    }

    fn store(&self, state: TcpReadState) {
        self.0
            .store(state as u8, std::sync::atomic::Ordering::Release);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TcpDisconnectWatch {
    Disconnected,
    HalfClosed,
    PipelinedBytes,
}

const POST_HALF_CLOSE_ERROR_POLL_INTERVAL: std::time::Duration =
    std::time::Duration::from_millis(50);

async fn tcp_peek_has_error(stream: &TcpStream) -> bool {
    let mut peeked = [0u8; 1];
    matches!(
        std::future::poll_fn(|cx| {
            let mut buf = ReadBuf::new(&mut peeked);
            Poll::Ready(stream.poll_peek(cx, &mut buf))
        })
        .await,
        Poll::Ready(Err(_))
    )
}

async fn tcp_write_half_closed(stream: &TcpStream) -> bool {
    let ready = stream.ready(tokio::io::Interest::WRITABLE);
    tokio::pin!(ready);
    std::future::poll_fn(|cx| match std::future::Future::poll(ready.as_mut(), cx) {
        Poll::Ready(Ok(ready)) => Poll::Ready(ready.is_write_closed()),
        Poll::Ready(Err(_)) => Poll::Ready(true),
        Poll::Pending => Poll::Ready(false),
    })
    .await
}

async fn tcp_socket_has_error(stream: &TcpStream) -> bool {
    matches!(stream.take_error(), Ok(Some(_)) | Err(_))
        || tcp_write_half_closed(stream).await
        || tcp_peek_has_error(stream).await
}

async fn poll_tcp_socket_error_until_disconnected(stream: &TcpStream) -> bool {
    loop {
        if tcp_socket_has_error(stream).await {
            return true;
        }
        tokio::time::sleep(POST_HALF_CLOSE_ERROR_POLL_INTERVAL).await;
    }
}

#[cfg(unix)]
async fn wait_for_half_closed_tcp_error(stream: &TcpStream) -> bool {
    match stream.ready(tokio::io::Interest::ERROR).await {
        Err(_) => true,
        Ok(_) if tcp_socket_has_error(stream).await => true,
        Ok(_) => {
            tokio::time::sleep(POST_HALF_CLOSE_ERROR_POLL_INTERVAL).await;
            poll_tcp_socket_error_until_disconnected(stream).await
        }
    }
}

// On Windows, mio maps AFD `POLL_ABORT` (TCP RST) to READABLE/WRITABLE/CLOSED
// rather than `ERROR_FLAGS`, so `Interest::ERROR` never wakes on a post-half-close
// RST; bounded polling detects the socket error without busy-spinning on EOF.
#[cfg(not(unix))]
async fn wait_for_half_closed_tcp_error(stream: &TcpStream) -> bool {
    poll_tcp_socket_error_until_disconnected(stream).await
}

async fn wait_for_tcp_response_disconnect(
    stream: &TcpStream,
    read_state: &AtomicTcpReadState,
) -> bool {
    loop {
        match read_state.load() {
            TcpReadState::Open => match wait_for_tcp_disconnect(stream).await {
                TcpDisconnectWatch::Disconnected => {
                    read_state.store(TcpReadState::Disconnected);
                    return true;
                }
                TcpDisconnectWatch::HalfClosed | TcpDisconnectWatch::PipelinedBytes => {
                    read_state.store(TcpReadState::HalfClosedOrPipelined);
                }
            },
            TcpReadState::HalfClosedOrPipelined => {
                if wait_for_half_closed_tcp_error(stream).await {
                    read_state.store(TcpReadState::Disconnected);
                    return true;
                }
            }
            TcpReadState::Disconnected => return true,
        }
    }
}

/// A read-ready downstream socket can be checked without consuming request
/// bytes. EOF keeps the watcher pending so clients may legally half-close their
/// write side after sending a request and still receive the response.
async fn wait_for_tcp_disconnect(stream: &TcpStream) -> TcpDisconnectWatch {
    if stream.readable().await.is_err() {
        return TcpDisconnectWatch::Disconnected;
    }

    let mut peeked = [0u8; 1];
    match stream.peek(&mut peeked).await {
        Ok(0) => TcpDisconnectWatch::HalfClosed,
        Err(_) => TcpDisconnectWatch::Disconnected,
        Ok(_) => TcpDisconnectWatch::PipelinedBytes,
    }
}

/// Client-facing byte stream accepted by the OpenAI ingress.
///
/// Local callers arrive over TCP. Remote mesh callers already have an
/// authenticated QUIC bi-stream, which enters the same request path without
/// opening a second plaintext loopback connection.
pub(crate) enum ClientStream {
    Metadata {
        stream: Box<ClientStream>,
        metadata: Box<ResponseMetadata>,
    },
    Observed {
        stream: Box<ClientStream>,
        tap: Box<HttpResponseByteTap>,
    },
    Tcp {
        stream: TcpStream,
        anthropic: bool,
        read_state: AtomicTcpReadState,
        identity: Box<ResponseIdentity>,
    },
    Quic {
        stream: QuicBiStream,
        anthropic: bool,
        identity: Box<ResponseIdentity>,
        prefix: std::io::Cursor<Vec<u8>>,
        admitted: bool,
    },
    /// Bounded in-process response capture used by persistent ingress
    /// adapters. Dropping the reader signals the ordinary downstream
    /// disconnect path so local and remote generation are cancelled.
    Capture {
        stream: tokio::io::DuplexStream,
        disconnected: watch::Receiver<bool>,
    },
    /// Bytes consumed while parsing an upgraded HTTP head, replayed before
    /// reads resume from the underlying stream.
    Prefixed {
        stream: Box<ClientStream>,
        prefix: std::io::Cursor<Vec<u8>>,
    },
    /// Discards every byte written and reports immediate EOF on read, with no
    /// real downstream socket behind it.
    ///
    /// Also used as a temporary placeholder when wrapping a stream.
    Null,
}

/// Who sent the request on a connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestSender {
    /// Anyone, over TCP.
    Client,
    /// Anyone who can reach this node's mesh endpoint. Unless an owner policy
    /// is enforced, the HTTP tunnel serves callers that never joined.
    MeshCaller,
    /// A node this one admitted to the mesh.
    AdmittedPeer,
}

pub(crate) struct CapturedResponseStream {
    stream: tokio::io::DuplexStream,
    disconnected: watch::Sender<bool>,
}

impl Drop for CapturedResponseStream {
    fn drop(&mut self) {
        let _ = self.disconnected.send(true);
    }
}

impl AsyncRead for CapturedResponseStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().stream).poll_read(cx, buf)
    }
}

impl From<TcpStream> for ClientStream {
    fn from(stream: TcpStream) -> Self {
        Self::Tcp {
            stream,
            anthropic: false,
            read_state: AtomicTcpReadState::new(),
            identity: Box::default(),
        }
    }
}

impl ClientStream {
    pub(crate) fn capture_pair(capacity: usize) -> (Self, CapturedResponseStream) {
        let (writer, reader) = tokio::io::duplex(capacity.max(1));
        let (disconnect_tx, disconnect_rx) = watch::channel(false);
        (
            Self::Capture {
                stream: writer,
                disconnected: disconnect_rx,
            },
            CapturedResponseStream {
                stream: reader,
                disconnected: disconnect_tx,
            },
        )
    }

    pub(crate) fn with_read_prefix(self, prefix: Vec<u8>) -> Self {
        if prefix.is_empty() {
            return self;
        }
        Self::Prefixed {
            stream: Box::new(self),
            prefix: std::io::Cursor::new(prefix),
        }
    }

    pub(crate) fn add_response_metadata(
        &mut self,
        headers: Vec<(String, String)>,
    ) -> std::io::Result<()> {
        if headers.is_empty() {
            return Ok(());
        }
        if let Self::Metadata { metadata, .. } = self {
            return metadata.add(headers);
        }
        let original = std::mem::replace(self, Self::Null);
        *self = original.with_response_metadata(headers);
        Ok(())
    }
    /// Headers the host itself writes on this response, over any upstream's.
    pub(crate) fn set_host_response_headers(
        &mut self,
        headers: Vec<(&'static str, String)>,
    ) -> bool {
        if !matches!(self, Self::Metadata { .. }) {
            let original = std::mem::replace(self, Self::Null);
            *self = Self::Metadata {
                stream: Box::new(original),
                metadata: Box::new(ResponseMetadata::new(Vec::new())),
            };
        }
        match self {
            Self::Metadata { metadata, .. } => metadata.set_host(headers),
            _ => false,
        }
    }
    /// Takes back a host header not yet sent. Never starts a header writer:
    /// bytes already flowing must not be read as a new head.
    pub(crate) fn drop_host_response_header(&mut self, name: &str) {
        if let Self::Metadata { metadata, .. } = self {
            metadata.drop_host(name);
        }
    }
    pub(crate) fn with_response_metadata(self, headers: Vec<(String, String)>) -> Self {
        if headers.is_empty() {
            return self;
        }
        Self::Metadata {
            stream: Box::new(self),
            metadata: Box::new(ResponseMetadata::new(headers)),
        }
    }
    /// Observe only bytes actually accepted by the final downstream writer.
    pub(crate) fn with_wire_bytes_observer(self, observer: Arc<dyn WireBytesObserver>) -> Self {
        Self::Observed {
            stream: Box::new(self),
            tap: Box::new(HttpResponseByteTap::new(observer)),
        }
    }

    /// Observe the bytes written from here on with `observer` too, until
    /// [`Self::stop_observing`].
    pub(crate) fn observe(&mut self, observer: Arc<dyn WireBytesObserver>) {
        let original = std::mem::replace(self, Self::Null);
        *self = original.with_wire_bytes_observer(observer);
    }

    /// Stop observing with `observer`, wherever a later wrapper put its
    /// layer. The observer is finished as cancelled unless the response it
    /// saw already ended.
    pub(crate) fn stop_observing(&mut self, observer: &Arc<dyn WireBytesObserver>) {
        match self {
            Self::Observed { tap, .. } if tap.observes(observer) => {
                let Self::Observed { stream, .. } = std::mem::replace(self, Self::Null) else {
                    unreachable!("matched above");
                };
                *self = *stream;
            }
            Self::Observed { stream, .. } | Self::Metadata { stream, .. } => {
                stream.stop_observing(observer);
            }
            _ => {}
        }
    }

    /// Mark upstream timeout/cancellation explicitly before transport shutdown.
    /// Every observer on the stream is told, not only the outermost: a
    /// layer added for one attempt (`Self::observe`) must not hide the
    /// outcome from the exchange session below it.
    pub(crate) fn finish_wire_bytes(&mut self, incomplete: WireBytesIncomplete) {
        match self {
            Self::Observed { stream, tap } => {
                tap.finish(Some(incomplete));
                stream.finish_wire_bytes(incomplete);
            }
            Self::Metadata { stream, .. } | Self::Prefixed { stream, .. } => {
                stream.finish_wire_bytes(incomplete);
            }
            _ => {}
        }
    }

    /// Report a host-observed execution outcome to every observer on the
    /// stream.
    pub(crate) fn record_exchange_outcome(&self, outcome: &str) {
        match self {
            Self::Observed { stream, tap } => {
                tap.execution_outcome(outcome);
                stream.record_exchange_outcome(outcome);
            }
            Self::Metadata { stream, .. } | Self::Prefixed { stream, .. } => {
                stream.record_exchange_outcome(outcome);
            }
            _ => {}
        }
    }

    /// Keep what the client's request decides about its response: the dialect
    /// of one this node builds itself, and the header lines that every one of
    /// them, relayed or not, carries.
    pub(crate) fn set_client_request(&mut self, path: &str, request_lines: String) {
        let messages = matches!(
            path.split('?').next(),
            Some("/v1/messages" | "/v1/messages/count_tokens")
        );
        match self {
            Self::Metadata { stream, .. }
            | Self::Observed { stream, .. }
            | Self::Prefixed { stream, .. } => stream.set_client_request(path, request_lines),
            Self::Tcp {
                anthropic,
                identity,
                ..
            }
            | Self::Quic {
                anthropic,
                identity,
                ..
            } => {
                *anthropic = messages;
                **identity = ResponseIdentity::holding(request_lines);
            }
            // Neither answers a client over HTTP.
            Self::Capture { .. } | Self::Null => {}
        }
    }

    pub(crate) fn is_anthropic(&self) -> bool {
        match self {
            Self::Metadata { stream, .. } => stream.is_anthropic(),
            Self::Observed { stream, .. } => stream.is_anthropic(),
            Self::Prefixed { stream, .. } => stream.is_anthropic(),
            Self::Tcp { anthropic, .. } | Self::Quic { anthropic, .. } => *anthropic,
            Self::Capture { .. } | Self::Null => false,
        }
    }

    /// Whether a mesh peer sent this request over its authenticated QUIC
    /// tunnel, rather than a local client over TCP.
    pub(crate) fn is_mesh_peer(&self) -> bool {
        self.sender() != RequestSender::Client
    }

    pub(crate) fn sender(&self) -> RequestSender {
        match self {
            Self::Metadata { stream, .. }
            | Self::Observed { stream, .. }
            | Self::Prefixed { stream, .. } => stream.sender(),
            Self::Quic { admitted: true, .. } => RequestSender::AdmittedPeer,
            Self::Quic { .. } => RequestSender::MeshCaller,
            Self::Tcp { .. } | Self::Capture { .. } | Self::Null => RequestSender::Client,
        }
    }

    pub(crate) fn from_quic_with_prefix(
        recv: iroh::endpoint::RecvStream,
        send: iroh::endpoint::SendStream,
        prefix: Vec<u8>,
    ) -> Self {
        Self::Quic {
            stream: tokio::io::join(recv, send),
            anthropic: false,
            identity: Box::default(),
            prefix: std::io::Cursor::new(prefix),
            admitted: false,
        }
    }

    /// Say whether the tunnel's authenticated remote is an admitted peer.
    pub(crate) fn with_admitted_peer(mut self, is_one: bool) -> Self {
        if let Self::Quic { admitted, .. } = &mut self {
            *admitted = is_one;
        }
        self
    }

    pub(crate) async fn connect<A: tokio::net::ToSocketAddrs>(addr: A) -> std::io::Result<Self> {
        TcpStream::connect(addr).await.map(Self::from)
    }

    /// A discard sink with no real downstream socket — see [`Self::Null`].
    #[cfg(test)]
    pub(crate) fn null() -> Self {
        Self::Null
    }

    pub(crate) fn set_nodelay(&self, nodelay: bool) -> std::io::Result<()> {
        match self {
            Self::Metadata { stream, .. } => stream.set_nodelay(nodelay),
            Self::Observed { stream, .. } => stream.set_nodelay(nodelay),
            Self::Prefixed { stream, .. } => stream.set_nodelay(nodelay),
            Self::Tcp { stream, .. } => stream.set_nodelay(nodelay),
            Self::Quic { .. } | Self::Capture { .. } => Ok(()),
            Self::Null => Ok(()),
        }
    }

    /// Whether this stream carries any exchange-scoped metadata or wire-bytes
    /// observer wrapper.
    pub(crate) fn has_exchange_wrappers(&self) -> bool {
        let mut current = self;
        loop {
            match current {
                Self::Metadata { .. } | Self::Observed { .. } => return true,
                Self::Prefixed { stream, .. } => current = stream,
                Self::Tcp { .. } | Self::Quic { .. } | Self::Capture { .. } | Self::Null => {
                    return false;
                }
            }
        }
    }

    /// Wait until the downstream can no longer receive a response.
    ///
    /// TCP resets are detected without consuming pipelined request bytes. For
    /// QUIC, the peer dropping or resetting its receive half completes the
    /// response send stream's `stopped` future. A clean acknowledgement after
    /// a locally finished response is not a disconnect signal.
    pub(crate) async fn wait_for_response_disconnect(&self) -> bool {
        let mut current = self;
        loop {
            match current {
                Self::Metadata { stream, .. }
                | Self::Observed { stream, .. }
                | Self::Prefixed { stream, .. } => current = stream,
                Self::Tcp {
                    stream, read_state, ..
                } => return wait_for_tcp_response_disconnect(stream, read_state).await,
                Self::Quic { stream, .. } => {
                    return match stream.writer().stopped().await {
                        Ok(Some(_)) | Err(_) => true,
                        Ok(None) => std::future::pending::<bool>().await,
                    };
                }
                Self::Capture { disconnected, .. } => {
                    let mut disconnected = disconnected.clone();
                    loop {
                        if *disconnected.borrow() {
                            return true;
                        }
                        if disconnected.changed().await.is_err() {
                            return true;
                        }
                    }
                }
                // No real client to disconnect -- never report one, so a relay
                // into the discard sink always runs to its own natural completion
                // instead of racing a phantom cancellation.
                Self::Null => return std::future::pending::<bool>().await,
            }
        }
    }

    /// A separately owned disconnect signal for response relays that already
    /// hold `&mut self` while waiting on an upstream body.
    ///
    /// Socket transports discover disconnects through their own read/write
    /// operations. In-process capture has an independent reader whose drop is
    /// the downstream cancellation signal, so its receiver can be cloned and
    /// raced against a blocked upstream read without borrowing this stream.
    pub(crate) fn captured_response_disconnect(&self) -> Option<watch::Receiver<bool>> {
        match self {
            Self::Metadata { stream, .. }
            | Self::Observed { stream, .. }
            | Self::Prefixed { stream, .. } => stream.captured_response_disconnect(),
            Self::Capture { disconnected, .. } => Some(disconnected.clone()),
            Self::Tcp { .. } | Self::Quic { .. } | Self::Null => None,
        }
    }

    pub(crate) fn peer_addr(&self) -> std::io::Result<SocketAddr> {
        match self {
            Self::Metadata { stream, .. } => stream.peer_addr(),
            Self::Observed { stream, .. } => stream.peer_addr(),
            Self::Prefixed { stream, .. } => stream.peer_addr(),
            Self::Tcp { stream, .. } => stream.peer_addr(),
            Self::Quic { .. } => Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "QUIC ingress does not expose a socket address",
            )),
            Self::Capture { .. } => Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "in-process response capture has no socket address",
            )),
            Self::Null => Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "the discard sink has no socket address",
            )),
        }
    }
}

impl AsyncRead for ClientStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Metadata { stream, .. } => Pin::new(stream.as_mut()).poll_read(cx, buf),
            Self::Observed { stream, .. } => Pin::new(stream.as_mut()).poll_read(cx, buf),
            Self::Prefixed { stream, prefix } => {
                let position = prefix.position() as usize;
                let bytes = prefix.get_ref();
                if position < bytes.len() {
                    let count = buf.remaining().min(bytes.len() - position);
                    buf.put_slice(&bytes[position..position + count]);
                    prefix.set_position((position + count) as u64);
                    Poll::Ready(Ok(()))
                } else {
                    Pin::new(stream.as_mut()).poll_read(cx, buf)
                }
            }
            Self::Tcp { stream, .. } => Pin::new(stream).poll_read(cx, buf),
            Self::Quic { stream, prefix, .. } => {
                let position = prefix.position() as usize;
                let bytes = prefix.get_ref();
                if position < bytes.len() {
                    let count = buf.remaining().min(bytes.len() - position);
                    buf.put_slice(&bytes[position..position + count]);
                    prefix.set_position((position + count) as u64);
                    Poll::Ready(Ok(()))
                } else {
                    Pin::new(stream).poll_read(cx, buf)
                }
            }
            Self::Capture { stream, .. } => Pin::new(stream).poll_read(cx, buf),
            // Immediate EOF -- 0 bytes filled, buf untouched -- rather than
            // pending forever, so nothing that unexpectedly tries to read a
            // request body back off this sink can hang.
            Self::Null => Poll::Ready(Ok(())),
        }
    }
}

fn write_failure(error: &std::io::Error) -> WireBytesIncomplete {
    if is_disconnect_kind(error.kind()) {
        WireBytesIncomplete::Cancelled
    } else {
        WireBytesIncomplete::TransportError
    }
}

impl AsyncWrite for ClientStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        match self.get_mut() {
            Self::Metadata { stream, metadata } => metadata.poll_write(stream.as_mut(), cx, buf),
            Self::Observed { stream, tap } => {
                let result = Pin::new(stream.as_mut()).poll_write(cx, buf);
                match &result {
                    Poll::Ready(Ok(count)) => tap.update(&buf[..*count]),
                    Poll::Ready(Err(error)) => tap.finish(Some(write_failure(error))),
                    Poll::Pending => {}
                }
                result
            }
            Self::Prefixed { stream, .. } => Pin::new(stream.as_mut()).poll_write(cx, buf),
            Self::Tcp {
                stream, identity, ..
            } => identity.poll_write(stream, cx, buf),
            Self::Quic {
                stream, identity, ..
            } => identity.poll_write(stream, cx, buf),
            Self::Capture { stream, .. } => Pin::new(stream).poll_write(cx, buf),
            // Discard -- claim the whole buffer was written, same as writing
            // to `/dev/null`, so callers see no backpressure and no error.
            Self::Null => Poll::Ready(Ok(buf.len())),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Metadata { stream, metadata } => {
                std::task::ready!(metadata.poll_emit_prefix(stream, cx))?;
                Pin::new(stream.as_mut()).poll_flush(cx)
            }
            Self::Observed { stream, tap } => {
                let result = Pin::new(stream.as_mut()).poll_flush(cx);
                if let Poll::Ready(Err(error)) = &result {
                    tap.finish(Some(write_failure(error)));
                }
                result
            }
            Self::Prefixed { stream, .. } => Pin::new(stream.as_mut()).poll_flush(cx),
            Self::Tcp {
                stream, identity, ..
            } => identity.poll_flush(stream, cx),
            Self::Quic {
                stream, identity, ..
            } => identity.poll_flush(stream, cx),
            Self::Capture { stream, .. } => Pin::new(stream).poll_flush(cx),
            Self::Null => Poll::Ready(Ok(())),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Metadata { stream, metadata } => metadata.poll_shutdown(stream, cx),
            Self::Observed { stream, tap } => {
                let result = Pin::new(stream.as_mut()).poll_shutdown(cx);
                match &result {
                    Poll::Ready(Ok(())) => tap.finish(None),
                    Poll::Ready(Err(error)) => tap.finish(Some(write_failure(error))),
                    Poll::Pending => {}
                }
                result
            }
            Self::Prefixed { stream, .. } => Pin::new(stream.as_mut()).poll_shutdown(cx),
            Self::Tcp {
                stream, identity, ..
            } => identity.poll_shutdown(stream, cx),
            Self::Quic {
                stream, identity, ..
            } => identity.poll_shutdown(stream, cx),
            Self::Capture { stream, .. } => Pin::new(stream).poll_shutdown(cx),
            Self::Null => Poll::Ready(Ok(())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::{Endpoint, SecretKey};
    use skippy_inference_api::wire_bytes::{WireBytesCommitment, commit_wire_bytes};
    use std::sync::Mutex;
    use tokio::time::{Duration, timeout};

    #[derive(Default)]
    struct ByteRecorder {
        bytes: Mutex<Vec<u8>>,
        terminals: Mutex<Vec<WireBytesCommitment>>,
        status: Mutex<Option<u16>>,
        outcomes: Mutex<Vec<String>>,
    }

    impl WireBytesObserver for ByteRecorder {
        fn response_status(&self, status: u16) {
            *self.status.lock().unwrap() = Some(status);
        }
        fn execution_outcome(&self, outcome: &str) {
            self.outcomes.lock().unwrap().push(outcome.to_owned());
        }
        fn try_chunk(&self, offset: u64, bytes: &[u8]) -> bool {
            let mut captured = self.bytes.lock().unwrap();
            assert_eq!(offset, captured.len() as u64);
            captured.extend_from_slice(bytes);
            true
        }
        fn finish(&self, commitment: WireBytesCommitment) {
            self.terminals.lock().unwrap().push(commitment);
        }
    }

    #[tokio::test]
    async fn final_tcp_tap_streams_first_frame_before_the_next_frame_exists() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (server, _) = listener.accept().await.unwrap();
        let observer = Arc::new(ByteRecorder::default());
        let mut writer = ClientStream::from(server).with_wire_bytes_observer(observer.clone());
        let header =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nAuthorization: hidden\r\n\r\n";
        let first_frame = b"data: first\n\n";
        writer.write_all(header).await.unwrap();
        writer.write_all(b"d\r\ndata: first\n\n\r\n").await.unwrap();
        let mut reader = client;
        let mut first_wire = vec![0; header.len() + 18];
        timeout(Duration::from_secs(2), reader.read_exact(&mut first_wire))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&first_wire[header.len()..], b"d\r\ndata: first\n\n\r\n");
        assert_eq!(*observer.bytes.lock().unwrap(), first_frame);
        assert!(observer.terminals.lock().unwrap().is_empty());
        writer
            .write_all(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
            .await
            .unwrap();
        writer.shutdown().await.unwrap();
        let mut tail = Vec::new();
        reader.read_to_end(&mut tail).await.unwrap();
        assert_eq!(tail, b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n");
        assert_eq!(*observer.status.lock().unwrap(), Some(200));
        assert_eq!(
            observer.terminals.lock().unwrap().as_slice(),
            &[commit_wire_bytes(b"data: first\n\ndata: [DONE]\n\n")]
        );
    }

    /// The exchange session observes the whole response; an attempt adds its
    /// own observer on top. A mid-stream failure must reach both, or the
    /// session reads an until-close response that was cut short as complete
    /// and loses the outcome label.
    #[tokio::test]
    async fn a_stream_failure_reaches_every_stacked_observer() {
        use tokio::io::AsyncWriteExt;
        let session = Arc::new(ByteRecorder::default());
        let attempt = Arc::new(ByteRecorder::default());
        let mut stream = ClientStream::null()
            .with_wire_bytes_observer(session.clone())
            .with_response_metadata(vec![("x-plugin-test".into(), "1".into())]);
        let attempt_observer: Arc<dyn WireBytesObserver> = attempt.clone();
        stream.observe(attempt_observer.clone());
        // no Content-Length and no chunking: the entity runs until close
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: partial")
            .await
            .unwrap();
        stream.record_exchange_outcome("transport_error");
        stream.finish_wire_bytes(WireBytesIncomplete::TransportError);
        stream.stop_observing(&attempt_observer);
        stream.shutdown().await.unwrap();

        for (name, observer) in [("session", &session), ("attempt", &attempt)] {
            assert_eq!(
                *observer.outcomes.lock().unwrap(),
                ["transport_error"],
                "{name} observer lost the outcome"
            );
            let terminals = observer.terminals.lock().unwrap();
            assert_eq!(terminals.len(), 1, "{name} observer terminals");
            assert_eq!(
                terminals[0].incomplete,
                Some(WireBytesIncomplete::TransportError),
                "{name} observer read a truncated response as complete"
            );
        }
    }

    const TEST_ALPN: &[u8] = b"mesh-llm/client-stream-test/1";

    #[tokio::test]
    async fn null_stream_discards_writes_without_error() {
        use tokio::io::AsyncWriteExt;

        let mut sink = ClientStream::null();
        let written = sink.write(b"replayed response bytes").await.unwrap();
        assert_eq!(written, "replayed response bytes".len());
        sink.flush().await.unwrap();
        sink.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn null_stream_read_reports_immediate_eof() {
        use tokio::io::AsyncReadExt;

        let mut sink = ClientStream::null();
        let mut buf = [0u8; 8];
        let n = sink.read(&mut buf).await.unwrap();
        assert_eq!(n, 0, "the discard sink must report EOF, never pend forever");
    }

    #[tokio::test]
    async fn null_stream_never_reports_a_response_disconnect() {
        let sink = ClientStream::null();
        // No real client to disconnect; a relay into the sink must run to its
        // own natural completion rather than racing a phantom cancellation.
        assert!(
            timeout(
                Duration::from_millis(50),
                sink.wait_for_response_disconnect()
            )
            .await
            .is_err(),
            "the discard sink must never resolve a disconnect signal"
        );
    }

    #[test]
    fn null_stream_set_nodelay_and_peer_addr_are_inert() {
        let sink = ClientStream::null();
        assert!(sink.set_nodelay(true).is_ok());
        assert!(sink.peer_addr().is_err());
    }

    #[tokio::test]
    async fn quic_stop_sending_reports_response_disconnect() {
        let server = Endpoint::builder(iroh::endpoint::presets::Minimal)
            .secret_key(SecretKey::generate())
            .alpns(vec![TEST_ALPN.to_vec()])
            .relay_mode(iroh::endpoint::RelayMode::Disabled)
            .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .bind()
            .await
            .unwrap();
        let server_endpoint = server.clone();
        let accepted = tokio::spawn(async move {
            let incoming = server_endpoint.accept().await.expect("connection arrives");
            let connection = incoming.await.expect("connection negotiates");
            let (send, recv) = connection.accept_bi().await.expect("stream arrives");
            ClientStream::from_quic_with_prefix(recv, send, Vec::new())
        });

        let client = Endpoint::builder(iroh::endpoint::presets::Minimal)
            .secret_key(SecretKey::generate())
            .relay_mode(iroh::endpoint::RelayMode::Disabled)
            .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .bind()
            .await
            .unwrap();
        let connection = client.connect(server.addr(), TEST_ALPN).await.unwrap();
        let (mut request_send, mut response_recv) = connection.open_bi().await.unwrap();
        request_send.write_all(b"request").await.unwrap();
        let downstream = accepted.await.unwrap();

        response_recv.stop(42u32.into()).unwrap();
        assert!(
            timeout(
                Duration::from_secs(2),
                downstream.wait_for_response_disconnect()
            )
            .await
            .expect("STOP_SENDING must reach the response sender")
        );

        client.close().await;
        server.close().await;
    }

    #[tokio::test]
    async fn tcp_reset_reports_response_disconnect() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (server, _) = listener.accept().await.unwrap();
        let downstream = ClientStream::from(server);

        // Windows observes a reset after FIN only on a subsequent write.
        if cfg!(unix) {
            client.shutdown().await.unwrap();
            assert!(
                timeout(
                    Duration::from_millis(50),
                    downstream.wait_for_response_disconnect(),
                )
                .await
                .is_err(),
                "clean TCP half-close must stay pending while the client can still read"
            );
        }

        socket2::SockRef::from(&client)
            .set_linger(Some(Duration::ZERO))
            .unwrap();
        drop(client);

        assert!(
            timeout(
                Duration::from_secs(2),
                downstream.wait_for_response_disconnect(),
            )
            .await
            .expect("TCP RST after half-close must resolve response disconnect"),
            "expected disconnect=true after TCP RST"
        );

        assert!(
            timeout(
                Duration::from_millis(50),
                downstream.wait_for_response_disconnect(),
            )
            .await
            .expect("sticky disconnected state must resolve immediately")
        );
    }

    #[tokio::test]
    async fn has_exchange_wrappers_detects_metadata_and_observed_through_prefixes() {
        let observer = Arc::new(ByteRecorder::default());
        let (capture, reader) = ClientStream::capture_pair(16);

        assert!(!ClientStream::null().has_exchange_wrappers());
        assert!(
            !ClientStream::null()
                .with_read_prefix(b"GET / HTTP/1.1\r\n\r\n".to_vec())
                .has_exchange_wrappers()
        );
        assert!(!capture.has_exchange_wrappers());

        let with_meta = ClientStream::null()
            .with_response_metadata(vec![("x-test".into(), "1".into())])
            .with_read_prefix(b"abc".to_vec());
        assert!(with_meta.has_exchange_wrappers());

        let with_obs = capture
            .with_wire_bytes_observer(observer)
            .with_read_prefix(b"abc".to_vec())
            .with_response_metadata(vec![("x-test".into(), "2".into())]);
        assert!(with_obs.has_exchange_wrappers());

        drop(reader);
        assert!(
            timeout(
                Duration::from_secs(1),
                with_obs.wait_for_response_disconnect(),
            )
            .await
            .expect("iterative unwrap must propagate Capture disconnect")
        );
    }

    #[tokio::test]
    async fn capture_disconnect_ignores_false_watch_updates_until_true() {
        let (writer, _reader) = tokio::io::duplex(16);
        let (tx, rx) = watch::channel(false);
        let stream = ClientStream::Capture {
            stream: writer,
            disconnected: rx,
        };

        tx.send(false).unwrap();
        assert!(
            timeout(
                Duration::from_millis(50),
                stream.wait_for_response_disconnect(),
            )
            .await
            .is_err(),
            "false watch update must not resolve disconnect"
        );

        tx.send(true).unwrap();
        assert!(
            timeout(
                Duration::from_secs(1),
                stream.wait_for_response_disconnect(),
            )
            .await
            .expect("true watch update must resolve disconnect")
        );
    }
}
