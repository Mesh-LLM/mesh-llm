use crate::logging::OpenAiStreamArtifactCapture;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::response::common::is_disconnect_io_error;
use crate::network::openai::response::probe::{MESH_SERVED_BY_HEADER, REQUEST_ID_HEADER};
use crate::network::openai::response::served_model_headers::{
    SERVED_MODEL_CANONICAL_REF_HEADER, SERVED_WEIGHTS_DIGEST_HEADER, ServedModelHeaders,
};
use bytes::Bytes;
use mesh_llm_events::logging::identifiers::RequestId;
use rand::RngExt;
use serde::Serialize;
use skippy_inference_api::lifecycle::{CLIENT_NONCE_HEADER, CLIENT_NONCE_ORIGIN_HEADER};
use skippy_inference_api::wire_bytes::WireBytesIncomplete;
use skippy_inference_api::{ChatCompletionChunk, InferenceError, StreamCancelReason};
use std::future::Future;
use std::io;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

const MESH_REQUEST_ID_HEADER: &str = "x-mesh-request-id";
const OBFUSCATION_BLOCK_BYTES: usize = 256;
const OBFUSCATION_PLACEHOLDER_OVERHEAD: usize = 17;
const URL_SAFE_BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const STREAM_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

#[cfg(test)]
tokio::task_local! {
    pub(super) static TEST_STREAM_WRITE_TIMEOUT: Duration;
}

fn stream_write_timeout() -> Duration {
    #[cfg(test)]
    if let Ok(timeout) = TEST_STREAM_WRITE_TIMEOUT.try_with(|timeout| *timeout) {
        return timeout;
    }
    STREAM_WRITE_TIMEOUT
}

pub(super) fn is_header_value_safe(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte == b'\t' || (0x20..=0x7e).contains(&byte))
}

#[derive(Clone, Copy)]
pub(crate) struct ChatResponseHead<'a> {
    pub(crate) status_code: u16,
    pub(crate) reason: &'a str,
    pub(crate) request_id: RequestId,
    pub(crate) served_by: Option<&'a str>,
    pub(crate) served_model: Option<&'a ServedModelHeaders>,
    pub(crate) client_nonce: &'a str,
    pub(crate) nonce_origin: Option<&'a str>,
    pub(crate) capsule_id: Option<&'a str>,
    pub(crate) exchange_id: Option<&'a str>,
    pub(crate) retry_after_secs: Option<u64>,
}

#[derive(Default)]
pub(crate) struct ChatStreamTrailers;

#[derive(Debug)]
pub(crate) enum TransportWriteError {
    Io(io::Error),
    WriteTimeout,
}

impl TransportWriteError {
    pub(crate) fn is_client_disconnect(&self) -> bool {
        match self {
            Self::Io(err) => is_disconnect_io_error(err),
            Self::WriteTimeout => false,
        }
    }

    pub(crate) fn cancel_reason(&self) -> StreamCancelReason {
        match self {
            Self::Io(_) => StreamCancelReason::ClientDisconnected,
            Self::WriteTimeout => StreamCancelReason::DownstreamWriteTimeout,
        }
    }
}

pub(crate) trait ResponseExchangeSink: Send {
    type StreamSink: CommittedChatStreamSink;

    fn wait_disconnect(&self) -> impl Future<Output = Option<StreamCancelReason>> + Send + '_;

    fn send_unary_json(
        self,
        head: ChatResponseHead<'_>,
        body: Bytes,
    ) -> impl Future<Output = Result<(), TransportWriteError>> + Send;

    fn begin_stream<'a>(
        self,
        head: ChatResponseHead<'a>,
        stream_id: &'a str,
        initial_chunks: &'a [ChatCompletionChunk],
        obfuscate_requested: bool,
        artifact_capture: &'a mut Option<OpenAiStreamArtifactCapture>,
    ) -> impl Future<Output = Result<Self::StreamSink, TransportWriteError>> + Send;
}

pub(crate) trait CommittedChatStreamSink: Send {
    fn wait_disconnect(&self) -> impl Future<Output = Option<StreamCancelReason>> + Send + '_;

    fn send_chunks<'a>(
        &'a mut self,
        stream_id: &'a str,
        chunks: &'a [ChatCompletionChunk],
        obfuscate_requested: bool,
        artifact_capture: &'a mut Option<OpenAiStreamArtifactCapture>,
    ) -> impl Future<Output = Result<(), TransportWriteError>> + Send;

    fn finish_ok<'a>(
        self,
        trailers: &'a ChatStreamTrailers,
        artifact_capture: &'a mut Option<OpenAiStreamArtifactCapture>,
    ) -> impl Future<Output = Result<(), TransportWriteError>> + Send;

    fn finish_mid_stream_error(
        self,
        err: &InferenceError,
    ) -> impl Future<Output = Result<(), TransportWriteError>> + Send;
}

struct HeaderWriter<'a> {
    buf: &'a mut Vec<u8>,
}

impl<'a> HeaderWriter<'a> {
    fn new(buf: &'a mut Vec<u8>) -> Self {
        Self { buf }
    }

    fn status_line(&mut self, status_code: u16, reason: &str) {
        let safe_reason = if is_header_value_safe(reason) {
            reason
        } else {
            "Error"
        };
        let mut status_buf = [0u8; 8];
        let status_str = format_u64(u64::from(status_code), &mut status_buf);
        self.buf.extend_from_slice(b"HTTP/1.1 ");
        self.buf.extend_from_slice(status_str.as_bytes());
        self.buf.push(b' ');
        self.buf.extend_from_slice(safe_reason.as_bytes());
        self.buf.extend_from_slice(b"\r\n");
    }

    fn push(&mut self, name: &str, value: &str) {
        if !is_header_value_safe(value) {
            return;
        }
        self.buf.extend_from_slice(name.as_bytes());
        self.buf.extend_from_slice(b": ");
        self.buf.extend_from_slice(value.as_bytes());
        self.buf.extend_from_slice(b"\r\n");
    }

    fn push_common(&mut self, head: &ChatResponseHead<'_>, include_served_model: bool) {
        let mut req_id_buf = [0u8; 36];
        let request_id_str = head
            .request_id
            .as_uuid()
            .hyphenated()
            .encode_lower(&mut req_id_buf);
        self.push(REQUEST_ID_HEADER, request_id_str);
        self.push(MESH_REQUEST_ID_HEADER, request_id_str);
        if let Some(served_by) = head.served_by {
            self.push(MESH_SERVED_BY_HEADER, served_by);
        }
        self.push(CLIENT_NONCE_HEADER.as_str(), head.client_nonce);
        if let Some(origin) = head.nonce_origin {
            self.push(CLIENT_NONCE_ORIGIN_HEADER.as_str(), origin);
        }
        if let Some(capsule_id) = head.capsule_id {
            self.push("x-capsule-id", capsule_id);
        }
        if let Some(exchange_id) = head.exchange_id {
            self.push("x-exchange-id", exchange_id);
        }
        if let Some(secs) = head.retry_after_secs {
            let mut retry_buf = [0u8; 20];
            self.push("Retry-After", format_u64(secs, &mut retry_buf));
        }
        if include_served_model && let Some(served_model) = head.served_model {
            if let Some(digest) = served_model.weights_digest.as_deref() {
                self.push(SERVED_WEIGHTS_DIGEST_HEADER, digest);
            }
            if let Some(canonical_ref) = served_model.canonical_ref.as_deref() {
                self.push(SERVED_MODEL_CANONICAL_REF_HEADER, canonical_ref);
            }
        }
    }

    fn finish(self) {
        self.buf.extend_from_slice(b"\r\n");
    }
}

fn format_u64(mut value: u64, buf: &mut [u8]) -> &str {
    let mut cursor = buf.len();
    loop {
        cursor -= 1;
        buf[cursor] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    std::str::from_utf8(&buf[cursor..]).unwrap_or("0")
}

struct ChatCompletionChunkRef<'a> {
    id: &'a str,
    chunk: &'a ChatCompletionChunk,
}

impl Serialize for ChatCompletionChunkRef<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        let mut len = 7 + usize::from(self.chunk.emit_usage);
        if self.chunk.timings.is_some() {
            len += 1;
        }
        if self.chunk.receipt.is_some() {
            len += 1;
        }
        let mut state = serializer.serialize_struct("ChatCompletionChunk", len)?;
        state.serialize_field("id", self.id)?;
        state.serialize_field("object", &self.chunk.object)?;
        state.serialize_field("created", &self.chunk.created)?;
        state.serialize_field("model", &self.chunk.model)?;
        state.serialize_field("service_tier", &self.chunk.service_tier)?;
        state.serialize_field("choices", &self.chunk.choices)?;
        if self.chunk.emit_usage {
            state.serialize_field("usage", &self.chunk.usage)?;
        }
        if let Some(timings) = &self.chunk.timings {
            state.serialize_field("timings", timings)?;
        }
        if let Some(receipt) = &self.chunk.receipt {
            state.serialize_field("receipt", receipt)?;
        }
        state.end()
    }
}

pub(super) struct BufferedCsprng {
    buf: [u8; 1024],
    pos: usize,
}

impl BufferedCsprng {
    pub(super) fn new() -> Self {
        Self {
            buf: [0u8; 1024],
            pos: 1024,
        }
    }

    pub(super) fn take_bytes(&mut self, len: usize) -> &[u8] {
        debug_assert!(len <= self.buf.len());
        if self.buf.len() - self.pos < len {
            rand::rng().fill(&mut self.buf);
            self.pos = 0;
        }
        let start = self.pos;
        self.pos += len;
        &self.buf[start..self.pos]
    }
}

pub(super) fn append_sse_chunk_to_buf(
    buf: &mut Vec<u8>,
    stream_id: &str,
    chunk: &ChatCompletionChunk,
    obfuscate: bool,
    rng: &mut BufferedCsprng,
    capture: &mut Option<OpenAiStreamArtifactCapture>,
) -> io::Result<()> {
    let frame_start = buf.len();
    buf.extend_from_slice(b"data: ");
    let json_start = buf.len();
    serde_json::to_writer(
        &mut *buf,
        &ChatCompletionChunkRef {
            id: stream_id,
            chunk,
        },
    )
    .map_err(io::Error::other)?;
    if obfuscate {
        let json_len = buf.len() - json_start;
        let placeholder_bytes = json_len + OBFUSCATION_PLACEHOLDER_OVERHEAD;
        let padding_len = OBFUSCATION_BLOCK_BYTES - (placeholder_bytes % OBFUSCATION_BLOCK_BYTES);
        let random_bytes = rng.take_bytes(padding_len);
        let popped = buf.pop();
        debug_assert_eq!(popped, Some(b'}'));
        buf.extend_from_slice(b",\"obfuscation\":\"");
        for &byte in random_bytes {
            buf.push(URL_SAFE_BASE64_ALPHABET[usize::from(byte) % 64]);
        }
        buf.extend_from_slice(b"\"}");
    }
    buf.extend_from_slice(b"\n\n");
    if let Some(cap) = capture.as_mut() {
        cap.push(&buf[frame_start..]);
    }
    Ok(())
}

async fn write_all_and_flush_bounded(
    client: &mut ClientStream,
    bytes: &[u8],
) -> Result<(), TransportWriteError> {
    let timeout = stream_write_timeout();
    let result = tokio::time::timeout(timeout, async {
        client.write_all(bytes).await?;
        client.flush().await
    })
    .await;
    match result {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => {
            mark_transport_error(client);
            Err(TransportWriteError::Io(err))
        }
        Err(_) => {
            mark_transport_error(client);
            Err(TransportWriteError::WriteTimeout)
        }
    }
}

fn mark_transport_error(client: &mut ClientStream) {
    client.record_exchange_outcome("transport_error");
    client.finish_wire_bytes(WireBytesIncomplete::TransportError);
}

pub(crate) struct Http1SseSink<'a> {
    client: &'a mut ClientStream,
}

impl<'a> Http1SseSink<'a> {
    pub(crate) fn new(client: &'a mut ClientStream) -> Self {
        Self { client }
    }
}

pub(crate) struct Http1CommittedStreamSink<'a> {
    client: &'a mut ClientStream,
    frame_buf: Vec<u8>,
    rng: BufferedCsprng,
}

impl<'s> ResponseExchangeSink for Http1SseSink<'s> {
    type StreamSink = Http1CommittedStreamSink<'s>;

    async fn wait_disconnect(&self) -> Option<StreamCancelReason> {
        if self.client.wait_for_response_disconnect().await {
            Some(StreamCancelReason::ClientDisconnected)
        } else {
            std::future::pending().await
        }
    }

    async fn send_unary_json(
        self,
        head: ChatResponseHead<'_>,
        body: Bytes,
    ) -> Result<(), TransportWriteError> {
        let mut head_buf = Vec::with_capacity(512);
        let mut len_buf = [0u8; 20];
        let mut writer = HeaderWriter::new(&mut head_buf);
        writer.status_line(head.status_code, head.reason);
        writer.push("Content-Type", "application/json");
        writer.push(
            "Content-Length",
            format_u64(body.len() as u64, &mut len_buf),
        );
        writer.push("Connection", "close");
        writer.push_common(&head, (200..300).contains(&head.status_code));
        writer.finish();

        let timeout = stream_write_timeout();
        let result = tokio::time::timeout(timeout, async {
            self.client.write_all(&head_buf).await?;
            self.client.write_all(&body).await?;
            self.client.flush().await?;
            self.client.shutdown().await
        })
        .await;
        match result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => {
                mark_transport_error(self.client);
                Err(TransportWriteError::Io(err))
            }
            Err(_) => {
                mark_transport_error(self.client);
                Err(TransportWriteError::WriteTimeout)
            }
        }
    }

    async fn begin_stream<'a>(
        self,
        head: ChatResponseHead<'a>,
        stream_id: &'a str,
        initial_chunks: &'a [ChatCompletionChunk],
        obfuscate_requested: bool,
        artifact_capture: &'a mut Option<OpenAiStreamArtifactCapture>,
    ) -> Result<Self::StreamSink, TransportWriteError> {
        let mut frame_buf = Vec::with_capacity(1024);
        let mut rng = BufferedCsprng::new();

        let mut writer = HeaderWriter::new(&mut frame_buf);
        writer.status_line(head.status_code, head.reason);
        writer.push("Content-Type", "text/event-stream");
        writer.push("Cache-Control", "no-cache");
        writer.push("Connection", "close");
        writer.push_common(&head, true);
        writer.finish();

        for chunk in initial_chunks {
            if let Err(err) = append_sse_chunk_to_buf(
                &mut frame_buf,
                stream_id,
                chunk,
                obfuscate_requested,
                &mut rng,
                artifact_capture,
            ) {
                mark_transport_error(self.client);
                return Err(TransportWriteError::Io(err));
            }
        }

        write_all_and_flush_bounded(self.client, &frame_buf).await?;
        Ok(Http1CommittedStreamSink {
            client: self.client,
            frame_buf,
            rng,
        })
    }
}

impl CommittedChatStreamSink for Http1CommittedStreamSink<'_> {
    async fn wait_disconnect(&self) -> Option<StreamCancelReason> {
        if self.client.wait_for_response_disconnect().await {
            Some(StreamCancelReason::ClientDisconnected)
        } else {
            std::future::pending().await
        }
    }

    async fn send_chunks<'a>(
        &'a mut self,
        stream_id: &'a str,
        chunks: &'a [ChatCompletionChunk],
        obfuscate_requested: bool,
        artifact_capture: &'a mut Option<OpenAiStreamArtifactCapture>,
    ) -> Result<(), TransportWriteError> {
        self.frame_buf.clear();
        for chunk in chunks {
            if let Err(err) = append_sse_chunk_to_buf(
                &mut self.frame_buf,
                stream_id,
                chunk,
                obfuscate_requested,
                &mut self.rng,
                artifact_capture,
            ) {
                mark_transport_error(self.client);
                return Err(TransportWriteError::Io(err));
            }
        }
        write_all_and_flush_bounded(self.client, &self.frame_buf).await
    }

    async fn finish_ok<'a>(
        self,
        _trailers: &'a ChatStreamTrailers,
        artifact_capture: &'a mut Option<OpenAiStreamArtifactCapture>,
    ) -> Result<(), TransportWriteError> {
        if let Some(capture) = artifact_capture.as_mut() {
            capture.push(b"data: [DONE]\n\n");
        }
        let timeout = stream_write_timeout();
        let result = tokio::time::timeout(timeout, async {
            self.client.write_all(b"data: [DONE]\n\n").await?;
            self.client.flush().await?;
            self.client.shutdown().await
        })
        .await;
        match result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => {
                mark_transport_error(self.client);
                Err(TransportWriteError::Io(err))
            }
            Err(_) => {
                mark_transport_error(self.client);
                Err(TransportWriteError::WriteTimeout)
            }
        }
    }

    async fn finish_mid_stream_error(
        mut self,
        err: &InferenceError,
    ) -> Result<(), TransportWriteError> {
        self.frame_buf.clear();
        self.frame_buf.extend_from_slice(b"data: ");
        if serde_json::to_writer(&mut self.frame_buf, &err.body()).is_ok() {
            self.frame_buf.extend_from_slice(b"\n\ndata: [DONE]\n\n");
        } else {
            self.frame_buf.clear();
            self.frame_buf.extend_from_slice(b"data: [DONE]\n\n");
        }
        let timeout = stream_write_timeout();
        self.client.record_exchange_outcome("backend_error");
        let result = tokio::time::timeout(timeout, async {
            self.client.write_all(&self.frame_buf).await?;
            self.client.flush().await?;
            self.client.shutdown().await
        })
        .await;
        match result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => {
                mark_transport_error(self.client);
                Err(TransportWriteError::Io(err))
            }
            Err(_) => {
                mark_transport_error(self.client);
                Err(TransportWriteError::WriteTimeout)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logging::{ArtifactUnavailableReason, OpenAiArtifactCapture, OpenAiRouteObserver};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct CaptureSink {
        bodies: Mutex<Vec<Vec<u8>>>,
    }

    impl OpenAiArtifactCapture for CaptureSink {
        fn capture_body(
            &self,
            _request_id: RequestId,
            _kind: &'static str,
            content: &[u8],
            _content_type: Option<&str>,
        ) {
            self.bodies.lock().unwrap().push(content.to_vec());
        }

        fn capture_unavailable(
            &self,
            _request_id: RequestId,
            _kind: &'static str,
            _reason: ArtifactUnavailableReason,
        ) {
        }
    }

    #[test]
    fn direct_buffer_obfuscation_maintains_256_byte_alignment_across_coalesced_frames() {
        let mut buf = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n".to_vec();
        let head_len = buf.len();
        let capture_sink = Arc::new(CaptureSink::default());
        let capture_dyn: Arc<dyn OpenAiArtifactCapture> = capture_sink.clone();
        let observer = OpenAiRouteObserver::capture_test_observer(RequestId::new(), &capture_dyn);
        let mut capture = observer.begin_stream_response_capture();
        let mut rng = BufferedCsprng::new();

        let mut role = ChatCompletionChunk::role("m");
        role.created = 42;
        let mut delta1 = ChatCompletionChunk::delta("m", "hello");
        delta1.created = 42;
        let mut delta2 = ChatCompletionChunk::delta("m", " world!");
        delta2.created = 42;

        for chunk in [&role, &delta1, &delta2] {
            append_sse_chunk_to_buf(&mut buf, "chatcmpl-1", chunk, true, &mut rng, &mut capture)
                .unwrap();
        }
        observer.complete_stream_response_capture(capture);

        let sse_section = std::str::from_utf8(&buf[head_len..]).unwrap();
        let frames: Vec<&str> = sse_section
            .split("\n\n")
            .filter(|f| !f.is_empty())
            .collect();
        assert_eq!(frames.len(), 3);
        for frame in &frames {
            let json_str = frame.strip_prefix("data: ").expect("sse prefix");
            assert_eq!(json_str.len() % 256, 0, "unaligned frame: {json_str}");
            let parsed: serde_json::Value = serde_json::from_str(json_str).unwrap();
            assert_eq!(parsed["id"], "chatcmpl-1");
            assert!(
                parsed["obfuscation"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
            );
        }

        let captured = capture_sink.bodies.lock().unwrap();
        assert_eq!(captured.len(), 1);
        let captured_str = std::str::from_utf8(&captured[0]).unwrap();
        assert!(
            !captured_str.contains("HTTP/1.1"),
            "HTTP headers leaked into artifact capture"
        );
        assert_eq!(captured_str, sse_section);
    }
}
