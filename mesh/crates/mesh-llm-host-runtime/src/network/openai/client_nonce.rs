//! The client nonce of one request.
//!
//! It is resolved once, when the request's head is read, and carried as a value
//! from there on: to every backend and peer the request is sent to, to the
//! events plugins get, to the calls a virtual model makes for it, and onto the
//! response. Nothing downstream reads it back from the raw request.
//!
//! The origin marker says that a MeshLLM node minted the nonce because the
//! client sent none it could use. Only an admitted mesh peer can say so: its
//! request arrives on a QUIC connection that proves which node sent it. A
//! marker from anyone else is dropped, a caller that reached the tunnel without
//! joining the mesh included.
use super::client_stream::RequestSender;
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::lifecycle::{
    CLIENT_NONCE_HEADER, CLIENT_NONCE_ORIGIN_FRONTEND, CLIENT_NONCE_ORIGIN_HEADER,
    generate_client_nonce, parse_single_client_nonce,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ClientNonce {
    value: String,
    minted: bool,
}

impl ClientNonce {
    /// The one valid UUIDv4 in `headers`, or a new one. An admitted peer's
    /// origin marker counts if it is the only one and has the one known value.
    pub(super) fn resolve(headers: &[httparse::Header<'_>], sender: RequestSender) -> Self {
        let values = |name: &'static str| {
            headers
                .iter()
                .filter(move |header| header.name.eq_ignore_ascii_case(name))
                .map(|header| std::str::from_utf8(header.value).ok())
        };
        let sent = parse_single_client_nonce(values(CLIENT_NONCE_HEADER.as_str()));
        let marked =
            values(CLIENT_NONCE_ORIGIN_HEADER.as_str()).eq([Some(CLIENT_NONCE_ORIGIN_FRONTEND)]);
        match sent {
            Some(nonce) => Self::new(nonce, sender == RequestSender::AdmittedPeer && marked),
            None => Self::mint(),
        }
    }

    pub(crate) fn mint() -> Self {
        Self::new(generate_client_nonce(), true)
    }

    fn new(nonce: axum::http::HeaderValue, minted: bool) -> Self {
        let value = nonce.to_str().expect("a UUIDv4 nonce is always ASCII");
        Self {
            value: value.to_owned(),
            minted,
        }
    }

    /// The nonce and, if a node minted it, the origin marker, as headers.
    pub(super) fn headers(&self) -> impl Iterator<Item = (&'static str, &str)> {
        let origin = (
            CLIENT_NONCE_ORIGIN_HEADER.as_str(),
            CLIENT_NONCE_ORIGIN_FRONTEND,
        );
        std::iter::once((CLIENT_NONCE_HEADER.as_str(), self.value.as_str()))
            .chain(self.minted.then_some(origin))
    }

    /// The lines that identify the request, each with its CRLF: put on every
    /// request sent on for it, and on the head of its response.
    pub(super) fn request_lines(&self, request_id: RequestId) -> String {
        let mut lines = format!("x-request-id: {}\r\n", request_id.as_uuid());
        for (name, value) in self.headers() {
            lines.push_str(&format!("{name}: {value}\r\n"));
        }
        lines
    }
}

pub(crate) fn is_nonce_header(name: &str) -> bool {
    name.eq_ignore_ascii_case(CLIENT_NONCE_HEADER.as_str())
        || name.eq_ignore_ascii_case(CLIENT_NONCE_ORIGIN_HEADER.as_str())
}

/// Whether [`ClientNonce::request_lines`] replaces a header of this name.
pub(super) fn is_request_line(name: &str) -> bool {
    name.eq_ignore_ascii_case("x-request-id") || is_nonce_header(name)
}
