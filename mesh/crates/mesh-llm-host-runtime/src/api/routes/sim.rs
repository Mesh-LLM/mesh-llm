//! Trusted-local fault-injection and inspection endpoints for the synthetic runtime.
//!
//! Compiled only under `--features synthetic-runtime` and gated to loopback
//! callers with `application/json` content-type checks at the server boundary.

use super::super::http::{respond_error, respond_json};
use crate::runtime::local_synthetic::faults::{SyntheticFaultPatch, apply_patch, snapshot};
use tokio::net::TcpStream;

pub(super) async fn handle_state(stream: &mut TcpStream) -> anyhow::Result<()> {
    respond_json(stream, 200, &snapshot()).await
}

pub(super) async fn handle_fault(stream: &mut TcpStream, body: &str) -> anyhow::Result<()> {
    let patch: SyntheticFaultPatch = match serde_json::from_str(body) {
        Ok(patch) => patch,
        Err(error) => {
            return respond_error(
                stream,
                400,
                &format!("invalid synthetic fault patch JSON: {error}"),
            )
            .await;
        }
    };
    let updated = apply_patch(patch);
    respond_json(stream, 200, &updated).await
}
