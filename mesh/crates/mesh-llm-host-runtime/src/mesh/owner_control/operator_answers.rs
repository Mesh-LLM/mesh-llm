//! The answering side of a control stream.
//!
//! An operator can be refused while the node works on its request. Handlers get
//! only [`OperatorAnswers`], which keeps the stream private to this module, so
//! every answer passes the check in `send_owner_control_envelope`.

use crate::mesh::{Node, current_time_unix_ms, owner_control_error_envelope};
use crate::proto::node::{OwnerControlEnvelope, SignedNodeOwnership};
use crate::protocol::{ensure_control_frame_size, write_len_prefixed};
use iroh::EndpointId;
use iroh::endpoint::SendStream;
use prost::Message;
use std::future::Future;

const OWNER_CONTROL_SERVER_RESPONSE_WRITE_TIMEOUT_SECS: u64 = 2;
const OWNER_CONTROL_STREAM_RESET_ERROR_CODE: u32 = 0;

/// Where the answers to one operator go, and the certificate it showed.
pub(crate) struct OperatorAnswers<'a> {
    stream: &'a mut SendStream,
    remote: EndpointId,
    ownership: Option<SignedNodeOwnership>,
    refused: bool,
}

impl<'a> OperatorAnswers<'a> {
    pub(super) fn new(
        stream: &'a mut SendStream,
        remote: EndpointId,
        ownership: Option<SignedNodeOwnership>,
    ) -> Self {
        Self {
            stream,
            remote,
            ownership,
            refused: false,
        }
    }

    /// Whether the stream has ended with a refusal.
    pub(super) fn refused(&self) -> bool {
        self.refused
    }
}

impl Node {
    /// Checks the operator's certificate against the trust now in force, and
    /// ends the stream with the reason when it is refused.
    pub(super) async fn operator_still_admitted(&self, send: &mut OperatorAnswers<'_>) -> bool {
        if send.refused {
            return false;
        }
        let local_owner = self.owner_summary.lock().await.clone();
        let trust_store = self.trust_store.lock().await.clone();
        let Err(error) = crate::crypto::verify_control_plane_peer_ownership(
            &local_owner,
            send.ownership.as_ref(),
            send.remote.as_bytes(),
            &trust_store,
            self.trust_policy,
            current_time_unix_ms(),
        ) else {
            return true;
        };
        send.refused = true;
        let refusal = self.owner_control_auth_error_envelope(&error);
        let _ = write_terminal_envelope(send.stream, refusal).await;
        false
    }

    /// Sends a finished answer, unless its operator is refused by now.
    ///
    /// The trust store isn't locked during the write, or an operator that reads
    /// slowly could hold up the node. A revocation that lands during the write
    /// doesn't stop this one answer, which was complete before it.
    pub(crate) async fn send_owner_control_envelope(
        &self,
        send: &mut OperatorAnswers<'_>,
        envelope: OwnerControlEnvelope,
    ) -> anyhow::Result<()> {
        self.ensure_operator_admitted(send).await?;
        write_envelope(send.stream, envelope).await
    }

    pub(super) async fn send_owner_control_terminal_envelope(
        &self,
        send: &mut OperatorAnswers<'_>,
        envelope: OwnerControlEnvelope,
    ) -> anyhow::Result<()> {
        self.ensure_operator_admitted(send).await?;
        write_terminal_envelope(send.stream, envelope).await
    }

    async fn ensure_operator_admitted(&self, send: &mut OperatorAnswers<'_>) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.operator_still_admitted(send).await,
            "the operator is no longer admitted"
        );
        Ok(())
    }
}

async fn write_envelope(
    stream: &mut SendStream,
    envelope: OwnerControlEnvelope,
) -> anyhow::Result<()> {
    let bytes = bound_owner_control_envelope(envelope).encode_to_vec();
    if let Err(error) = await_owner_control_response_write(write_len_prefixed(stream, &bytes)).await
    {
        reset_owner_control_send_stream(stream);
        return Err(error);
    }
    Ok(())
}

/// Ends the stream with `envelope`. This checks nobody, so it's only for a
/// refusal and for a handshake that names no operator.
pub(super) async fn write_terminal_envelope(
    stream: &mut SendStream,
    envelope: OwnerControlEnvelope,
) -> anyhow::Result<()> {
    write_envelope(stream, envelope).await?;
    if let Err(error) = stream.finish() {
        reset_owner_control_send_stream(stream);
        anyhow::bail!("owner-control terminal stream finish failed: {error}");
    }
    if let Err(error) = await_owner_control_terminal_completion(stream.stopped()).await {
        reset_owner_control_send_stream(stream);
        return Err(error);
    }
    Ok(())
}

pub(super) fn bound_owner_control_envelope(envelope: OwnerControlEnvelope) -> OwnerControlEnvelope {
    if ensure_control_frame_size(&envelope.encode_to_vec()).is_ok() {
        return envelope;
    }
    let request_id = envelope
        .response
        .as_ref()
        .map(|response| response.request_id)
        .or_else(|| envelope.error.as_ref().and_then(|error| error.request_id));
    owner_control_error_envelope(
        crate::proto::node::OwnerControlErrorCode::ControlUnavailable,
        request_id,
        None,
        "owner-control response exceeds the maximum frame size",
    )
}

async fn await_owner_control_response_write<F>(future: F) -> anyhow::Result<()>
where
    F: Future<Output = anyhow::Result<()>>,
{
    tokio::time::timeout(
        std::time::Duration::from_secs(OWNER_CONTROL_SERVER_RESPONSE_WRITE_TIMEOUT_SECS),
        future,
    )
    .await
    .map_err(|_| {
        anyhow::anyhow!(
            "owner-control response write timed out after {OWNER_CONTROL_SERVER_RESPONSE_WRITE_TIMEOUT_SECS}s"
        )
    })?
}

async fn await_owner_control_terminal_completion<F, E, T>(future: F) -> anyhow::Result<()>
where
    F: Future<Output = Result<Option<T>, E>>,
    E: std::fmt::Display,
    T: std::fmt::Display,
{
    match tokio::time::timeout(
        std::time::Duration::from_secs(OWNER_CONTROL_SERVER_RESPONSE_WRITE_TIMEOUT_SECS),
        future,
    )
    .await
    {
        Ok(Ok(None)) => Ok(()),
        Ok(Ok(Some(error_code))) => {
            anyhow::bail!("owner-control terminal stream stopped by peer with code {error_code}")
        }
        Ok(Err(error)) => anyhow::bail!("owner-control terminal stream completion failed: {error}"),
        Err(_) => anyhow::bail!(
            "owner-control terminal stream completion timed out after {OWNER_CONTROL_SERVER_RESPONSE_WRITE_TIMEOUT_SECS}s"
        ),
    }
}

fn reset_owner_control_send_stream(stream: &mut SendStream) {
    let _ = stream.reset(OWNER_CONTROL_STREAM_RESET_ERROR_CODE.into());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn response_write_timeout_is_bounded() {
        let result = await_owner_control_response_write(std::future::pending()).await;

        assert_eq!(
            result
                .expect_err("pending write should time out")
                .to_string(),
            "owner-control response write timed out after 2s"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn terminal_completion_timeout_is_bounded() {
        let result = await_owner_control_terminal_completion(std::future::pending::<
            Result<Option<u32>, anyhow::Error>,
        >())
        .await;

        assert_eq!(
            result
                .expect_err("pending terminal completion should time out")
                .to_string(),
            "owner-control terminal stream completion timed out after 2s"
        );
    }

    #[tokio::test]
    async fn terminal_completion_reports_peer_stop_code() {
        let result =
            await_owner_control_terminal_completion(async { Ok::<_, anyhow::Error>(Some(7u32)) })
                .await;

        assert_eq!(
            result
                .expect_err("peer stop code should be surfaced")
                .to_string(),
            "owner-control terminal stream stopped by peer with code 7"
        );
    }
}
