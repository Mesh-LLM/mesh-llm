//! Check all selected workers before a single higher-term claim can fence
//! a serving stage. This is a snapshot, never authority to claim or load.

use std::collections::BTreeSet;

use anyhow::{Context, Result};
use futures_util::future::try_join_all;
use iroh::{EndpointId, endpoint::SendStream};
use tokio::time::timeout;

use super::{MAJOR, Node, ROUND_TRIP, check_modes, unsupported_worker};

pub(in crate::mesh) const PROBE_PROTOCOL: &str = "mesh.stage-session.probe";

// The open is the entire request. A single byte distinguishes a negative
// answer from an older worker closing the stream without a response.
const DISABLED: u8 = 0;
const ENABLED: u8 = 1;
const UNAVAILABLE: u8 = 2;

impl Node {
    pub(crate) async fn preflight_stage_sessions(
        &self,
        workers: impl Iterator<Item = EndpointId>,
    ) -> Result<()> {
        let metered = self.stage_control_uses_sessions().await?;
        let workers = workers
            .filter(|id| *id != self.id())
            .collect::<BTreeSet<_>>();
        try_join_all(workers.into_iter().map(|id| async move {
            timeout(ROUND_TRIP, self.probe_stage_sessions(id, metered))
                .await
                .context("stage_control_unreachable: timeout waiting for stage control response")?
                .with_context(|| format!("stage session preflight on worker {}", id.fmt_short()))
        }))
        .await?;
        Ok(())
    }

    async fn probe_stage_sessions(&self, worker: EndpointId, metered: bool) -> Result<()> {
        self.ensure_current_stage_control_peer(worker).await?;
        let (mut send, mut recv) = self
            .open_mesh_subprotocol_stream(worker, PROBE_PROTOCOL, MAJOR)
            .await
            .context("stage_control_unreachable")?;
        let _ = send.finish();
        match recv
            .read_to_end(1)
            .await
            .context("stage_control_unreachable")?
            .as_slice()
        {
            [ENABLED] => check_modes(metered, true),
            [DISABLED] => check_modes(metered, false),
            [UNAVAILABLE] => anyhow::bail!("stage session plugin unavailable"),
            [] if !metered => Ok(()),
            [] => Err(unsupported_worker(worker)),
            _ => anyhow::bail!("invalid stage session probe response"),
        }
    }

    pub(in crate::mesh) async fn answer_stage_session_probe(
        &self,
        remote: EndpointId,
        mut send: SendStream,
    ) -> Result<()> {
        self.ensure_current_stage_control_peer(remote).await?;
        let state = match self.stage_control_uses_sessions().await {
            Ok(false) => DISABLED,
            Ok(true) => ENABLED,
            Err(_) => UNAVAILABLE,
        };
        send.write_all(&[state]).await?;
        send.finish()?;
        Ok(())
    }
}
