//! Direct buyer-to-worker control for split attempts. The coordinator of the
//! loaded run is the buyer. A predecessor only transports activation frames.
mod coordinator;
mod wire;
mod worker;

#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use iroh::EndpointId;
use mesh_llm_plugin::stage_session::{StageRole, StageSession, StageUsage};
use serde::{Deserialize, Serialize};
use skippy_serving::stage_session::{StageAttempt, StageSession as Allowance};

use super::Node;
use crate::inference::skippy::{StageLoadRequest, StageTopologyStageDescriptor};
use crate::plugin::stage_session::StageSessionHook;

pub(crate) use worker::SessionRegistry;

pub(super) const PROTOCOL: &str = "mesh.stage-session";
pub(super) const MAJOR: u32 = 1;
const ROUND_TRIP: Duration = Duration::from_secs(30);

pub(crate) fn selected_plugin() -> Result<Option<String>> {
    const KEY: &str = "MESH_LLM_STAGE_SESSION_PLUGIN";
    match std::env::var(KEY) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(name) if !name.trim().is_empty() => Ok(Some(name.trim().to_owned())),
        _ => anyhow::bail!("{KEY} must be the name of a configured stage session plugin"),
    }
}

impl Node {
    async fn session_registry(&self) -> Result<Option<SessionRegistry>> {
        // Only an active controller with no plugin selected is unmetered.
        // The handle is removed before shutdown begins draining sessions.
        Ok(self
            .stage_control_lifecycle
            .lock()
            .await
            .as_ref()
            .context("stage control is not running")?
            .sessions
            .clone())
    }

    async fn session_hook(&self, name: &str) -> Result<StageSessionHook> {
        self.plugin_manager()
            .await
            .context("stage session plugin manager unavailable")?
            .stage_session_hook(name)
            .await
    }
}

/// Both ends derive the binding from their own admitted stage load. Buyer
/// and worker identities come exclusively from the authenticated connection.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    topology_id: String,
    run_id: String,
    model_revision: String,
    stage_id: String,
    layer_start: u32,
    layer_end: u32,
}

impl Binding {
    fn new(load: &StageLoadRequest, stage: &StageTopologyStageDescriptor) -> Result<Self> {
        ensure!(
            load.manifest_sha256.len() == 64
                && load.manifest_sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "stage sessions require a SHA-256 model revision"
        );
        ensure!(
            !load.topology_id.is_empty()
                && !load.run_id.is_empty()
                && !stage.stage_id.is_empty()
                && stage.layer_start < stage.layer_end,
            "incomplete stage session binding"
        );
        Ok(Self {
            topology_id: load.topology_id.clone(),
            run_id: load.run_id.clone(),
            model_revision: load.manifest_sha256.clone(),
            stage_id: stage.stage_id.clone(),
            layer_start: stage.layer_start,
            layer_end: stage.layer_end,
        })
    }

    fn session(
        &self,
        role: StageRole,
        buyer: EndpointId,
        worker: EndpointId,
        attempt: StageAttempt,
    ) -> StageSession {
        StageSession {
            role,
            buyer_id: buyer.to_string(),
            worker_id: worker.to_string(),
            attempt_id: format!("{:016x}{:016x}", attempt.request_id, attempt.session_id),
            topology_id: self.topology_id.clone(),
            run_id: self.run_id.clone(),
            stage_id: self.stage_id.clone(),
            model_revision: self.model_revision.clone(),
            layer_start: self.layer_start,
            layer_end: self.layer_end,
        }
    }
}

async fn final_usage(allowance: &Arc<Allowance>) -> StageUsage {
    allowance.close();
    let usage = allowance.drained().await;
    StageUsage {
        prefill_tokens: usage.prefill,
        decode_tokens: usage.decode,
        verify_tokens: usage.verify,
    }
}
