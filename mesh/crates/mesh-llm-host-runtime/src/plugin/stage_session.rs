//! One operator-selected, authenticated plugin generation per stage binding.
//! Calls never start, retry or silently switch providers.
use super::{PluginManager, proto};
use anyhow::{Context, Result, bail, ensure};
use mesh_llm_plugin::operation_binding::BoundOperationResponse;
use mesh_llm_plugin::stage_session::{
    CAPABILITY, StageOutcome, StageSession, StageSessionDecision, StageSessionEvent, StageUsage,
};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio::sync::Mutex;
use tokio::time::{Instant, timeout, timeout_at};

const DEADLINE: Duration = Duration::from_secs(2);

#[derive(Clone)]
pub(crate) struct StageSessionHook {
    manager: PluginManager,
    plugin_name: String,
    generation: u64,
    state: Arc<Mutex<SessionState>>,
}

#[derive(Default)]
struct SessionState {
    binding: Option<StageSession>,
    work_limit: u64,
    closed: bool,
}

impl PluginManager {
    pub(crate) async fn stage_session_hook(&self, plugin_name: &str) -> Result<StageSessionHook> {
        let plugin = self
            .inner
            .plugins
            .get(plugin_name)
            .context("configured stage session plugin is unavailable")?;
        let generation = timeout(DEADLINE, plugin.stage_session_generation())
            .await
            .context("stage session plugin lookup timed out")?
            .context("stage sessions require a running authenticated stage_session.v1 plugin")?;
        Ok(StageSessionHook {
            manager: self.clone(),
            plugin_name: plugin_name.to_owned(),
            generation,
            state: Arc::default(),
        })
    }
}

impl StageSessionHook {
    pub(crate) async fn authorize(&self, session: &StageSession, work_limit: u64) -> Result<()> {
        ensure!(work_limit > 0, "empty stage work limit");
        self.invoke(StageSessionEvent::Authorize {
            session: session.clone(),
            work_limit,
        })
        .await
    }

    pub(crate) async fn finish(
        &self,
        session: &StageSession,
        usage: StageUsage,
        outcome: StageOutcome,
    ) -> Result<()> {
        self.invoke(StageSessionEvent::Finish {
            session: session.clone(),
            usage: (outcome != StageOutcome::Unknown).then_some(usage),
            outcome,
        })
        .await
    }

    async fn invoke(&self, event: StageSessionEvent) -> Result<()> {
        let deadline = Instant::now() + DEADLINE;
        timeout_at(deadline, self.invoke_before(event, deadline))
            .await
            .context("stage session plugin timed out")?
    }

    async fn invoke_before(&self, event: StageSessionEvent, deadline: Instant) -> Result<()> {
        // Serialize updates for one binding only. A retry after a lost reply
        // repeats the same absolute ceiling, never a delta.
        let mut state = self.state.lock().await;
        ensure!(!state.closed, "stage session already closed");
        let inner = &self.manager.inner;
        let plugin = &inner.plugins[&self.plugin_name];
        ensure!(
            !inner.shutting_down.load(Ordering::Acquire)
                && plugin.stage_session_generation().await == Some(self.generation),
            "stage session plugin generation unavailable"
        );
        let expected = match &event {
            StageSessionEvent::Authorize {
                session,
                work_limit,
            } => {
                let binding = state.binding.get_or_insert_with(|| session.clone());
                ensure!(binding == session, "stage session binding changed");
                if *work_limit <= state.work_limit {
                    return Ok(());
                }
                StageSessionDecision::Allow {
                    work_limit: *work_limit,
                }
            }
            StageSessionEvent::Finish { session, .. } => {
                ensure!(
                    state.binding.as_ref() == Some(session),
                    "unknown stage session"
                );
                // An unacknowledged report may still have reached the plugin.
                state.closed = true;
                StageSessionDecision::Recorded
            }
        };
        let input = serde_json::to_string(&event)?;
        let admission = plugin
            .admit_bound_service(
                self.generation,
                proto::ServiceKind::StageSession,
                CAPABILITY,
                &input,
                deadline,
            )
            .await
            .map_err(|_| anyhow::anyhow!("stage session plugin unavailable"))?;
        let response = admission.send().response(deadline).await;
        let BoundOperationResponse::Responded {
            output_json,
            is_error: false,
            ..
        } = response
        else {
            bail!("stage session plugin did not confirm the request");
        };
        let decision = serde_json::from_str::<StageSessionDecision>(&output_json)
            .map_err(|_| anyhow::anyhow!("invalid stage session plugin response"))?;
        ensure!(
            decision == expected,
            "stage session plugin refused the request"
        );
        if let StageSessionDecision::Allow { work_limit } = decision {
            ensure!(
                plugin.stage_session_generation().await == Some(self.generation),
                "stage session plugin changed during authorization"
            );
            state.work_limit = work_limit;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::test_stage_session_manager;
