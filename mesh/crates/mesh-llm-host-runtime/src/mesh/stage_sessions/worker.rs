use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, Weak};

use iroh::endpoint::{RecvStream, SendStream};
use mesh_llm_plugin::stage_session::StageOutcome;
use skippy_serving::stage_session::StageSessions;
use tokio::{sync::watch, time::timeout};

use super::*;
use wire::{Open, Reply, Update};

const IDLE: Duration = Duration::from_secs(300);
// Allow a pending authorization and its terminal plugin call to finish,
// without allowing an unreachable peer to hold node shutdown indefinitely.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

// The binary server owns its registry. No stream can keep a model alive or
// transfer its approvals to a replacement, even with an identical run ID.
#[derive(Clone)]
pub(crate) struct SessionRegistry {
    worker: EndpointId,
    pub(super) plugin: String,
    stages: Arc<Mutex<Vec<Weak<LoadedStage>>>>,
    shutting_down: watch::Sender<bool>,
}

impl SessionRegistry {
    pub(crate) fn new(worker: EndpointId, plugin: String) -> Self {
        Self {
            worker,
            plugin,
            stages: Default::default(),
            shutting_down: watch::channel(false).0,
        }
    }

    /// Each admitted worker or coordinator holds a receiver through reporting.
    /// Subscribe before checking the flag so shutdown cannot miss a new attempt.
    pub(super) fn track(&self) -> Result<watch::Receiver<bool>> {
        let activity = self.shutting_down.subscribe();
        ensure!(!*activity.borrow(), "stage sessions are draining");
        Ok(activity)
    }

    pub(super) async fn drained(&self) {
        self.shutting_down.closed().await;
    }

    pub(crate) async fn shutdown(&self) {
        self.shutting_down.send_replace(true);
        if timeout(SHUTDOWN_GRACE, self.drained()).await.is_err() {
            tracing::warn!("stage session reports still pending at shutdown deadline");
        }
    }

    pub(crate) fn prepare(
        &self,
        load: &StageLoadRequest,
        buyer: EndpointId,
    ) -> Result<Arc<LoadedStage>> {
        ensure!(
            load.coordinator_id == Some(buyer)
                && load
                    .topology_stages
                    .first()
                    .is_some_and(|first| first.stage_index == 0 && first.node_id == buyer),
            "stage sessions require an authenticated coordinator"
        );
        let stage = load
            .topology_stages
            .iter()
            .find(|s| s.stage_index == load.stage_index)
            .context("missing assigned stage")?;
        ensure!(
            stage.node_id == self.worker
                && stage.stage_id == load.stage_id
                && (stage.layer_start, stage.layer_end) == (load.layer_start, load.layer_end),
            "stage assignment does not match loaded layers"
        );
        Ok(Arc::new(LoadedStage {
            binding: Binding::new(load, stage)?,
            buyer,
            attempts: Mutex::default(),
            lifetime: watch::channel(()).0,
        }))
    }

    pub(crate) fn register(&self, loaded: Arc<LoadedStage>) -> Arc<dyn StageSessions> {
        let mut stages = self.stages.lock().expect("stage registry poisoned");
        stages.retain(|s| s.strong_count() != 0);
        stages.push(Arc::downgrade(&loaded));
        loaded
    }

    pub(super) fn claim(&self, buyer: EndpointId, open: &Open) -> Result<Claim> {
        let shutdown = self.track()?;
        let stage = self
            .stages
            .lock()
            .expect("stage registry poisoned")
            .iter()
            .filter_map(Weak::upgrade)
            .find(|s| s.buyer == buyer && s.binding == open.binding)
            .context("no matching stage for authenticated buyer")?;
        let attempt = StageAttempt {
            request_id: open.request_id,
            session_id: open.session_id,
        };
        let allowance = Arc::new(Allowance::new(0));
        let mut attempts = stage.attempts.lock().expect("stage attempts poisoned");
        ensure!(
            !attempts.active.contains_key(&attempt) && !attempts.finished.contains(&attempt),
            "duplicate stage session"
        );
        attempts.active.insert(attempt, allowance.clone());
        Ok(Claim {
            shutdown,
            stage: Arc::downgrade(&stage),
            stopped: stage.lifetime.subscribe(),
            attempt,
            session: stage
                .binding
                .session(StageRole::Worker, buyer, self.worker, attempt),
            allowance,
        })
    }
}

pub(crate) struct LoadedStage {
    binding: Binding,
    buyer: EndpointId,
    attempts: Mutex<Attempts>,
    lifetime: watch::Sender<()>,
}

#[derive(Default)]
struct Attempts {
    active: HashMap<StageAttempt, Arc<Allowance>>,
    finished: VecDeque<StageAttempt>,
}

impl StageSessions for LoadedStage {
    fn session(&self, attempt: StageAttempt) -> Result<Arc<Allowance>> {
        self.attempts
            .lock()
            .expect("stage attempts poisoned")
            .active
            .get(&attempt)
            .cloned()
            .context("stage attempt has no authorization")
    }
}

impl Drop for LoadedStage {
    fn drop(&mut self) {
        for allowance in self
            .attempts
            .get_mut()
            .expect("stage attempts poisoned")
            .active
            .values()
        {
            allowance.close();
        }
    }
}

pub(super) struct Claim {
    shutdown: watch::Receiver<bool>,
    stage: Weak<LoadedStage>,
    stopped: watch::Receiver<()>,
    attempt: StageAttempt,
    session: StageSession,
    pub(super) allowance: Arc<Allowance>,
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.retire();
    }
}

impl Claim {
    /// Remove the attempt before returning a local result. Reservations that
    /// were already issued can settle while the final report is pending.
    pub(super) fn retire(&mut self) {
        self.allowance.close();
        if let Some(stage) = std::mem::take(&mut self.stage).upgrade() {
            let mut attempts = stage.attempts.lock().expect("stage attempts poisoned");
            attempts.active.remove(&self.attempt);
            // Bound transport replay history. The plugin owns durable deduplication
            // by the full session binding, including across worker restarts.
            if attempts.finished.len() == 4096 {
                attempts.finished.pop_front();
            }
            attempts.finished.push_back(self.attempt);
        }
    }
}

impl Node {
    pub(in crate::mesh) async fn handle_stage_session(
        &self,
        remote: EndpointId,
        mut send: SendStream,
        mut recv: RecvStream,
    ) -> Result<()> {
        let registry = self
            .session_registry()
            .await?
            .context("stage sessions disabled")?;
        self.ensure_current_stage_control_peer(remote).await?;
        let open: Open = timeout(ROUND_TRIP, wire::read(&mut recv)).await??;
        ensure!(open.work_limit > 0, "empty stage session allowance");
        let mut claim = registry.claim(remote, &open)?;
        let hook = self.session_hook(&registry.plugin).await?;
        let result = claim
            .serve(&hook, open.work_limit, &mut send, &mut recv)
            .await;
        // A lost buyer, malformed update or refused extension cannot bypass
        // terminal reporting. Close first, then let pending operations drain.
        let usage = final_usage(&claim.allowance).await;
        let outcome = result.as_ref().copied().unwrap_or(StageOutcome::Failed);
        if let Err(error) = hook.finish(&claim.session, usage, outcome).await {
            tracing::warn!("stage worker final report failed: {error:#}");
        }
        // Retire the binding now, but keep the claim's shutdown guard until
        // QUIC acknowledges the report or the buyer stops receiving it.
        claim.retire();
        timeout(
            ROUND_TRIP,
            wire::send(&mut send, &Reply::Finished { usage, outcome }),
        )
        .await??;
        send.finish()?;
        drop(recv);
        timeout(ROUND_TRIP, send.stopped()).await??;
        result?;
        Ok(())
    }
}

impl Claim {
    async fn serve(
        &mut self,
        hook: &StageSessionHook,
        initial: u64,
        send: &mut SendStream,
        recv: &mut RecvStream,
    ) -> Result<StageOutcome> {
        let mut granted = 0;
        let mut requested = initial;
        loop {
            if requested > granted {
                hook.authorize(&self.session, requested).await?;
                ensure!(!*self.shutdown.borrow(), "stage sessions are draining");
                self.allowance.extend(requested)?;
                granted = requested;
            }
            timeout(
                ROUND_TRIP,
                wire::send(
                    send,
                    &Reply::Granted {
                        work_limit: granted,
                    },
                ),
            )
            .await??;
            let update = self.next_update(recv).await?;
            match update {
                Update::Extend { work_limit } => requested = work_limit,
                Update::Finish { outcome } => {
                    return Ok(outcome);
                }
            }
        }
    }

    async fn next_update(&mut self, recv: &mut RecvStream) -> Result<Update> {
        // A single slow generation can legitimately take longer than IDLE
        // inside one grant. Keep the in-progress frame read across checks.
        let message = wire::read::<Update>(recv);
        tokio::pin!(message);
        loop {
            let before = self.allowance.usage();
            tokio::select! {
                biased;
                _ = self.shutdown.changed() => return Ok(Update::Finish { outcome: StageOutcome::Failed }),
                _ = self.stopped.changed() => return Ok(Update::Finish { outcome: StageOutcome::Failed }),
                result = &mut message => {
                    let update = result?;
                    ensure!(!matches!(update, Update::Finish {outcome: StageOutcome::Unknown | StageOutcome::Expired}),
                        "invalid buyer outcome");
                    return Ok(update);
                }
                _ = tokio::time::sleep(IDLE) => {
                    let now = self.allowance.usage();
                    if before == now && now.reserved == 0 {
                        return Ok(Update::Finish { outcome: StageOutcome::Expired });
                    }
                }
            }
        }
    }
}
