use std::sync::Mutex;

use futures_util::future::join_all;
use iroh::endpoint::{RecvStream, SendStream};
use mesh_llm_plugin::stage_session::StageOutcome;
use skippy_serving::{
    TokenizerCapability,
    frontend::{GenerationLifecycleConfig, GenerationLifecycleIngress},
    serving_hooks::{ModelServingHooks, ModelServingHooksFactory, SharedModelServingHooksFactory},
    stage_coordinator::{CoordinatedAttempt, StageCoordinator, StageOutcome as Outcome},
};
use tokio::{runtime::Handle, sync::watch, time::timeout};

use super::*;
use wire::{Open, Reply, Update};

// Amortize authorization across decode steps. Plugins approve a ceiling, and
// receive actual positions separately. No network calls on a cache hit here.
const WINDOW: u64 = 256;

struct Hooks {
    inner: Option<SharedModelServingHooksFactory>,
    coordinator: Arc<Coordinator>,
}

impl Node {
    pub(crate) async fn stage_session_hooks(
        &self,
        load: &StageLoadRequest,
        inner: Option<SharedModelServingHooksFactory>,
    ) -> Result<Option<SharedModelServingHooksFactory>> {
        let Some(registry) = self.session_registry().await? else {
            return Ok(inner);
        };
        let coordinator = Arc::new(Coordinator::new(self.clone(), registry, load)?);
        Ok(Some(Arc::new(Hooks { inner, coordinator })))
    }
}

impl Coordinator {
    pub(super) fn new(
        node: Node,
        registry: SessionRegistry,
        load: &StageLoadRequest,
    ) -> Result<Self> {
        let stages = load
            .topology_stages
            .iter()
            .map(|stage| Ok((stage.node_id, Binding::new(load, stage)?)))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            load.stage_index == 0
                && load.coordinator_id == Some(node.id())
                && stages.first().is_some_and(|(id, binding)| *id == node.id()
                    && binding.stage_id == load.stage_id
                    && binding.layer_start == load.layer_start
                    && binding.layer_end == load.layer_end),
            "invalid stage zero for buyer authorization"
        );
        Ok(Self {
            runtime: Handle::current(),
            node,
            registry,
            stages,
        })
    }
}

impl ModelServingHooksFactory for Hooks {
    fn create(
        &self,
        tokenizer: TokenizerCapability,
        sink: Option<Arc<dyn GenerationLifecycleIngress>>,
    ) -> Result<ModelServingHooks> {
        let hooks = match (&self.inner, sink) {
            (Some(factory), sink) => factory.create(tokenizer, sink)?,
            (None, Some(observer)) => ModelServingHooks::default()
                .with_generation_lifecycle(GenerationLifecycleConfig::from_ingress(observer)),
            (None, None) => ModelServingHooks::default(),
        };
        Ok(hooks.with_stage_coordinator(self.coordinator.clone()))
    }
}

pub(super) struct Coordinator {
    runtime: Handle,
    node: Node,
    registry: SessionRegistry,
    stages: Vec<(EndpointId, Binding)>,
}

impl StageCoordinator for Coordinator {
    fn begin(
        &self,
        id: StageAttempt,
        _frontend_request_id: Option<[u8; 16]>,
    ) -> Result<Box<dyn CoordinatedAttempt>> {
        self.begin_attempt(id).inspect_err(|error| {
            // Skippy deliberately returns a generic error to the HTTP client.
            tracing::warn!(attempt = ?id, plugin = %self.registry.plugin, "stage session begin failed: {error:#}");
        })
    }
}

impl Coordinator {
    fn begin_attempt(&self, id: StageAttempt) -> Result<Box<dyn CoordinatedAttempt>> {
        // Skippy invokes this on its blocking request thread. Pin one service
        // generation per binding before asking any plugin to reserve funds.
        let shutdown = self.registry.track()?;
        let local = Arc::new(Allowance::new(0));
        let mut stages = Vec::with_capacity(self.stages.len());
        for (index, (worker, binding)) in self.stages.iter().enumerate() {
            let hook = self
                .runtime
                .block_on(self.node.session_hook(&self.registry.plugin))?;
            let open = Open {
                binding: binding.clone(),
                request_id: id.request_id,
                session_id: id.session_id,
                work_limit: 0,
            };
            let buyer = self.node.id();
            let (role, target) = if index == 0 {
                (StageRole::Worker, Target::Zero(local.clone()))
            } else if *worker == buyer {
                (
                    StageRole::Worker,
                    Target::Local(self.registry.claim(buyer, &open)?),
                )
            } else {
                (
                    StageRole::Buyer,
                    Target::Remote(Remote {
                        worker: *worker,
                        open,
                        stream: None,
                        report: None,
                    }),
                )
            };
            stages.push(Participant {
                hook,
                session: binding.session(role, buyer, *worker, id),
                target,
            });
        }
        Ok(Box::new(Attempt {
            node: self.node.clone(),
            runtime: self.runtime.clone(),
            local,
            state: Mutex::new(Some(Chain {
                shutdown,
                stages,
                granted: 0,
                requested: 0,
                failed: false,
            })),
        }))
    }
}

struct Attempt {
    node: Node,
    runtime: Handle,
    local: Arc<Allowance>,
    state: Mutex<Option<Chain>>,
}

struct Chain {
    shutdown: watch::Receiver<bool>,
    stages: Vec<Participant>,
    granted: u64,
    requested: u64,
    failed: bool,
}

impl Attempt {
    fn authorize_positions(&self, total_positions: u64) -> Result<Arc<Allowance>> {
        let mut guard = self.state.lock().expect("stage attempt poisoned");
        let chain = guard.as_mut().context("stage attempt is closed")?;
        ensure!(!chain.failed, "stage attempt already failed");
        ensure!(!*chain.shutdown.borrow(), "stage sessions are draining");
        if chain.granted == 0 || total_positions > chain.granted {
            let limit = total_positions
                .max(1)
                .checked_next_multiple_of(WINDOW)
                .context("stage work limit overflow")?;
            // Wait for every response, even on partial denial. Never dispatch
            // the batch until all of the participants have approved it.
            let approvals = self.runtime.block_on(join_all(
                chain
                    .stages
                    .iter_mut()
                    .map(|participant| participant.authorize(&self.node, limit, &chain.shutdown)),
            ));
            for (participant, approval) in chain.stages.iter().zip(approvals) {
                if let Err(error) = approval {
                    chain.failed = true;
                    return Err(error.context(format!(
                        "stage {} on worker {}",
                        participant.session.stage_id, participant.session.worker_id
                    )));
                }
            }
            chain.granted = limit;
            ensure!(!*chain.shutdown.borrow(), "stage sessions are draining");
        }
        // A grant covers future batches. Only count positions actually requested
        // by Skippy, including cache hits but excluding a refused extension.
        chain.requested = chain.requested.max(total_positions);
        Ok(self.local.clone())
    }
}

impl CoordinatedAttempt for Attempt {
    fn authorize(&self, total_positions: u64) -> Result<Arc<Allowance>> {
        self.authorize_positions(total_positions)
            .inspect_err(|error| {
                tracing::warn!(
                    total_positions,
                    "split stage authorization failed: {error:#}"
                );
            })
    }

    fn finish(&self, outcome: Outcome) {
        let Some(mut chain) = self.state.lock().expect("stage attempt poisoned").take() else {
            return;
        };
        // Stop local work immediately. Only settlement can outlive the request.
        self.local.close();
        for stage in &mut chain.stages {
            if let Target::Local(claim) = &mut stage.target {
                claim.retire();
            }
        }
        // Cancellation may have won before the first authorization call.
        if chain.granted == 0 && !chain.failed {
            return;
        }
        let outcome = match outcome {
            _ if chain.failed => StageOutcome::Failed,
            Outcome::Completed => StageOutcome::Completed,
            Outcome::Cancelled => StageOutcome::Cancelled,
            Outcome::Failed => StageOutcome::Failed,
        };
        // The receiver stays alive until every report completes, so shutdown
        // still drains the reports without blocking the inference thread.
        self.runtime.spawn(async move {
            join_all(
                chain
                    .stages
                    .into_iter()
                    .map(|p| p.finish(outcome, chain.requested, &chain.shutdown)),
            )
            .await;
        });
    }
}

struct Participant {
    hook: StageSessionHook,
    session: StageSession,
    target: Target,
}

enum Target {
    Zero(Arc<Allowance>),
    Local(worker::Claim),
    Remote(Remote),
}

impl Participant {
    async fn authorize(
        &mut self,
        node: &Node,
        limit: u64,
        shutdown: &watch::Receiver<bool>,
    ) -> Result<()> {
        self.hook.authorize(&self.session, limit).await?;
        match &mut self.target {
            Target::Zero(local) => local.extend(limit),
            Target::Local(claim) => claim.allowance.extend(limit),
            Target::Remote(remote) => {
                let mut stop = shutdown.clone();
                tokio::select! {
                    biased;
                    _ = stop.wait_for(|stopping| *stopping) => anyhow::bail!("stage sessions are draining"),
                    result = timeout(ROUND_TRIP, remote.grant(node, limit)) =>
                        result.context("stage authorization timed out")?,
                }
            }
        }
    }

    async fn finish(self, outcome: StageOutcome, requested: u64, shutdown: &watch::Receiver<bool>) {
        let (usage, outcome) = match self.target {
            Target::Zero(local) => (final_usage(&local).await, outcome),
            Target::Local(claim) => (final_usage(&claim.allowance).await, outcome),
            Target::Remote(remote) => {
                let mut stop = shutdown.clone();
                // Leave time to notify the buyer plugin of an unconfirmed
                // outcome even when the remote peer goes silent on shutdown.
                tokio::select! {
                    result = timeout(ROUND_TRIP, remote.finish(outcome, requested)) =>
                        result.ok().and_then(Result::ok),
                    _ = async {
                        let _ = stop.wait_for(|stopping| *stopping).await;
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    } => None,
                }
                .unwrap_or((StageUsage::default(), StageOutcome::Unknown))
            }
        };
        if let Err(error) = self.hook.finish(&self.session, usage, outcome).await {
            tracing::warn!("stage coordinator final report failed: {error:#}");
        }
    }
}

struct Remote {
    worker: EndpointId,
    open: Open,
    stream: Option<(SendStream, RecvStream)>,
    report: Option<(StageUsage, StageOutcome)>,
}

impl Remote {
    async fn grant(&mut self, node: &Node, limit: u64) -> Result<()> {
        let reply = if let Some((mut send, mut recv)) = self.stream.take() {
            // Never reuse a partially read frame after timeout or shutdown.
            if let Err(error) = wire::send(&mut send, &Update::Extend { work_limit: limit }).await {
                self.stream = Some((send, recv));
                return Err(error);
            }
            let reply = wire::read(&mut recv).await?;
            self.stream = Some((send, recv));
            reply
        } else {
            node.ensure_current_stage_control_peer(self.worker).await?;
            let (mut send, mut recv) = node
                .open_mesh_subprotocol_stream(self.worker, PROTOCOL, MAJOR)
                .await?;
            self.open.work_limit = limit;
            wire::send(&mut send, &self.open).await?;
            let reply = wire::read(&mut recv).await?;
            self.stream = Some((send, recv));
            reply
        };
        match reply {
            Reply::Granted { work_limit } if work_limit == limit => Ok(()),
            Reply::Granted { .. } => anyhow::bail!("worker returned a different stage limit"),
            Reply::Finished { usage, outcome } => {
                self.report = Some((usage, outcome));
                anyhow::bail!("worker refused stage authorization")
            }
        }
    }

    async fn finish(
        self,
        outcome: StageOutcome,
        requested: u64,
    ) -> Result<(StageUsage, StageOutcome)> {
        let (usage, reported) = self.report(outcome).await?;
        validate_report(requested, outcome, usage, reported)?;
        Ok((usage, reported))
    }

    async fn report(self, outcome: StageOutcome) -> Result<(StageUsage, StageOutcome)> {
        if self.open.work_limit == 0 {
            return Ok((StageUsage::default(), outcome));
        }
        if let Some(report) = self.report {
            return Ok(report);
        }
        let stream = self
            .stream
            .context("worker did not acknowledge admission")?;
        finish_stream(stream, outcome).await
    }
}

pub(super) async fn finish_stream(
    (mut send, mut recv): (SendStream, RecvStream),
    outcome: StageOutcome,
) -> Result<(StageUsage, StageOutcome)> {
    // A worker that expired or unloaded may have sent its final report and
    // already stopped reading. The other half of this QUIC stream is valid
    // independently. Remote::finish still checks the outcome and the ceiling.
    if wire::send(&mut send, &Update::Finish { outcome })
        .await
        .is_ok()
    {
        let _ = send.finish();
    }
    match wire::read(&mut recv).await? {
        Reply::Finished { usage, outcome } => Ok((usage, outcome)),
        Reply::Granted { .. } => anyhow::bail!("worker did not return final usage"),
    }
}

pub(super) fn validate_report(
    requested: u64,
    outcome: StageOutcome,
    usage: StageUsage,
    reported: StageOutcome,
) -> Result<()> {
    ensure!(
        matches!(reported, StageOutcome::Failed | StageOutcome::Expired) || reported == outcome,
        "unexpected stage outcome"
    );
    ensure!(
        usage
            .prefill_tokens
            .checked_add(usage.decode_tokens)
            .and_then(|n| n.checked_add(usage.verify_tokens))
            .is_some_and(|total| total <= requested),
        "worker reported more positions than requested"
    );
    Ok(())
}
