use std::{
    collections::HashMap,
    path::Path,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow};
use mesh_llm_skippy_adapter::readiness::{
    StageReadinessProbe, materialize_stage_bind_addr, parse_bind_addr,
    start_binary_stage_ready_probe,
};
use skippy_coordinator::{ClaimDecision, ClaimFence, LoadClaimRef};
use skippy_protocol::{FlashAttentionType, PeerConfig, StageConfig};
use skippy_serving::{EmbeddedServerHandle, binary_transport::BinaryStageOptions};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};

mod inventory;
mod runtime_events;
#[cfg(test)]
mod tests;
mod types;

use super::StageSourceFetch;
use crate::mesh::stage_sessions::SessionRegistry;
use inventory::{layer_ranges, local_only_package_layers, resolve_inventory_source};
pub(crate) use types::*;

struct RunningStage {
    load: StageLoadRequest,
    server: EmbeddedServerHandle,
    compute_meter: Arc<skippy_serving::compute_meter::StageComputeMeter>,
    package: Option<super::materialization::ResolvedStagePackage>,
}

#[derive(Default)]
struct StageControlState {
    sessions: Option<SessionRegistry>,
    stages: HashMap<String, RunningStage>,
    /// Stopped stages whose server has not finished shutting down, usually
    /// because a worker is wedged in local execution. They stay tracked, and
    /// keep this node refusing new loads, until shutdown actually completes.
    draining: Vec<RunningStage>,
    coordinator_claims: ClaimFence,
    readiness_probe: Option<StageReadinessProbe>,
    telemetry: super::SkippyTelemetryOptions,
}

pub(crate) struct StageControlHandle {
    pub(crate) sessions: Option<SessionRegistry>,
    sender: mpsc::UnboundedSender<StageControlCommand>,
    shutdown: Option<oneshot::Sender<()>>,
    task: JoinHandle<Result<()>>,
}

impl StageControlHandle {
    pub(crate) fn sender(&self) -> mpsc::UnboundedSender<StageControlCommand> {
        self.sender.clone()
    }

    pub(crate) async fn shutdown(mut self) -> Result<()> {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(sessions) = self.sessions {
            sessions.shutdown().await;
        }
        self.task.await.context("join stage control loop")?
    }
}

#[cfg(test)]
pub(crate) fn spawn_stage_control_loop(
    telemetry: super::SkippyTelemetryOptions,
) -> StageControlHandle {
    spawn_stage_control_with_sessions(telemetry, None)
}

pub(crate) fn spawn_stage_control_with_sessions(
    telemetry: super::SkippyTelemetryOptions,
    sessions: Option<SessionRegistry>,
) -> StageControlHandle {
    spawn_stage_control_loop_with_state(StageControlState {
        sessions,
        telemetry,
        ..Default::default()
    })
}

fn spawn_stage_control_loop_with_state(mut state: StageControlState) -> StageControlHandle {
    let sessions = state.sessions.clone();
    let (tx, mut rx) = mpsc::unbounded_channel::<StageControlCommand>();
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
    let task = tokio::spawn(async move {
        // Parked stages are reaped on every command and on this tick, so a
        // node nobody talks to still clears one once its worker lets go.
        let mut reap = tokio::time::interval(STAGE_STOP_WAIT);
        reap.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                biased;
                _ = &mut shutdown_rx => break,
                _ = reap.tick(), if !state.draining.is_empty() => state.reap_draining(),
                command = rx.recv() => {
                    let Some(command) = command else { break };
                    match command {
                        StageControlCommand::Execute {
                            request,
                            requester,
                            source_fetch,
                            resp,
                        } => {
                            tokio::select! {
                                biased;
                                _ = &mut shutdown_rx => break,
                                result = state.handle(request, requester, source_fetch, &resp) => {
                                    let _ = resp.send(result);
                                }
                            }
                        }
                        StageControlCommand::ValidateLoad { load, resp } => {
                            let _ = resp.send(state.validate_load_claim(&load));
                        }
                    }
                }
            }
        }
        state.shutdown().await
    });
    StageControlHandle {
        sessions,
        sender: tx,
        shutdown: Some(shutdown_tx),
        task,
    }
}

impl StageControlState {
    async fn shutdown(&mut self) -> Result<()> {
        if let Some(probe) = self.readiness_probe.take() {
            probe.cancel_and_join().await;
        }
        let mut first_error = None;
        let draining = std::mem::take(&mut self.draining);
        for stage in self.stages.drain().map(|(_, stage)| stage).chain(draining) {
            if let Err(error) = stage.server.shutdown().await
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(())
    }

    async fn handle(
        &mut self,
        request: StageControlRequest,
        requester: iroh::EndpointId,
        source_fetch: StageSourceFetch,
        reply: &StageControlReply,
    ) -> Result<StageControlResponse> {
        self.reap_draining();
        match request {
            StageControlRequest::Claim(claim) => self
                .claim(claim, requester)
                .await
                .map(StageControlResponse::ClaimAccepted),
            StageControlRequest::Load(load) => self
                .load(load, requester, source_fetch, reply)
                .await
                .map(StageControlResponse::Ready),
            StageControlRequest::LoadLocal(mut load) => {
                load.local_source_required = true;
                self.load(load, requester, source_fetch, reply)
                    .await
                    .map(StageControlResponse::Ready)
            }
            StageControlRequest::Stop(stop) => self
                .stop(stop, requester)
                .await
                .map(StageControlResponse::Ready),
            StageControlRequest::Status(filter) => {
                Ok(StageControlResponse::Status(self.statuses(&filter)))
            }
            StageControlRequest::Inventory(request) => Ok(StageControlResponse::Inventory(
                self.inventory(request, source_fetch).await,
            )),
        }
    }

    async fn claim(
        &mut self,
        claim: StageCoordinatorClaim,
        requester: iroh::EndpointId,
    ) -> Result<StageCoordinatorClaimAck> {
        let attempted_claim = claim.clone();
        // A claim binds its term to the identity that issues it. The wire
        // conversion rejects a mismatched identity for remote commands; the
        // in-process control channel carries the local endpoint as requester.
        // Rejecting here keeps the fence from accepting a claim the requester
        // cannot own (#2217).
        if claim.coordinator_id.parse::<iroh::EndpointId>().ok() != Some(requester) {
            return Ok(StageCoordinatorClaimAck {
                accepted: false,
                claim: attempted_claim,
                error: Some(
                    "stage claim coordinator identity does not match the authenticated requester"
                        .to_string(),
                ),
            });
        }
        match self
            .coordinator_claims
            .accept_claim(claim, current_time_unix_ms())
        {
            ClaimDecision::Accepted {
                supersedes_term: Some(_),
                claim,
            } => {
                self.fence_stale_runtime_for_claim(&claim, requester)
                    .await?;
                Ok(StageCoordinatorClaimAck {
                    accepted: true,
                    claim,
                    error: None,
                })
            }
            ClaimDecision::Accepted { claim, .. } => Ok(StageCoordinatorClaimAck {
                accepted: true,
                claim,
                error: None,
            }),
            // A rejection carries the claim that holds the model here, so the
            // claimant can tell its own newer generation from another
            // coordinator's.
            ClaimDecision::Rejected { current, reason } => Ok(StageCoordinatorClaimAck {
                accepted: false,
                claim: current.unwrap_or(attempted_claim),
                error: Some(reason.to_string()),
            }),
        }
    }

    async fn inventory(
        &self,
        request: StageInventoryRequest,
        source_fetch: StageSourceFetch,
    ) -> StageLayerInventory {
        let source_request = request.clone();
        let (source, local_layers) = match tokio::task::spawn_blocking(move || {
            let source = resolve_inventory_source(&source_request, source_fetch);
            let local_layers = source
                .as_ref()
                .and_then(|_| local_only_package_layers(&source_request, source_fetch));
            (source, local_layers)
        })
        .await
        {
            Ok(resolved) => resolved,
            Err(error) => {
                tracing::warn!(
                    model_id = request.model_id,
                    package_ref = request.package_ref,
                    error = %error,
                    "GGUF inventory verification task failed"
                );
                (None, None)
            }
        };
        let layer_count = source
            .as_ref()
            .map(|source| source.layer_count)
            .unwrap_or(0);
        let available_ranges = if source.is_some()
            && layer_count > 0
            && crate::system::native_runtime_requirement::ensure_native_runtime_available().is_ok()
        {
            match &local_layers {
                Some(layers) => layer_ranges(layers, true),
                None => vec![LayerRange {
                    layer_start: 0,
                    layer_end: layer_count,
                }],
            }
        } else {
            Vec::new()
        };
        let ready_ranges = self
            .stages
            .values()
            .filter(|stage| {
                stage.load.model_id == request.model_id
                    && stage.load.package_ref == request.package_ref
                    && stage.load.manifest_sha256 == request.manifest_sha256
            })
            .map(|stage| LayerRange {
                layer_start: stage.load.layer_start,
                layer_end: stage.load.layer_end,
            })
            .collect::<Vec<_>>();
        let missing_ranges = if source.is_none() && layer_count > 0 {
            vec![LayerRange {
                layer_start: 0,
                layer_end: layer_count,
            }]
        } else if let Some(layers) = &local_layers {
            layer_ranges(layers, false)
        } else {
            Vec::new()
        };
        let content_addressed_ref =
            crate::inference::skippy::is_content_addressed_gguf_ref(&request.package_ref);
        let local_source_required = crate::inference::skippy::effective_local_source_required(
            &request.model_id,
            request.runtime_profile.as_deref(),
            request.local_source_required || content_addressed_ref,
        );
        let content_addressed_local_source =
            local_source_required.then_some(content_addressed_ref && source.is_some());
        StageLayerInventory {
            model_id: request.model_id,
            package_ref: request.package_ref,
            manifest_sha256: request.manifest_sha256,
            layer_count,
            ready_ranges,
            available_ranges,
            missing_ranges,
            source_model_path: (!local_source_required && !content_addressed_ref)
                .then(|| {
                    source
                        .as_ref()
                        .map(|source| source.path.to_string_lossy().to_string())
                })
                .flatten(),
            source_model_bytes: source.as_ref().and_then(|source| source.bytes),
            source_model_sha256: source.as_ref().and_then(|source| source.sha256.clone()),
            content_addressed_local_source,
            source_model_kind: source
                .as_ref()
                .map(|source| source.kind)
                .unwrap_or(SourceModelKind::Unknown),
        }
    }

    async fn load(
        &mut self,
        load: StageLoadRequest,
        requester: iroh::EndpointId,
        source_fetch: StageSourceFetch,
        reply: &StageControlReply,
    ) -> Result<StageReadyResponse> {
        let key = stage_key(&load.topology_id, &load.run_id, &load.stage_id);
        if let Some(existing) = self.stages.get(&key) {
            // An unbound load (no coordinator identity) never takes over a
            // generation a coordinator has bound: it carries no term or
            // identity to fence with (#2217).
            if load.coordinator_id.is_none() && existing.load.coordinator_id.is_some() {
                let error = "an unbound stage load cannot replace a coordinator-bound stage";
                return Ok(StageReadyResponse {
                    accepted: false,
                    removed_running_stage: false,
                    status: failed_status_from_load(&load, error.to_string()),
                    error: Some(error.to_string()),
                });
            }
        }
        if let Some(coordinator_id) = load.coordinator_id {
            // A claimed load must be issued by the coordinator it names. The
            // wire conversion rejects a mismatched identity for remote
            // commands; this keeps the execution boundary authoritative for
            // the in-process control channel (#2217).
            if coordinator_id != requester {
                let error =
                    "stage load coordinator identity does not match the authenticated requester";
                return Ok(StageReadyResponse {
                    accepted: false,
                    removed_running_stage: false,
                    status: failed_status_from_load(&load, error.to_string()),
                    error: Some(error.to_string()),
                });
            }
        }
        // A worker still wedged in local execution holds this node's runtime.
        // A fresh load would report `Ready` on top of it, so refuse it until
        // the stalled turn ends.
        if let Some(error) = self.local_stall_error() {
            return Ok(StageReadyResponse {
                accepted: false,
                removed_running_stage: false,
                status: failed_status_from_load(&load, error.clone()),
                error: Some(error),
            });
        }
        if let Err(error) =
            crate::system::native_runtime_requirement::ensure_native_runtime_available()
        {
            let error = error.to_string();
            return Ok(StageReadyResponse {
                accepted: false,
                removed_running_stage: false,
                status: failed_status_from_load(&load, error.clone()),
                error: Some(error),
            });
        }
        anyhow::ensure!(
            load.backend == "skippy",
            "unsupported stage backend '{}'",
            load.backend
        );
        if let Some(error) = self.validate_load_claim(&load) {
            return Ok(StageReadyResponse {
                accepted: false,
                removed_running_stage: false,
                status: failed_status_from_load(&load, error.clone()),
                error: Some(error),
            });
        }
        super::configure_materialized_stage_cache();
        self.start_stage(load, requester, source_fetch, reply).await
    }

    /// Start the stage of an accepted `load`, in place of the ones it replaces.
    /// Those stop last, just before the new stage starts, so they keep serving
    /// when its files or its configuration turn out to be unusable.
    async fn start_stage(
        &mut self,
        mut load: StageLoadRequest,
        requester: iroh::EndpointId,
        source_fetch: StageSourceFetch,
        reply: &StageControlReply,
    ) -> Result<StageReadyResponse> {
        let stage_op = runtime_events::StageLoadOperation::begin(
            &load.topology_id,
            &load.stage_id,
            load.layer_start,
            load.layer_end,
        );
        load = tokio::task::spawn_blocking(move || {
            crate::inference::skippy::apply_verified_local_source(&mut load).map(|_| load)
        })
        .await
        .context("join verify local-required stage load source task")??;
        let key = stage_key(&load.topology_id, &load.run_id, &load.stage_id);
        let mut effective_load = load;
        if let Some(plan) = effective_load.dflash.as_mut() {
            crate::inference::skippy::materialize_split_dflash_draft(plan, source_fetch).await;
        }
        settle_final_stage_dflash(&mut effective_load);
        let package_request = effective_load.clone();
        let mut resolved_package = None;
        if let Some(package) = tokio::task::spawn_blocking(move || {
            resolve_stage_load_package_with_borrowed_tensors(&package_request, source_fetch)
        })
        .await
        .context("join resolve stage load package task")??
        {
            effective_load.model_path = Some(package.local_ref.clone());
            effective_load.source_model_bytes = package.source_model_bytes;
            resolved_package = Some(package);
        }
        let sessions = self
            .sessions
            .clone()
            .map(|registry| {
                registry
                    .prepare(&effective_load, requester)
                    .map(|stage| (registry, stage))
            })
            .transpose()?;
        let bind_addr = materialize_stage_bind_addr(parse_bind_addr(&effective_load.bind_addr)?)?;
        effective_load.bind_addr = bind_addr.to_string();
        let config = stage_config(&effective_load, resolved_package.as_ref())?;
        let compute_meter = Arc::new(skippy_serving::compute_meter::StageComputeMeter::default());
        let options = BinaryStageOptions {
            tuning: Default::default(),
            config,
            topology: None,
            bind_addr,
            metrics_otlp_grpc: self.telemetry.metrics_otlp_grpc.clone(),
            telemetry_queue_capacity: self.telemetry.queue_capacity,
            telemetry_level: self.telemetry.level,
            max_inflight: effective_load.lane_count as usize,
            reply_credit_limit: None,
            async_prefill_forward: true,
            downstream_wire_condition: super::benchmark_downstream_wire_condition()?,
            downstream_connect_timeout_secs: 30,
            native_mtp_enabled: effective_load.native_mtp_enabled,
            continuous_batching: effective_load.continuous_batching,
            last_stage_decode_batch: effective_load.last_stage_decode_batch,
            openai: None,
            l3_manager: crate::runtime::kv_disk_config::node_kv_disk_manager(),
            receipts: super::receipts::later_stage_options(&effective_load),
            compute_meter: Some(compute_meter.clone()),
            split_dflash: effective_load.dflash.clone(),
            trace: Default::default(),
        };
        self.stop_replaced_stages(&effective_load, reply).await?;
        let sessions = sessions.map(|(registry, stage)| registry.register(stage));
        let server = skippy_serving::start_binary_stage_with_sessions(options, sessions);
        self.stages.insert(
            key.clone(),
            RunningStage {
                load: effective_load.clone(),
                server,
                compute_meter,
                package: resolved_package,
            },
        );
        self.readiness_probe = Some(start_binary_stage_ready_probe(
            bind_addr,
            stage_load_timeout(&effective_load),
        ));
        let readiness_result = {
            let probe = self
                .readiness_probe
                .as_mut()
                .expect("binary stage readiness probe must remain registered while pending");
            probe.wait().await
        };
        self.readiness_probe.take();
        if let Err(error) = readiness_result {
            let stage = self
                .stages
                .remove(&key)
                .expect("newly started stage must remain registered while readiness is pending");
            let last_error = stage.server.status().last_error;
            let context = stage_load_failure_context(
                &effective_load,
                "binary stage did not become ready",
                last_error.as_deref(),
            );
            let _ = stage.server.shutdown().await;
            stage_op.failed(mesh_llm_runtime_event_contracts::ReasonCode::ModelFormatOrLoadFailure);
            return Err(error.context(context));
        }

        let status = self
            .statuses(&StageStatusFilter {
                topology_id: Some(effective_load.topology_id.clone()),
                run_id: Some(effective_load.run_id.clone()),
                stage_id: Some(effective_load.stage_id.clone()),
            })
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("stage status missing after load"))?;
        stage_op.ready(effective_load.lane_count);
        Ok(StageReadyResponse {
            accepted: true,
            removed_running_stage: false,
            status,
            error: None,
        })
    }

    async fn stop(
        &mut self,
        stop: StageStopRequest,
        requester: iroh::EndpointId,
    ) -> Result<StageReadyResponse> {
        let key = stage_key(&stop.topology_id, &stop.run_id, &stop.stage_id);
        let Some(existing) = self.stages.remove(&key) else {
            let status = stopped_status(&stop);
            return Ok(StageReadyResponse {
                accepted: true,
                removed_running_stage: false,
                status,
                error: None,
            });
        };
        // Shutdown binds to the coordinator identity the running stage was
        // loaded under. A stop from any other requester must not take the
        // stage down, whatever term it claims (#2217).
        if let Some(coordinator_id) = existing.load.coordinator_id
            && coordinator_id != requester
        {
            let status = status_from_running(&existing);
            self.stages.insert(key, existing);
            return Ok(StageReadyResponse {
                accepted: false,
                removed_running_stage: false,
                status,
                error: Some("stage stop requester is not the stage coordinator".to_string()),
            });
        }
        if stop.coordinator_term < existing.load.coordinator_term {
            let current_term = existing.load.coordinator_term;
            let status = status_from_running(&existing);
            self.stages.insert(key, existing);
            return Ok(StageReadyResponse {
                accepted: false,
                removed_running_stage: false,
                status,
                error: Some(format!(
                    "stale coordinator term {} < {}",
                    stop.coordinator_term, current_term
                )),
            });
        }
        if stop.shutdown_generation < existing.load.shutdown_generation {
            let status = status_from_running(&existing);
            self.stages.insert(key, existing);
            return Ok(StageReadyResponse {
                accepted: false,
                removed_running_stage: false,
                status,
                error: Some("stale shutdown generation".to_string()),
            });
        }
        let stage_op = runtime_events::StageStopOperation::begin(&stop.topology_id, &stop.stage_id);
        let mut status = status_from_running(&existing);
        status.state = StageRuntimeState::Stopping;
        let mut existing = existing;
        existing.server.request_shutdown();
        // A wedged worker can hold shutdown open indefinitely. Waiting for it
        // here would stall every later command on this node, so park the
        // stage and answer; it stays tracked until shutdown completes.
        match wait_or_park(&mut existing, STAGE_STOP_WAIT).await {
            Some(result) => result?,
            None => {
                status.error = Some(STAGE_SHUTDOWN_PENDING.to_string());
                status.shutdown_generation = stop.shutdown_generation;
                self.draining.push(existing);
                return Ok(StageReadyResponse {
                    accepted: true,
                    removed_running_stage: true,
                    status,
                    error: None,
                });
            }
        }
        status.state = StageRuntimeState::Stopped;
        status.shutdown_generation = stop.shutdown_generation;
        stage_op.stopped();
        Ok(StageReadyResponse {
            accepted: true,
            removed_running_stage: true,
            status,
            error: None,
        })
    }

    /// Drop parked stages whose shutdown has finished since the last command.
    fn reap_draining(&mut self) {
        reap_parked(&mut self.draining);
    }

    /// The stall error of any running stage on this node.
    fn local_stall_error(&self) -> Option<String> {
        load_refusal(
            !self.draining.is_empty(),
            self.stages
                .values()
                .map(|stage| stage.server.status().local_execution_busy_for),
        )
    }

    fn statuses(&self, filter: &StageStatusFilter) -> Vec<StageStatusSnapshot> {
        let running = self.stages.values().map(status_from_running);
        let draining = self.draining.iter().map(|stage| {
            let mut status = status_from_running(stage);
            status.state = StageRuntimeState::Stopping;
            status.error = Some(STAGE_SHUTDOWN_PENDING.to_string());
            status
        });
        let loads = self
            .stages
            .values()
            .chain(&self.draining)
            .map(|stage| &stage.load);
        loads
            .zip(running.chain(draining))
            .filter(|(load, _)| filter.matches(load))
            .map(|(_, status)| status)
            .collect()
    }

    fn validate_load_claim(&self, load: &StageLoadRequest) -> Option<String> {
        if load.coordinator_term == 0 && load.coordinator_id.is_none() {
            return None;
        }
        self.coordinator_claims
            .validate_load(&load_claim_ref(load), current_time_unix_ms())
            .err()
            .map(|error| error.to_string())
    }

    /// Stop the stage `load` reloads, if any, and the stages of the model's
    /// older generations, which a claim of the same coordinator left running.
    /// Refuses once nobody waits for `reply`: a coordinator that gave up on the
    /// load, however long its files took, went back to those stages.
    async fn stop_replaced_stages(
        &mut self,
        load: &StageLoadRequest,
        reply: &StageControlReply,
    ) -> Result<()> {
        anyhow::ensure!(
            !reply.is_closed(),
            "the coordinator gave up on this load before it could replace a stage"
        );
        let reloaded_key = stage_key(&load.topology_id, &load.run_id, &load.stage_id);
        let replaced_keys = self
            .stages
            .iter()
            .filter_map(|(key, stage)| {
                (*key == reloaded_key
                    || (stage.load.model_id == load.model_id
                        && stage.load.package_ref == load.package_ref
                        && stage.load.manifest_sha256 == load.manifest_sha256
                        && stage.load.coordinator_term < load.coordinator_term))
                    .then_some(key.clone())
            })
            .collect::<Vec<_>>();
        for key in replaced_keys {
            if let Some(stage) = self.stages.remove(&key)
                && let Err(error) = stage.server.shutdown().await
            {
                // The server had already failed on its own and is gone, which
                // is no reason to refuse its replacement.
                tracing::warn!(
                    topology_id = %stage.load.topology_id,
                    run_id = %stage.load.run_id,
                    stage_id = %stage.load.stage_id,
                    error = %error,
                    "replaced stage had already failed"
                );
            }
        }
        Ok(())
    }

    /// Stop the older stages of the claimed model when another coordinator
    /// takes it over. The claimant's own older stages keep serving, because its
    /// new generation may still fail to load: `stop_replaced_stages` stops them
    /// when the new stage is about to start.
    async fn fence_stale_runtime_for_claim(
        &mut self,
        claim: &StageCoordinatorClaim,
        claimant: iroh::EndpointId,
    ) -> Result<()> {
        let stale_keys = self
            .stages
            .iter()
            .filter_map(|(key, stage)| {
                (stage.load.model_id == claim.model_id
                    && stage.load.package_ref == claim.package_ref
                    && stage.load.manifest_sha256 == claim.manifest_sha256
                    && stage.load.coordinator_term < claim.coordinator_term
                    && stage.load.coordinator_id != Some(claimant))
                .then_some(key.clone())
            })
            .collect::<Vec<_>>();
        for key in stale_keys {
            if let Some(stage) = self.stages.remove(&key) {
                stage.server.shutdown().await?;
            }
        }

        Ok(())
    }
}

impl StageStatusFilter {
    fn matches(&self, load: &StageLoadRequest) -> bool {
        self.topology_id
            .as_ref()
            .is_none_or(|value| value == &load.topology_id)
            && self
                .run_id
                .as_ref()
                .is_none_or(|value| value == &load.run_id)
            && self
                .stage_id
                .as_ref()
                .is_none_or(|value| value == &load.stage_id)
    }
}

fn stage_key(topology_id: &str, run_id: &str, stage_id: &str) -> String {
    format!("{topology_id}\n{run_id}\n{stage_id}")
}

fn current_time_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn load_claim_ref(load: &StageLoadRequest) -> LoadClaimRef {
    LoadClaimRef {
        model_id: load.model_id.clone(),
        package_ref: load.package_ref.clone(),
        manifest_sha256: load.manifest_sha256.clone(),
        topology_id: load.topology_id.clone(),
        run_id: load.run_id.clone(),
        coordinator_id: load.coordinator_id.map(|id| id.to_string()),
        coordinator_term: load.coordinator_term,
        participant_set_hash: load.participant_set_hash.clone(),
        topology_hash: load.topology_hash.clone(),
    }
}

pub(crate) fn stage_load_timeout(load: &StageLoadRequest) -> Duration {
    mesh_llm_skippy_adapter::readiness::stage_load_timeout(load.source_model_bytes)
}

fn stage_load_failure_context(
    load: &StageLoadRequest,
    error: &str,
    last_error: Option<&str>,
) -> String {
    let source_bytes = load
        .source_model_bytes
        .map(|bytes| bytes.to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let device = load
        .selected_device
        .as_ref()
        .map(|device| device.backend_device.as_str())
        .unwrap_or("auto");
    format!(
        "split stage load failed: model={} topology={} run={} stage={} index={} layers={}..{} mode={:?} bind={} ctx={} lanes={} source_bytes={} device={} error={} last_error={}",
        load.model_id,
        load.topology_id,
        load.run_id,
        load.stage_id,
        load.stage_index,
        load.layer_start,
        load.layer_end,
        load.load_mode,
        load.bind_addr,
        load.ctx_size,
        load.lane_count,
        source_bytes,
        device,
        error,
        last_error.unwrap_or("none"),
    )
}

fn stage_config(
    load: &StageLoadRequest,
    package: Option<&super::materialization::ResolvedStagePackage>,
) -> Result<StageConfig> {
    let options = skippy_api::stage_load::AdmittedStageOptions {
        topology_id: load.topology_id.clone(),
        run_id: load.run_id.clone(),
        model_id: load.model_id.clone(),
        stage_id: load.stage_id.clone(),
        layer_start: load.layer_start,
        layer_end: load.layer_end,
        ctx_size: load.ctx_size,
        lane_count: load.lane_count,
        selected_device: load.selected_device.clone(),
        package_ref: load.package_ref.clone(),
        manifest_sha256: load.manifest_sha256.clone(),
        model_path: load.model_path.clone(),
        source_model_sha256: load.source_model_sha256.clone(),
        source_model_bytes: load.source_model_bytes,
        projector_path: load.projector_path.clone(),
        projector_use_gpu: load.projector_use_gpu,
        media_marker: load.media_marker.clone(),
        image_min_tokens: load.image_min_tokens,
        image_max_tokens: load.image_max_tokens,
        batch_max_tokens: load.batch_max_tokens,
        glm_dsa_policy: load.glm_dsa_policy,
        generation_signal_window: load.generation_signal_window,
        activation_codec: load.activation_codec,
        activation_codec_policy: load.activation_codec_policy,
        stage_index: load.stage_index,
        n_batch: load.n_batch,
        n_ubatch: load.n_ubatch,
        n_gpu_layers: load.n_gpu_layers,
        mmap: load.mmap,
        mlock: load.mlock,
        runtime_settings: load.runtime_settings,
        cache_type_k: load.cache_type_k.clone(),
        cache_type_v: load.cache_type_v.clone(),
        flash_attn_type: load.flash_attn_type,
        load_mode: load.load_mode.clone(),
        native_mtp_enabled: load.native_mtp_enabled,
        bind_addr: load.bind_addr.clone(),
        // Mesh has no request-tier policy, so a stage caps nothing: it serves
        // whatever tier its coordinator stamps. None would cap it at `local`.
        max_request_tier: Some("mesh".to_string()),
        upstream: load.upstream.as_ref().map(peer_config),
        downstream: load.downstream.as_ref().map(peer_config),
        admission: load.admission.clone(),
    };
    options.validate()?;
    let resident_tensor_names = admitted_resident_tensor_names(load, package)?;
    skippy_api::stage_load::admitted_stage_config(&options, package, resident_tensor_names)
}

pub(crate) fn admitted_activation_frontier(
    load: &StageLoadRequest,
) -> Result<&skippy_protocol::StageAdmissionProfile> {
    skippy_api::stage_load::admitted_activation_frontier(&load.admission)
}

/// A final stage with a split DFlash plan serves the draft when this node has
/// it, which replaces native MTP; without it the stage drops the plan (no
/// borrowed tensors, no extra rollback depth) and keeps the native MTP the
/// planner sent for that case. The stage reports which it did in its status.
fn settle_final_stage_dflash(load: &mut StageLoadRequest) {
    if load.downstream.is_some() {
        return;
    }
    match load.dflash.as_ref() {
        Some(plan) if plan.drafts() => load.native_mtp_enabled = false,
        Some(_) => load.dflash = None,
        None => {}
    }
}

/// [`super::materialization::resolve_stage_load_package`] with the target
/// tensors a drafting final stage's DFlash draft borrows added to the
/// admitted closure, so the stage fetches the artifacts that hold them. The
/// admission itself, which the status attests, is unchanged. When the
/// package cannot supply them the stage resolves its admission alone and
/// serves without the draft.
fn resolve_stage_load_package_with_borrowed_tensors(
    load: &StageLoadRequest,
    fetch: StageSourceFetch,
) -> Result<Option<super::materialization::ResolvedStagePackage>> {
    let borrowed = load.dflash.as_ref().and_then(|plan| {
        skippy_serving::split_dflash::borrowed_resident_tensor_ids(
            plan,
            load.downstream.is_none(),
            &load.admission.resident_tensor_ids,
        )
    });
    if let Some(resident_tensor_ids) = borrowed {
        let mut widened = load.clone();
        widened.admission.resident_tensor_ids = resident_tensor_ids;
        match super::materialization::resolve_stage_load_package(&widened, fetch) {
            Ok(package) => return Ok(package),
            Err(error) => tracing::warn!(
                stage = load.stage_id,
                error = format!("{error:#}"),
                "cannot fetch the tensors the split DFlash draft borrows; resolving the stage without them"
            ),
        }
    }
    super::materialization::resolve_stage_load_package(load, fetch)
}

pub(crate) fn admitted_resident_tensor_names(
    load: &StageLoadRequest,
    package: Option<&super::materialization::ResolvedStagePackage>,
) -> Result<Vec<String>> {
    let package_ref = package
        .map(|package| package.local_ref.as_str())
        .unwrap_or(&load.package_ref);
    let manifest: skippy_package_format::PackageManifest = if super::is_package_v2_ref(package_ref)
    {
        let manifest_path = Path::new(package_ref).join("model-package.json");
        let manifest =
            serde_json::from_slice(&std::fs::read(&manifest_path).with_context(|| {
                format!("read package-v2 manifest {}", manifest_path.display())
            })?)
            .with_context(|| format!("parse package-v2 manifest {}", manifest_path.display()))?;
        skippy_model::package_carrier::resolve_package_carrier_from_dir(manifest, package_ref)
            .context("resolve package-v2 metadata carrier")?
    } else if super::is_content_addressed_gguf_ref(&load.package_ref) {
        let model_path = load
            .model_path
            .as_deref()
            .context("direct-GGUF stage load requires a verified local model path")?;
        let identity = super::verify_registered_content_source(
            &load.model_id,
            &load.package_ref,
            &load.manifest_sha256,
            load.source_model_sha256
                .as_deref()
                .context("direct-GGUF stage load requires a source SHA-256")?,
        )?;
        anyhow::ensure!(
            identity.source_model_path == Path::new(model_path),
            "verified direct-GGUF planning path differs from the stage load path"
        );
        super::direct_gguf_planning_manifest_from_identity(&load.model_id, &identity)?.0
    } else if load.package_ref.starts_with("gguf://") {
        let model_path = load
            .model_path
            .as_deref()
            .context("direct-GGUF stage load requires a local model path")?;
        let identity = super::synthetic_direct_gguf_package(&load.model_id, Path::new(model_path))?;
        super::direct_gguf_planning_manifest_from_identity(&load.model_id, &identity)?.0
    } else {
        return Ok(Vec::new());
    };
    skippy_api::stage_load::admitted_resident_tensor_names(&load.admission, &manifest)
}

fn peer_config(peer: &StagePeerDescriptor) -> PeerConfig {
    PeerConfig {
        persistent_lane_marker: peer.persistent_lane_marker,
        stage_id: peer.stage_id.clone(),
        stage_index: peer.stage_index,
        endpoint: peer.endpoint.clone(),
    }
}

fn status_from_running(stage: &RunningStage) -> StageStatusSnapshot {
    let server = stage.server.status();
    let compute = stage.compute_meter.snapshot();
    let state = match server.state {
        skippy_serving::EmbeddedState::Starting => StageRuntimeState::Starting,
        skippy_serving::EmbeddedState::Ready => StageRuntimeState::Ready,
        skippy_serving::EmbeddedState::Stopping => StageRuntimeState::Stopping,
        skippy_serving::EmbeddedState::Stopped => StageRuntimeState::Stopped,
        skippy_serving::EmbeddedState::Failed => StageRuntimeState::Failed,
    };
    let (state, stall_error) = with_local_stall(state, server.local_execution_busy_for);
    let content_addressed_ref =
        crate::inference::skippy::is_content_addressed_gguf_ref(&stage.load.package_ref);
    StageStatusSnapshot {
        topology_id: stage.load.topology_id.clone(),
        run_id: stage.load.run_id.clone(),
        model_id: stage.load.model_id.clone(),
        backend: stage.load.backend.clone(),
        package_ref: Some(stage.load.package_ref.clone()),
        manifest_sha256: Some(stage.load.manifest_sha256.clone()),
        source_model_path: (!content_addressed_ref)
            .then(|| {
                stage
                    .package
                    .as_ref()
                    .map(|package| package.source_model_path.clone())
                    .or_else(|| stage.load.model_path.clone())
            })
            .flatten(),
        source_model_sha256: stage
            .package
            .as_ref()
            .map(|package| package.source_model_sha256.clone())
            .or_else(|| stage.load.source_model_sha256.clone()),
        source_model_bytes: stage
            .package
            .as_ref()
            .and_then(|package| package.source_model_bytes)
            .or(stage.load.source_model_bytes),
        materialized_path: None,
        materialized_pinned: false,
        projector_path: (!stage.load.local_source_required && !content_addressed_ref)
            .then(|| stage.load.projector_path.clone())
            .flatten(),
        stage_id: stage.load.stage_id.clone(),
        stage_index: stage.load.stage_index,
        layer_start: stage.load.layer_start,
        layer_end: stage.load.layer_end,
        admission: Some(stage.load.admission.clone()),
        activation_codec: stage.load.activation_codec,
        activation_codec_policy: stage.load.activation_codec_policy,
        state,
        bind_addr: server.bind_addr.to_string(),
        input_activation_boundary: server.input_activation_boundary,
        output_activation_boundary: server.output_activation_boundary,
        selected_device: stage.load.selected_device.clone(),
        ctx_size: stage.load.ctx_size,
        lane_count: stage.load.lane_count,
        n_batch: stage.load.n_batch,
        n_ubatch: stage.load.n_ubatch,
        flash_attn_type: stage.load.flash_attn_type,
        error: stall_error.or_else(|| server.last_error.clone()),
        shutdown_generation: stage.load.shutdown_generation,
        coordinator_term: stage.load.coordinator_term,
        coordinator_id: stage.load.coordinator_id,
        lease_until_unix_ms: stage.load.lease_until_unix_ms,
        compute_busy_nanos: compute.busy_nanos,
        compute_operations: compute.operations,
        compute_decode_tokens: compute.decode_tokens,
        compute_verify_tokens: compute.verify_tokens,
        dflash_target_layers: server.split_dflash_target_layers.clone(),
        dflash_context_window: server.split_dflash_context_window,
        dflash_feature_encodings: server.split_dflash_feature_encodings.clone(),
        issues_receipts: local_stage_load_issues_receipts(&stage.load),
        receipts_keep_recurrent_state: None,
    }
}

/// Longest one unit of local stage work may run before the stage counts as
/// hung. Skippy splits prefill into chunks that each finish well inside its
/// 30 s stage reply deadline, so a turn this long means the worker is wedged,
/// not busy. Time spent waiting on another stage is not counted.
const STAGE_LOCAL_STALL_BUDGET: Duration = Duration::from_secs(60);

/// How long a stop waits for its stage to shut down before parking it.
const STAGE_STOP_WAIT: Duration = Duration::from_secs(5);

/// A stage whose shutdown can be awaited; abstracted so parking is testable.
trait StageShutdown {
    async fn join_shutdown(&mut self) -> Result<()>;
}

impl StageShutdown for RunningStage {
    async fn join_shutdown(&mut self) -> Result<()> {
        self.server.join().await
    }
}

/// Wait up to `wait` for a stage whose shutdown was requested. `None` means
/// it is still shutting down and the caller should park it.
async fn wait_or_park<S: StageShutdown>(stage: &mut S, wait: Duration) -> Option<Result<()>> {
    tokio::time::timeout(wait, stage.join_shutdown()).await.ok()
}

/// Drop parked stages whose shutdown has completed.
fn reap_parked<S: StageShutdown>(parked: &mut Vec<S>) {
    parked
        .retain_mut(|stage| futures_util::FutureExt::now_or_never(stage.join_shutdown()).is_none());
}

/// Why this node must refuse a stage load, if it must: a parked stage still
/// shutting down, or a running stage stalled in local execution.
fn load_refusal(
    parked: bool,
    busy_fors: impl IntoIterator<Item = Option<Duration>>,
) -> Option<String> {
    if parked {
        return Some(STAGE_SHUTDOWN_PENDING.to_string());
    }
    busy_fors
        .into_iter()
        .find_map(|busy| with_local_stall(StageRuntimeState::Ready, busy).1)
}

const STAGE_SHUTDOWN_PENDING: &str = "stage shutdown is still waiting on a stalled worker";

/// A stage whose worker has been inside one unit of local work past the
/// budget reports `Failed`, whatever its lifecycle says. The check reads the
/// live clock on every status query, so a stage cannot look `Ready` again
/// until the stalled turn actually ends.
fn with_local_stall(
    state: StageRuntimeState,
    busy_for: Option<Duration>,
) -> (StageRuntimeState, Option<String>) {
    match busy_for {
        Some(busy) if busy >= STAGE_LOCAL_STALL_BUDGET && state == StageRuntimeState::Ready => (
            StageRuntimeState::Failed,
            Some(format!(
                "stage worker stalled in local execution for {}s",
                busy.as_secs()
            )),
        ),
        _ => (state, None),
    }
}

/// Whether a local downstream stage's load configuration satisfies the backend
/// and KV-cache requirements for auditable receipts.
fn local_stage_load_issues_receipts(load: &StageLoadRequest) -> bool {
    if !load.issue_receipts {
        return false;
    }
    let audited_cache = |name: &str| {
        (0..64).any(|id| {
            skippy_receipts::cache_types::audited(id).is_some()
                && skippy_receipts::cache_types::name(id).eq_ignore_ascii_case(name)
        })
    };
    if !audited_cache(&load.cache_type_k) || !audited_cache(&load.cache_type_v) {
        return false;
    }
    match load.selected_device.as_ref() {
        Some(device) => super::receipts::receipts_backend_is_audited(&device.backend_device),
        None => skippy_runtime::backend_devices().is_ok_and(|devices| {
            let gpus: Vec<&str> = devices
                .iter()
                .filter(|d| {
                    matches!(
                        d.device_type,
                        skippy_runtime::BackendDeviceType::Gpu
                            | skippy_runtime::BackendDeviceType::IntegratedGpu
                    )
                })
                .map(|d| d.name.as_str())
                .collect();
            if gpus.is_empty() {
                true
            } else {
                gpus.iter()
                    .all(|name| super::receipts::receipts_backend_is_audited(name))
            }
        }),
    }
}

fn stopped_status(stop: &StageStopRequest) -> StageStatusSnapshot {
    StageStatusSnapshot {
        topology_id: stop.topology_id.clone(),
        run_id: stop.run_id.clone(),
        model_id: String::new(),
        backend: "skippy".to_string(),
        package_ref: None,
        manifest_sha256: None,
        source_model_path: None,
        source_model_sha256: None,
        source_model_bytes: None,
        materialized_path: None,
        materialized_pinned: false,
        projector_path: None,
        stage_id: stop.stage_id.clone(),
        stage_index: 0,
        layer_start: 0,
        layer_end: 0,
        admission: None,
        activation_codec: skippy_protocol::StageActivationCodec::default(),
        activation_codec_policy: skippy_protocol::StageActivationCodecPolicy::default(),
        state: StageRuntimeState::Stopped,
        bind_addr: String::new(),
        input_activation_boundary: None,
        output_activation_boundary: None,
        selected_device: None,
        ctx_size: 0,
        lane_count: 0,
        n_batch: None,
        n_ubatch: None,
        flash_attn_type: FlashAttentionType::Auto,
        error: None,
        shutdown_generation: stop.shutdown_generation,
        coordinator_term: stop.coordinator_term,
        coordinator_id: None,
        lease_until_unix_ms: 0,
        compute_busy_nanos: 0,
        compute_operations: 0,
        compute_decode_tokens: 0,
        compute_verify_tokens: 0,
        dflash_target_layers: None,
        dflash_context_window: None,
        dflash_feature_encodings: Vec::new(),
        issues_receipts: false,
        receipts_keep_recurrent_state: None,
    }
}

fn failed_status_from_load(load: &StageLoadRequest, error: String) -> StageStatusSnapshot {
    let content_addressed_ref =
        crate::inference::skippy::is_content_addressed_gguf_ref(&load.package_ref);
    StageStatusSnapshot {
        topology_id: load.topology_id.clone(),
        run_id: load.run_id.clone(),
        model_id: load.model_id.clone(),
        backend: load.backend.clone(),
        package_ref: Some(load.package_ref.clone()),
        manifest_sha256: Some(load.manifest_sha256.clone()),
        source_model_path: (!content_addressed_ref)
            .then(|| load.model_path.clone())
            .flatten(),
        source_model_sha256: load.source_model_sha256.clone(),
        source_model_bytes: load.source_model_bytes,
        materialized_path: None,
        materialized_pinned: false,
        projector_path: (!load.local_source_required && !content_addressed_ref)
            .then(|| load.projector_path.clone())
            .flatten(),
        stage_id: load.stage_id.clone(),
        stage_index: load.stage_index,
        layer_start: load.layer_start,
        layer_end: load.layer_end,
        admission: Some(load.admission.clone()),
        activation_codec: load.activation_codec,
        activation_codec_policy: load.activation_codec_policy,
        state: StageRuntimeState::Failed,
        bind_addr: load.bind_addr.clone(),
        input_activation_boundary: None,
        output_activation_boundary: None,
        selected_device: load.selected_device.clone(),
        ctx_size: load.ctx_size,
        lane_count: load.lane_count,
        n_batch: load.n_batch,
        n_ubatch: load.n_ubatch,
        flash_attn_type: load.flash_attn_type,
        error: Some(error),
        shutdown_generation: load.shutdown_generation,
        coordinator_term: load.coordinator_term,
        coordinator_id: load.coordinator_id,
        lease_until_unix_ms: load.lease_until_unix_ms,
        compute_busy_nanos: 0,
        compute_operations: 0,
        compute_decode_tokens: 0,
        compute_verify_tokens: 0,
        dflash_target_layers: None,
        dflash_context_window: None,
        dflash_feature_encodings: Vec::new(),
        issues_receipts: false,
        receipts_keep_recurrent_state: None,
    }
}
