//! Drained swaps can fail after a downstream worker has replaced its old
//! stage. Only fresh replies for the exact old generation permit resuming it.
use super::{
    AUTO_BALANCE_DRAIN_TIMEOUT, DrainAckLifecycle, SplitCoordinatorEvent, SplitTopologyCoordinator,
    SplitTopologyGeneration, skippy,
};
use crate::runtime::instance_lifecycle::{DrainCoordinator, DrainResult};
use crate::runtime::split_planning::SplitCapacityModel;
use anyhow::Context;
use std::time::{Duration, Instant};

impl SplitTopologyCoordinator {
    pub(super) fn check_stage0_overlap(
        &self,
        candidate: &SplitTopologyGeneration,
    ) -> anyhow::Result<()> {
        let current = self
            .active
            .stages
            .first()
            .context("missing active stage zero")?;
        let next = candidate
            .stages
            .first()
            .context("missing replacement stage zero")?;
        anyhow::ensure!(
            current.node_id == self.node.id() && next.node_id == current.node_id,
            "stage zero must remain on the coordinator"
        );
        let owner = candidate
            .participants
            .iter()
            .find(|p| p.node_id == next.node_id)
            .context("missing coordinator capacity")?;
        SplitCapacityModel::new(&self.topology_resources, self.ctx_size, self.slots)
            .validate_stage0_overlap(&self.package, owner, current.layer_end, next.layer_end)
    }

    pub(super) async fn replace_healthy_generation(
        &mut self,
        reason: &'static str,
        candidate: SplitTopologyGeneration,
    ) -> bool {
        if let Err(error) = self.check_stage0_overlap(&candidate) {
            tracing::info!(model_ref = self.model_ref, reason, %error,
                "keeping serving split because both stage zero loads must fit during cutover");
            return false;
        }
        let Some((lifecycle, deadline)) = self.drain_serving_generation(reason).await else {
            return false;
        };
        let Err(error) = self
            .load_and_publish_candidate(reason, candidate, Some(deadline))
            .await
        else {
            return true;
        };
        if !lifecycle.lock().await.owns_cutover_drain(deadline) {
            return false;
        }
        tracing::warn!(model_ref = self.model_ref, reason, %error,
            "split cutover failed; checking the previous generation before reopening admission");
        self.recover_failed_cutover(lifecycle, deadline).await;
        false
    }

    async fn recover_failed_cutover(&mut self, lifecycle: DrainAckLifecycle, deadline: Instant) {
        let active = &self.active;
        let node = &self.node;
        let missing = unconfirmed_stages(active, |peer, filter| async move {
            let request = skippy::StageControlRequest::Status(filter);
            let response = tokio::time::timeout(
                Duration::from_secs(2),
                node.send_stage_control(peer, request),
            )
            .await
            .ok()?
            .ok()?;
            let skippy::StageControlResponse::Status(statuses) = response else {
                return None;
            };
            let [status]: [_; 1] = statuses.try_into().ok()?;
            Some(status)
        })
        .await;
        if !lifecycle.lock().await.owns_cutover_drain(deadline) {
            return;
        }
        if missing.is_empty() {
            lifecycle.lock().await.cancel_cutover_drain(deadline);
        } else {
            // The runtime loop tears this coordinator down and relaunches
            // from a new election. The old stage zero stays drained.
            self.auto_balance = None;
            self.publish_withdrawal("incomplete_generation_after_cutover", missing)
                .await;
        }
    }

    /// Queueing and acknowledgement share the same deadline as the drain.
    async fn request_cutover_drain(
        &self,
        reason: &'static str,
        deadline: Instant,
    ) -> Option<DrainAckLifecycle> {
        let (ack, ack_rx) = tokio::sync::oneshot::channel();
        let event = SplitCoordinatorEvent::Drain(super::super::SplitCoordinatorDrainEvent {
            reason,
            deadline,
            ack,
        });
        let request = async {
            self.event_tx.send(event).await.ok()?;
            ack_rx.await.ok().flatten()
        };
        match tokio::time::timeout_at(deadline.into(), request).await {
            Ok(Some(lifecycle)) => Some(lifecycle),
            _ => {
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    "runtime loop did not acknowledge the drain within the cutover deadline"
                );
                None
            }
        }
    }

    /// Stop new admissions and wait (bounded) for in-flight requests.
    async fn drain_serving_generation(
        &self,
        reason: &'static str,
    ) -> Option<(DrainAckLifecycle, Instant)> {
        let deadline = Instant::now() + AUTO_BALANCE_DRAIN_TIMEOUT;
        let lifecycle = self.request_cutover_drain(reason, deadline).await?;
        if !lifecycle.lock().await.begin_cutover_drain(deadline) {
            tracing::warn!(
                reason,
                "split drain request expired or instance no longer serving"
            );
            return None;
        }
        let started = Instant::now();
        let graceful = wait_for_cutover(&lifecycle, deadline).await;
        tracing::info!(
            model_ref = self.model_ref,
            reason,
            drain_ms = started.elapsed().as_millis() as u64,
            graceful,
            "finished waiting for planned split cutover"
        );
        graceful.then_some((lifecycle, deadline))
    }
}

/// A voluntary cutover never cancels active work. An explicit unload may
/// take over the drain while we wait, even with the same or a later deadline.
async fn wait_for_cutover(lifecycle: &DrainAckLifecycle, deadline: Instant) -> bool {
    let result = tokio::time::timeout_at(
        deadline.into(),
        DrainCoordinator::default().wait_for_unload_ready(lifecycle),
    )
    .await;
    let mut record = lifecycle.lock().await;
    if matches!(result, Ok(DrainResult::Graceful))
        && Instant::now() < deadline
        && record.owns_cutover_drain(deadline)
    {
        return true;
    }
    record.cancel_cutover_drain(deadline);
    false
}

async fn unconfirmed_stages<F>(
    active: &SplitTopologyGeneration,
    mut probe: impl FnMut(iroh::EndpointId, skippy::StageStatusFilter) -> F,
) -> Vec<iroh::EndpointId>
where
    F: Future<Output = Option<skippy::StageStatusSnapshot>> + Send,
{
    let mut missing = Vec::new();
    for stage in active.stages.iter().skip(1) {
        let filter = skippy::StageStatusFilter {
            topology_id: Some(active.topology_id.clone()),
            run_id: Some(active.run_id.clone()),
            stage_id: Some(stage.stage_id.clone()),
        };
        let confirmed = probe(stage.node_id, filter).await.is_some_and(|status| {
            status.state == skippy::StageRuntimeState::Ready
                && status.topology_id == active.topology_id
                && status.run_id == active.run_id
                && status.coordinator_term == active.coordinator_term
                && status.coordinator_id == Some(active.stages[0].node_id)
                && status.shutdown_generation == active.generation
                && status.stage_id == stage.stage_id
                && status.stage_index == stage.stage_index
                && status.layer_start == stage.layer_start
                && status.layer_end == stage.layer_end
        });
        if !confirmed {
            missing.push(stage.node_id);
        }
    }
    missing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::instance_lifecycle::{
        InstanceLifecycleRecord, InstanceLifecycleState, InstanceRequestGuard,
    };
    use crate::runtime::local_split::test_support::{
        stage, stage_load_request, test_stage_status_from_load,
    };

    fn serving() -> DrainAckLifecycle {
        std::sync::Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
            InstanceLifecycleState::Serving,
            32,
        )))
    }

    #[tokio::test]
    async fn an_expired_or_duplicate_drain_cannot_take_over_the_serving_lifecycle() {
        let lifecycle = serving();
        assert!(!lifecycle.lock().await.begin_cutover_drain(Instant::now()));
        assert_eq!(
            lifecycle.lock().await.state(),
            InstanceLifecycleState::Serving
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        assert!(lifecycle.lock().await.begin_cutover_drain(deadline));
        assert!(!lifecycle.lock().await.begin_cutover_drain(deadline));
        assert!(wait_for_cutover(&lifecycle, deadline).await);
        assert_eq!(
            lifecycle.lock().await.state(),
            InstanceLifecycleState::Draining
        );
    }

    #[tokio::test]
    async fn a_long_request_survives_an_expired_planned_cutover() {
        let lifecycle = serving();
        let guard = InstanceRequestGuard::new(lifecycle.lock().await.in_flight_tracker());
        let deadline = {
            let mut record = lifecycle.lock().await;
            let deadline = Instant::now() + Duration::from_millis(50);
            assert!(record.begin_cutover_drain(deadline));
            assert!(!record.is_accepting_work());
            deadline
        };
        assert!(!wait_for_cutover(&lifecycle, deadline).await);
        let mut record = lifecycle.lock().await;
        assert!(record.is_accepting_work());
        assert_eq!(record.in_flight_count(), 1);
        drop(guard);
        assert_eq!(record.in_flight_count(), 0);
        assert!(record.begin_cutover_drain(Instant::now() + Duration::from_secs(5)));
    }

    #[tokio::test]
    async fn an_explicit_unload_owns_the_drain_even_at_the_same_deadline() {
        let lifecycle = serving();
        let deadline = Instant::now() + Duration::from_secs(5);
        {
            let mut record = lifecycle.lock().await;
            assert!(record.begin_cutover_drain(deadline));
            record.mark_draining(deadline).unwrap();
        }
        assert!(!wait_for_cutover(&lifecycle, deadline).await);
        lifecycle.lock().await.transition_to_unloading().unwrap();
        assert!(!wait_for_cutover(&lifecycle, deadline).await);
        assert_eq!(
            lifecycle.lock().await.state(),
            InstanceLifecycleState::Unloading
        );
    }

    #[tokio::test]
    async fn a_manual_unload_during_loading_cannot_be_rearmed_by_the_candidate() {
        use crate::runtime::startup_handles::rearm_lifecycle_for_cutover;
        let deadline = Instant::now() + Duration::from_secs(5);
        for drain in [None, Some(deadline)] {
            let lifecycle = serving();
            if let Some(deadline) = drain {
                assert!(lifecycle.lock().await.begin_cutover_drain(deadline));
                assert!(wait_for_cutover(&lifecycle, deadline).await);
            }
            lifecycle.lock().await.mark_draining(deadline).unwrap();
            assert!(
                rearm_lifecycle_for_cutover(&lifecycle, drain)
                    .await
                    .is_none()
            );
            lifecycle.lock().await.transition_to_unloading().unwrap();
            assert!(
                rearm_lifecycle_for_cutover(&lifecycle, drain)
                    .await
                    .is_none()
            );
            assert_eq!(
                lifecycle.lock().await.state(),
                InstanceLifecycleState::Unloading
            );
        }
        let lifecycle = serving();
        assert!(lifecycle.lock().await.begin_cutover_drain(deadline));
        assert!(
            rearm_lifecycle_for_cutover(&lifecycle, None)
                .await
                .is_none()
        );
        let mut installing = rearm_lifecycle_for_cutover(&lifecycle, Some(deadline))
            .await
            .unwrap();
        assert!(lifecycle.try_lock().is_err());
        installing
            .transition_to(InstanceLifecycleState::Serving)
            .unwrap();
        drop(installing);
        lifecycle.lock().await.mark_draining(deadline).unwrap();
        assert_eq!(
            lifecycle.lock().await.state(),
            InstanceLifecycleState::Draining
        );
    }

    async fn overlap_fixture() -> (
        SplitTopologyCoordinator,
        SplitTopologyGeneration,
        tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>,
    ) {
        use super::super::{SplitParticipant, SplitTopologyResourceInputs};
        use crate::runtime::local_split::test_support::{local_stage, make_id, package};
        let gb = 1_000_000_000;
        let mut node =
            crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Host { http_port: 9337 })
                .await
                .unwrap();
        node.vram_bytes = 12 * gb;
        let owner = node.id();
        let generation = |index, peer, end| {
            SplitTopologyGeneration::new(
                format!("topology-{index}"),
                format!("run-{index}"),
                index,
                vec![
                    SplitParticipant::new(owner, 12 * gb, None),
                    SplitParticipant::new(peer, 12 * gb, None),
                ],
                vec![local_stage(owner, 0, 0, end), local_stage(peer, 1, end, 16)],
            )
        };
        let (event_tx, events) = tokio::sync::mpsc::channel(1);
        let coordinator = SplitTopologyCoordinator {
            device_tail: Default::default(),
            node,
            mesh_config: Default::default(),
            model_name: "model".into(),
            model_path: Default::default(),
            model_ref: "model".into(),
            config_model_id: None,
            runtime_profile: String::new(),
            package: skippy::SkippyPackageIdentity {
                source_model_bytes: 16 * gb,
                ..package(16)
            },
            compact_meta: Default::default(),
            active: generation(1, make_id(2), 8),
            projector_path: None,
            ctx_size: 2048,
            topology_resources: SplitTopologyResourceInputs {
                native_context_length: 2048,
                kv_bytes_per_token: 0,
                kv_bytes_per_token_by_layer: Vec::new(),
                recurrent_bytes_per_sequence_by_layer: Vec::new(),
                ctx_size_override: Some(2048),
                parallel_override: Some(1),
                placement: Default::default(),
                final_stage_reserve_bytes: 0,
                final_stage_kv_bytes_per_token: 0,
                pairwise_rtt: None,
            },
            cache_type_k_override: None,
            cache_type_v_override: None,
            n_batch_override: None,
            n_ubatch_override: None,
            flash_attention_override: skippy_protocol::FlashAttentionType::Auto,
            openai_guardrail_policy: crate::runtime::local::openai_guardrail_policy_handle(
                skippy_inference_api::GuardrailMode::Disabled,
            ),
            local: Default::default(),
            pinned_gpu: None,
            device_override: None,
            slots: 1,
            skippy_telemetry: skippy::SkippyTelemetryOptions::off(),
            survey_telemetry: crate::runtime::survey::SurveyTelemetry::disabled(),
            event_tx,
            stage_loss_first_seen: None,
            previously_unavailable_stage_nodes: vec![],
            topology_locked: false,
            local_source_required: false,
            health_interval: Duration::from_secs(1),
            input_lookup_bytes: 0,
            auto_balance: None,
        };
        (coordinator, generation(2, make_id(3), 9), events)
    }

    #[tokio::test]
    async fn overlapping_loads_keep_a_healthy_run_but_withdraw_after_loss() {
        use super::super::SplitCoordinatorAck;
        use crate::runtime::local_split::test_support::make_id;
        let (mut coordinator, candidate, mut events) = overlap_fixture().await;
        assert!(
            !coordinator
                .replace_healthy_generation("healthy", candidate.clone())
                .await
        );
        assert!(events.try_recv().is_err());
        let error = coordinator
            .load_and_publish_candidate("lost", candidate.clone(), None)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("overlapping stage zero"));
        let missing = [make_id(2)];
        let (keep_running, ()) = tokio::join!(
            coordinator.handle_replacement_split_loss("lost", &candidate, &missing, &missing),
            async {
                let Ok(Some(SplitCoordinatorEvent::Withdraw(event))) =
                    tokio::time::timeout(Duration::from_secs(2), events.recv()).await
                else {
                    panic!("lost worker must withdraw before loading the oversized replacement");
                };
                assert_eq!(event.run_id, "run-1");
                assert!(event.ack.send(SplitCoordinatorAck::Accepted).is_ok());
            }
        );
        assert!(!keep_running);
    }

    #[tokio::test]
    async fn partial_cutover_cannot_reopen_the_old_generation() {
        let mut load = stage_load_request(skippy_protocol::LoadMode::RuntimeSlice);
        let stages = vec![stage(1, 0, 0, 18), stage(2, 1, 18, 36), stage(3, 2, 36, 39)];
        load.coordinator_id = Some(stages[0].node_id);
        let active = SplitTopologyGeneration::new(
            load.topology_id.clone(),
            load.run_id.clone(),
            1,
            vec![],
            stages,
        );
        load.coordinator_term = active.coordinator_term;
        let first = test_stage_status_from_load(&load, skippy::StageRuntimeState::Ready);
        let last = &active.stages[2];
        load.stage_id = last.stage_id.clone();
        load.stage_index = last.stage_index;
        load.layer_start = last.layer_start;
        load.layer_end = last.layer_end;
        let ready = test_stage_status_from_load(&load, skippy::StageRuntimeState::Ready);
        let mut replaced = ready.clone();
        replaced.coordinator_term += 1;
        let mut stopped = ready.clone();
        stopped.state = skippy::StageRuntimeState::Stopped;
        for (reply, complete) in [
            (Some(ready), true),
            (None, false),
            (Some(replaced), false),
            (Some(stopped), false),
        ] {
            let missing = unconfirmed_stages(&active, |peer, filter| {
                assert_eq!(filter.run_id.as_deref(), Some(active.run_id.as_str()));
                std::future::ready(if peer == last.node_id {
                    reply.clone()
                } else {
                    Some(first.clone())
                })
            })
            .await;
            assert_eq!(missing, if complete { vec![] } else { vec![last.node_id] });
        }
    }
}
