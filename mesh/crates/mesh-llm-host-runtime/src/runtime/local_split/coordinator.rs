mod cutover;
mod return_to_split;

use super::activation_codec::SplitActivationCodec;
use super::loading::{configured_split_activation_codec, stage_health_ticks};
use super::recovery::{
    SplitLossRecoveryDecision, SplitWithdrawGraceAction,
    split_active_stage_nodes_pending_eligibility, split_add_stage_nodes, split_connected_node_ids,
    split_locked_loss_recovery_decision, split_loss_recovery_decision,
    split_missing_active_stage_nodes, split_participants_meet_minimum,
    split_refused_active_stage_nodes, split_stages_meet_minimum,
    split_unavailable_active_stage_nodes, split_withdraw_grace_action,
};
use super::{
    LocalStageResources, OpenAiGuardrailPolicyHandle, RuntimeSliceStagePlan,
    SPLIT_PARTICIPANT_STABLE_FOR, SplitCoordinatorAck, SplitCoordinatorEvent,
    SplitCoordinatorLocalFallbackEvent, SplitCoordinatorReplaceEvent,
    SplitCoordinatorWithdrawEvent, SplitGenerationLoadSpec, SplitParticipant,
    SplitParticipantExclusion, SplitTopologyResourceInputs, canonical_split_coordinator,
    collect_split_participants, load_split_runtime_generation, model_fits_runtime_capacity,
    now_unix_nanos, plan_runtime_slice_topology_with_resources,
    split_coordinator_lease_until_unix_ms, split_participant_exclusion_labels,
    split_participant_labels, split_participants_for_stages, split_stage_plan_labels,
};
use crate::inference::{election, skippy};
use crate::mesh;
use crate::plugin;
use crate::runtime::local_package::{
    SPLIT_DEFAULT_MIN_PARTICIPANTS, SplitParticipantExclusionReason, SplitParticipantSnapshot,
    split_node_labels,
};
use crate::runtime::survey;
use anyhow::Result;
use skippy_coordinator::topology::PairwiseRtt;
use skippy_protocol::FlashAttentionType;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;

/// Grace period before withdrawing a split whose only remaining recovery path is
/// full teardown. Holding the topology through transient peer loss avoids
/// forcing a manual restart while still withdrawing a genuinely dead split.
const SPLIT_STAGE_LOSS_WITHDRAW_GRACE: Duration = Duration::from_secs(75);

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitTopologyGeneration {
    pub(super) topology_id: String,
    pub(super) run_id: String,
    pub(super) generation: u64,
    pub(super) coordinator_term: u64,
    pub(super) lease_until_unix_ms: u64,
    pub(super) participants: Vec<SplitParticipant>,
    pub(super) stages: Vec<RuntimeSliceStagePlan>,
    speed_aware: bool,
    pub(super) admissions: BTreeMap<String, skippy_protocol::StageAdmissionDescriptor>,
    pub(super) activation_codec: skippy_protocol::StageActivationCodec,
    pub(super) activation_codec_policy: skippy_protocol::StageActivationCodecPolicy,
}

impl SplitTopologyGeneration {
    pub(super) fn new(
        topology_id: String,
        run_id: String,
        generation: u64,
        participants: Vec<SplitParticipant>,
        stages: Vec<RuntimeSliceStagePlan>,
    ) -> Self {
        Self {
            topology_id,
            run_id,
            generation,
            coordinator_term: now_unix_nanos().max(1) as u64,
            lease_until_unix_ms: split_coordinator_lease_until_unix_ms(),
            participants,
            stages,
            speed_aware: false,
            admissions: BTreeMap::new(),
            activation_codec: SplitActivationCodec::DEFAULT.codec,
            activation_codec_policy: SplitActivationCodec::DEFAULT.policy,
        }
    }

    // The generation keeps only selected participants. Their rates alone
    // cannot tell us whether placement had complete pool measurements.
    pub(super) fn with_speed_placement(mut self, speed_aware: bool) -> Self {
        self.speed_aware = speed_aware;
        self
    }

    /// Run this generation with `choice` on every hop. The codec rides each
    /// stage's load request and the topology hash, so all stages of one
    /// generation use the coordinator's choice. Every stage-generation-19
    /// peer decodes every codec, so no choice needs a capability check.
    pub(super) fn with_activation_codec(mut self, choice: SplitActivationCodec) -> Self {
        self.activation_codec = choice.codec;
        self.activation_codec_policy = choice.policy;
        self
    }

    pub(super) fn with_admissions(
        mut self,
        admissions: Vec<skippy_protocol::StageAdmissionDescriptor>,
    ) -> Result<Self> {
        anyhow::ensure!(
            admissions.len() == self.stages.len(),
            "stage admission count differs from topology stage count"
        );
        for (stage, admission) in self.stages.iter().zip(admissions) {
            anyhow::ensure!(
                admission.layer_start == stage.layer_start
                    && admission.layer_end == stage.layer_end,
                "stage {} admission range differs from its topology placement",
                stage.stage_id
            );
            let proto: skippy_protocol::proto::stage::StageAdmissionDescriptor =
                admission.clone().into();
            skippy_protocol::validate_stage_admission_descriptor(&proto)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            anyhow::ensure!(
                self.admissions
                    .insert(stage.stage_id.clone(), admission)
                    .is_none(),
                "topology contains duplicate stage id {}",
                stage.stage_id
            );
        }
        Ok(self)
    }
}

/// A replan candidate whose stage placement is planned but whose native stage
/// admissions are not realized yet.
///
/// Planning a placement is arithmetic over the participant snapshot.
/// Realizing its admissions opens the model and runs the native stage planner
/// for every stage and graph profile, which takes seconds and stalls the
/// decode in flight on this node. The periodic tick therefore decides on
/// planned candidates and realizes one only when it is about to be loaded or
/// offered as the replacement for a lost stage.
pub(super) struct PlannedReplanCandidate {
    pub(super) generation: SplitTopologyGeneration,
    planned: super::PlannedRuntimeSliceTopology,
}

pub(super) struct SplitTopologyCoordinator {
    pub(super) device_tail: super::DeviceTail,
    pub(super) node: mesh::Node,
    pub(super) mesh_config: plugin::MeshConfig,
    pub(super) model_name: String,
    pub(super) model_path: PathBuf,
    pub(super) model_ref: String,
    pub(super) config_model_id: Option<String>,
    pub(super) runtime_profile: String,
    pub(super) package: skippy::SkippyPackageIdentity,
    pub(super) compact_meta: crate::models::gguf::GgufCompactMeta,
    pub(super) active: SplitTopologyGeneration,
    pub(super) projector_path: Option<String>,
    pub(super) ctx_size: u32,
    pub(super) topology_resources: SplitTopologyResourceInputs,
    pub(super) cache_type_k_override: Option<String>,
    pub(super) cache_type_v_override: Option<String>,
    pub(super) n_batch_override: Option<u32>,
    pub(super) n_ubatch_override: Option<u32>,
    pub(super) flash_attention_override: FlashAttentionType,
    pub(super) openai_guardrail_policy: OpenAiGuardrailPolicyHandle,
    pub(super) local: LocalStageResources,
    pub(super) pinned_gpu: Option<crate::runtime::StartupPinnedGpuTarget>,
    pub(super) device_override: Option<String>,
    pub(super) slots: usize,
    pub(super) skippy_telemetry: skippy::SkippyTelemetryOptions,
    pub(super) survey_telemetry: survey::SurveyTelemetry,
    pub(super) event_tx: tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    /// First observation of a withdraw-only stage loss. Cleared whenever the
    /// split is healthy or has a viable replacement or fallback path.
    pub(super) stage_loss_first_seen: Option<Instant>,
    /// The `unavailable_stage_nodes` set observed on the previous
    /// `evaluate_replan` tick (runtime-events flap/recovery classification
    /// only, `topology_events::classify_connection_changes`; carries no
    /// routing/election authority of its own).
    pub(super) previously_unavailable_stage_nodes: Vec<iroh::EndpointId>,
    /// A locked topology may be withdrawn after stage loss, but never replaced
    /// or collapsed to a local fallback.
    pub(super) topology_locked: bool,
    pub(super) local_source_required: bool,
    pub(super) health_interval: Duration,
    /// Cached once for this package, shared across all cuts and sampling windows.
    pub(super) input_lookup_bytes: u64,
    /// `--auto-balance` closed-loop rebalancing; `None` when off or the
    /// topology is locked.
    pub(super) auto_balance: Option<super::auto_balance::AutoBalanceController>,
    /// Set once a stage loss made this node serve the whole model locally.
    /// The coordinator then only watches for enough eligible peers to plan a
    /// split again, and asks the runtime loop to relaunch it. Never set with a
    /// locked topology, which is withdrawn instead.
    pub(super) fallen_back: bool,
    /// When the next return may be tried, shared with the coordinators of the
    /// splits before and after this one.
    pub(super) return_retry: super::ReturnRetryGate,
    pub(super) split_started_at: tokio::time::Instant,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SplitReplanDecision {
    Keep,
    Candidate,
}

/// The coordinator `members` elect, by the startup election's rule, when it is
/// not `local`.
pub(super) fn split_elects_another(
    local: iroh::EndpointId,
    members: &[SplitParticipant],
) -> Option<iroh::EndpointId> {
    canonical_split_coordinator(members).filter(|elected| *elected != local)
}

/// Whether every stage of `planned` that is not on `local` stays within layers
/// its node ran in `ran`. A peer lists the layers it would still have to
/// download as available, and a relaunch would wait for that download with no
/// model serving. The local node holds every layer: it serves the whole model.
pub(super) fn split_peers_keep_their_layers(
    ran: &[RuntimeSliceStagePlan],
    planned: &[RuntimeSliceStagePlan],
    local: iroh::EndpointId,
) -> bool {
    planned.iter().all(|stage| {
        stage.node_id == local
            || ran.iter().any(|before| {
                before.node_id == stage.node_id
                    && before.layer_start <= stage.layer_start
                    && stage.layer_end <= before.layer_end
            })
    })
}

/// The nodes a relaunch elects among. When every node must hold the model, the
/// start verifies each copy before it elects, so a peer whose copy differs
/// cannot win; counting it would hold the return back for as long as it stays.
/// A peer the inventory could not reach may still answer the start, and counts.
pub(super) fn relaunch_electorate(
    mut membership: Vec<SplitParticipant>,
    excluded: &[SplitParticipantExclusion],
    local_source_required: bool,
) -> Vec<SplitParticipant> {
    if local_source_required {
        membership.retain(|member| {
            !excluded.iter().any(|exclusion| {
                exclusion.node_id == member.node_id
                    && matches!(
                        exclusion.reason,
                        SplitParticipantExclusionReason::PackageManifestMismatch
                            | SplitParticipantExclusionReason::UnverifiedLocalSource
                    )
            })
        });
    }
    membership
}

pub(super) fn spawn_split_topology_coordinator(
    coordinator: SplitTopologyCoordinator,
) -> tokio::task::JoinHandle<()> {
    let node = coordinator.node.clone();
    tokio::spawn(async move {
        // Beside the loop, which waits up to 30 s for a peer's inventory.
        tokio::select! {
            () = Box::pin(coordinator.run()) => {}
            () = node.watch_stage_peers() => {}
        }
    })
}

/// A forced unload can drop the startup task without awaiting the coordinator.
/// Dropping its receiver must cancel even an in-progress candidate load.
pub(super) async fn run_until_runtime_stops(
    events: tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
    run: impl Future<Output = ()>,
) {
    tokio::select! {
        biased;
        _ = events.closed() => {}
        _ = run => {}
    }
}

impl SplitTopologyCoordinator {
    async fn run(self) {
        run_until_runtime_stops(self.event_tx.clone(), self.run_loop()).await;
    }

    async fn run_loop(mut self) {
        let mut peer_rx = self.node.peer_change_rx.clone();
        let mut health_tick = stage_health_ticks(self.health_interval);
        health_tick.tick().await;
        tracing::info!(
            model_ref = self.model_ref,
            topology_id = self.active.topology_id,
            generation = self.active.generation,
            stages = ?split_stage_plan_labels(&self.active.stages),
            participants = ?split_participant_labels(&self.active.participants),
            "split topology coordinator active"
        );

        loop {
            tokio::select! {
                changed = peer_rx.changed() => {
                    if !self.handle_peer_change(&mut peer_rx, changed).await {
                        break;
                    }
                }
                _ = health_tick.tick() => {
                    let Some(observed) = self.evaluate_replan("periodic_check").await else {
                        break;
                    };
                    if !self.fallen_back {
                        self.evaluate_auto_balance(&observed).await;
                    }
                }
            }
        }
    }

    async fn handle_peer_change<T>(
        &mut self,
        peer_rx: &mut tokio::sync::watch::Receiver<T>,
        changed: Result<(), tokio::sync::watch::error::RecvError>,
    ) -> bool {
        if changed.is_err() {
            tracing::debug!(
                model_ref = self.model_ref,
                "split topology coordinator peer watch closed"
            );
            return false;
        }
        tokio::time::sleep(SPLIT_PARTICIPANT_STABLE_FOR).await;
        drain_split_peer_changes(peer_rx);
        self.evaluate_replan("membership_changed").await.is_some()
    }

    /// Withdraw the active generation when a newer coordinator has claimed
    /// this model and may have placed a stage here; serving on would hold
    /// both topologies' weights on this node.
    async fn withdraw_if_superseded(&mut self, reason: &'static str) -> Option<bool> {
        let rejection = super::loading::split_coordinator_superseded(
            &self.node,
            &self.model_ref,
            &self.package,
            &self.active,
        )
        .await?;
        tracing::warn!(
            model_ref = self.model_ref,
            reason,
            topology_id = self.active.topology_id,
            generation = self.active.generation,
            rejection,
            "split coordinator lease superseded by a newer coordinator; withdrawing active generation"
        );
        Some(
            self.publish_withdrawal("coordinator_superseded", Vec::new())
                .await,
        )
    }

    async fn replan_participants(&self) -> SplitParticipantSnapshot {
        let mut snapshot = collect_split_participants(
            &self.node,
            &self.model_name,
            &self.model_ref,
            &self.runtime_profile,
            &self.package,
            self.local,
            self.local_source_required,
        )
        .await;
        self.device_tail
            .apply(&self.package, &mut snapshot.participants)
            .await;
        snapshot
    }

    /// Return only this round's observations, or `None` to stop the coordinator.
    async fn evaluate_replan(
        &mut self,
        reason: &'static str,
    ) -> Option<Vec<mesh::StageRuntimeStatus>> {
        if self.fallen_back {
            return self.evaluate_return_to_split(reason).await.then(Vec::new);
        }
        if let Some(should_continue) = self.withdraw_if_superseded(reason).await {
            return should_continue.then(Vec::new);
        }
        let snapshot = self.replan_participants().await;
        let connected_node_ids = split_connected_node_ids(&self.node).await;
        let refresh = self
            .node
            .refresh_stage_runtime_snapshot(Duration::from_secs(2))
            .await;
        let (missing_stage_nodes, unavailable_stage_nodes) = self
            .active_stage_loss(&connected_node_ids, &refresh.failed)
            .await;
        let stage_loss = !missing_stage_nodes.is_empty() || !unavailable_stage_nodes.is_empty();
        let candidate = self.eligible_replan_candidate(
            reason,
            &snapshot,
            stage_loss,
            &connected_node_ids,
            &unavailable_stage_nodes,
        );
        let (candidate, loss_candidate) = self
            .split_candidate_on_stage_loss(reason, candidate, stage_loss)
            .await;
        if let Some(should_continue) = self
            .handle_loss_recovery(
                reason,
                &connected_node_ids,
                &missing_stage_nodes,
                &unavailable_stage_nodes,
                loss_candidate.as_ref(),
            )
            .await
        {
            return should_continue.then(Vec::new);
        }

        if self.topology_locked {
            return Some(Vec::new());
        }
        self.apply_replan_candidate(reason, snapshot.participants.len(), candidate)
            .await
            .then_some(refresh.observed)
    }

    /// The active stage nodes that are off the mesh, and those unavailable:
    /// off the mesh, with a failed or stopped stage, or refusing status queries
    /// for their active stage.
    async fn active_stage_loss(
        &self,
        connected_node_ids: &[iroh::EndpointId],
        failed_stage_statuses: &[mesh::StageRuntimeStatus],
    ) -> (Vec<iroh::EndpointId>, Vec<iroh::EndpointId>) {
        let missing_stage_nodes =
            split_missing_active_stage_nodes(&self.active, connected_node_ids);
        let runtime_statuses = self.node.stage_runtime_statuses().await;
        let mut unavailable_stage_nodes = split_unavailable_active_stage_nodes(
            &self.active,
            connected_node_ids,
            &runtime_statuses,
        );
        let refused_stage_nodes =
            split_refused_active_stage_nodes(&self.active, failed_stage_statuses);
        for node_id in &refused_stage_nodes {
            if connected_node_ids.contains(node_id) {
                tracing::warn!(
                    model_ref = self.model_ref,
                    topology_id = self.active.topology_id,
                    generation = self.active.generation,
                    node = %node_id.fmt_short(),
                    "split stage peer refused status query for its active stage; counting it unavailable"
                );
            }
        }
        split_add_stage_nodes(&mut unavailable_stage_nodes, &refused_stage_nodes);
        (missing_stage_nodes, unavailable_stage_nodes)
    }

    /// Loss recovery may offer the candidate as a replacement split, so on a
    /// stage loss it is realized first and moves to the second slot; a
    /// candidate whose admissions fail is no candidate. Without a loss the
    /// replan decision needs only the placement, so it stays planned.
    async fn split_candidate_on_stage_loss(
        &self,
        reason: &'static str,
        candidate: Option<PlannedReplanCandidate>,
        stage_loss: bool,
    ) -> (
        Option<PlannedReplanCandidate>,
        Option<SplitTopologyGeneration>,
    ) {
        match candidate {
            Some(candidate) if stage_loss => {
                (None, self.realize_replan_candidate(reason, candidate).await)
            }
            candidate => (candidate, None),
        }
    }

    fn eligible_replan_candidate(
        &self,
        reason: &'static str,
        snapshot: &SplitParticipantSnapshot,
        stage_loss: bool,
        connected_node_ids: &[iroh::EndpointId],
        unavailable_stage_nodes: &[iroh::EndpointId],
    ) -> Option<PlannedReplanCandidate> {
        if self.topology_locked
            || !split_replan_needed(self.active.speed_aware, stage_loss, &snapshot.participants)
        {
            return None;
        }
        let pending = split_active_stage_nodes_pending_eligibility(
            &self.active,
            connected_node_ids,
            &snapshot.participants,
            unavailable_stage_nodes,
        );
        if !pending.is_empty() {
            tracing::debug!(
                model_ref = self.model_ref,
                reason,
                stage_nodes = ?split_node_labels(&pending),
                "split topology replan deferred while active stage peer eligibility settles"
            );
            return None;
        }
        self.replan_candidate(reason, snapshot, unavailable_stage_nodes)
    }

    fn replan_candidate(
        &self,
        reason: &'static str,
        snapshot: &SplitParticipantSnapshot,
        unavailable_stage_nodes: &[iroh::EndpointId],
    ) -> Option<PlannedReplanCandidate> {
        let planned_participants =
            split_recovery_candidate_participants(&snapshot.participants, unavailable_stage_nodes);
        if !split_participants_meet_minimum(&planned_participants) {
            log_split_replan_quorum_not_met(
                &self.model_ref,
                reason,
                &snapshot.participants,
                &snapshot.excluded,
            );
            return None;
        }
        if let Some(elected) = split_replan_yields_to(
            &planned_participants,
            self.node.id(),
            !unavailable_stage_nodes.is_empty(),
        ) {
            tracing::info!(
                model_ref = self.model_ref,
                reason,
                elected = %elected.fmt_short(),
                "split topology replan skipped; another node is now elected coordinator"
            );
            return None;
        }
        self.try_build_local_replan_candidate(reason, &planned_participants, snapshot)
    }

    fn try_build_local_replan_candidate(
        &self,
        reason: &'static str,
        planned_participants: &[SplitParticipant],
        snapshot: &SplitParticipantSnapshot,
    ) -> Option<PlannedReplanCandidate> {
        let excluded = snapshot.excluded.as_slice();
        match self.plan_replan_candidate(planned_participants, &snapshot.pairwise_rtt) {
            Ok(candidate) => Some(candidate),
            Err(err) => {
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    error = %err,
                    participants = ?split_participant_labels(planned_participants),
                    excluded = ?split_participant_exclusion_labels(excluded),
                    "split topology replan candidate failed"
                );
                None
            }
        }
    }

    async fn handle_loss_recovery(
        &mut self,
        reason: &'static str,
        connected_node_ids: &[iroh::EndpointId],
        missing_stage_nodes: &[iroh::EndpointId],
        unavailable_stage_nodes: &[iroh::EndpointId],
        candidate: Option<&SplitTopologyGeneration>,
    ) -> Option<bool> {
        // Computed unconditionally (cheap VRAM-vs-model-size arithmetic, no
        // I/O): the local-fallback-capacity boolean is the existing
        // §8.14 `resource_pressure_changed` input regardless of whether the
        // locked/unlocked branch below happens to consume it for a
        // decision this tick.
        let local_capacity_available = self.local_model_fits();
        let decision = if self.topology_locked {
            split_locked_loss_recovery_decision(
                &self.active,
                connected_node_ids,
                unavailable_stage_nodes,
            )
        } else {
            split_loss_recovery_decision(
                &self.active,
                connected_node_ids,
                unavailable_stage_nodes,
                candidate,
                local_capacity_available,
            )
        };
        if !matches!(decision, SplitLossRecoveryDecision::Withdraw) {
            self.stage_loss_first_seen = None;
        }
        super::topology_events::report_recovery_decision(
            &self.active.topology_id,
            matches!(decision, SplitLossRecoveryDecision::NoActiveStageLoss),
            matches!(decision, SplitLossRecoveryDecision::Withdraw),
            &self.previously_unavailable_stage_nodes,
            unavailable_stage_nodes,
            local_capacity_available,
        );
        self.previously_unavailable_stage_nodes = unavailable_stage_nodes.to_vec();
        match decision {
            SplitLossRecoveryDecision::NoActiveStageLoss => None,
            SplitLossRecoveryDecision::ReplacementSplit => {
                let candidate = candidate.expect("replacement split decision requires a candidate");
                Some(
                    self.handle_replacement_split_loss(
                        reason,
                        candidate,
                        missing_stage_nodes,
                        unavailable_stage_nodes,
                    )
                    .await,
                )
            }
            SplitLossRecoveryDecision::LocalFallback => Some(
                self.handle_local_fallback_loss(
                    reason,
                    missing_stage_nodes,
                    unavailable_stage_nodes,
                )
                .await,
            ),
            SplitLossRecoveryDecision::Withdraw => {
                let now = Instant::now();
                if self.stage_loss_first_seen.is_none() {
                    self.stage_loss_first_seen = Some(now);
                }
                match split_withdraw_grace_action(
                    self.stage_loss_first_seen,
                    now,
                    SPLIT_STAGE_LOSS_WITHDRAW_GRACE,
                ) {
                    SplitWithdrawGraceAction::Defer => {
                        tracing::warn!(
                            model_ref = self.model_ref,
                            reason,
                            topology_id = self.active.topology_id,
                            generation = self.active.generation,
                            missing_stage_nodes = ?split_node_labels(missing_stage_nodes),
                            unavailable_stage_nodes = ?split_node_labels(unavailable_stage_nodes),
                            grace_secs = SPLIT_STAGE_LOSS_WITHDRAW_GRACE.as_secs(),
                            "split topology lost an active stage peer; holding topology through grace period before withdrawing"
                        );
                        Some(true)
                    }
                    SplitWithdrawGraceAction::Withdraw => {
                        self.stage_loss_first_seen = None;
                        Some(
                            self.handle_withdraw_loss(
                                reason,
                                missing_stage_nodes,
                                unavailable_stage_nodes,
                            )
                            .await,
                        )
                    }
                }
            }
        }
    }

    async fn handle_replacement_split_loss(
        &mut self,
        reason: &'static str,
        candidate: &SplitTopologyGeneration,
        missing_stage_nodes: &[iroh::EndpointId],
        unavailable_stage_nodes: &[iroh::EndpointId],
    ) -> bool {
        tracing::info!(
            model_ref = self.model_ref,
            reason,
            active_topology_id = self.active.topology_id,
            active_generation = self.active.generation,
            candidate_topology_id = candidate.topology_id,
            candidate_generation = candidate.generation,
            missing_stage_nodes = ?split_node_labels(missing_stage_nodes),
            unavailable_stage_nodes = ?split_node_labels(unavailable_stage_nodes),
            active_stages = ?split_stage_plan_labels(&self.active.stages),
            candidate_stages = ?split_stage_plan_labels(&candidate.stages),
            participants = ?split_participant_labels(&candidate.participants),
            "split topology lost an active stage peer; loading replacement split generation"
        );
        match self
            .load_and_publish_candidate(reason, candidate.clone(), None)
            .await
        {
            Ok(()) => true,
            Err(err) => {
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    error = %err,
                    "split topology replacement failed during load-and-cutover"
                );
                self.publish_loss_fallback(reason, unavailable_stage_nodes.to_vec())
                    .await
            }
        }
    }

    async fn handle_local_fallback_loss(
        &mut self,
        reason: &'static str,
        missing_stage_nodes: &[iroh::EndpointId],
        unavailable_stage_nodes: &[iroh::EndpointId],
    ) -> bool {
        tracing::warn!(
            model_ref = self.model_ref,
            reason,
            topology_id = self.active.topology_id,
            generation = self.active.generation,
            missing_stage_nodes = ?split_node_labels(missing_stage_nodes),
            unavailable_stage_nodes = ?split_node_labels(unavailable_stage_nodes),
            "split topology lost an active stage peer; requesting local runtime fallback"
        );
        self.publish_local_fallback(reason, unavailable_stage_nodes.to_vec())
            .await
    }

    async fn handle_withdraw_loss(
        &mut self,
        reason: &'static str,
        missing_stage_nodes: &[iroh::EndpointId],
        unavailable_stage_nodes: &[iroh::EndpointId],
    ) -> bool {
        tracing::warn!(
            model_ref = self.model_ref,
            reason,
            topology_id = self.active.topology_id,
            generation = self.active.generation,
            missing_stage_nodes = ?split_node_labels(missing_stage_nodes),
            unavailable_stage_nodes = ?split_node_labels(unavailable_stage_nodes),
            "split topology lost an active stage peer and no replacement path is available; withdrawing active generation"
        );
        self.publish_withdrawal(reason, unavailable_stage_nodes.to_vec())
            .await
    }

    async fn apply_replan_candidate(
        &mut self,
        reason: &'static str,
        participant_count: usize,
        candidate: Option<PlannedReplanCandidate>,
    ) -> bool {
        let Some(candidate) = split_candidate_for_replan(participant_count, candidate) else {
            return true;
        };

        let (replan_decision, replan_decision_reason) =
            split_replan_decision_with_reason(&self.active, &candidate.generation);
        match replan_decision {
            SplitReplanDecision::Keep => {
                self.log_replan_keep(reason, &candidate.generation, replan_decision_reason);
            }
            SplitReplanDecision::Candidate => {
                if let Some(candidate) = self.realize_replan_candidate(reason, candidate).await {
                    self.apply_selected_replan_candidate(reason, candidate, replan_decision_reason)
                        .await;
                }
            }
        }
        true
    }

    fn log_replan_keep(
        &self,
        reason: &'static str,
        candidate: &SplitTopologyGeneration,
        decision_reason: &'static str,
    ) {
        tracing::debug!(
            model_ref = self.model_ref,
            reason,
            decision_reason,
            active_generation = self.active.generation,
            active_stages = self.active.stages.len(),
            candidate_stages = candidate.stages.len(),
            active_participants = self.active.participants.len(),
            candidate_participants = candidate.participants.len(),
            "split topology replan skipped; candidate is not materially better"
        );
    }

    async fn apply_selected_replan_candidate(
        &mut self,
        reason: &'static str,
        candidate: SplitTopologyGeneration,
        decision_reason: &'static str,
    ) {
        tracing::info!(
            model_ref = self.model_ref,
            reason,
            decision_reason,
            active_topology_id = self.active.topology_id,
            active_generation = self.active.generation,
            candidate_topology_id = candidate.topology_id,
            candidate_generation = candidate.generation,
            active_stages = ?split_stage_plan_labels(&self.active.stages),
            candidate_stages = ?split_stage_plan_labels(&candidate.stages),
            participants = ?split_participant_labels(&candidate.participants),
            "split topology replan candidate accepted; loading candidate generation"
        );
        self.replace_healthy_generation(reason, candidate).await;
    }

    async fn publish_loss_fallback(
        &mut self,
        reason: &'static str,
        unavailable_stage_nodes: Vec<iroh::EndpointId>,
    ) -> bool {
        if self.local_model_fits() {
            return self
                .publish_local_fallback(reason, unavailable_stage_nodes.clone())
                .await;
        }
        self.publish_withdrawal(reason, unavailable_stage_nodes)
            .await
    }

    pub(super) async fn publish_local_fallback(
        &mut self,
        reason: &'static str,
        unavailable_stage_nodes: Vec<iroh::EndpointId>,
    ) -> bool {
        let held = self.split_started_at.elapsed();
        match self
            .request_local_fallback(reason, unavailable_stage_nodes)
            .await
        {
            Err(err) => {
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    error = %err,
                    "failed to publish split topology local fallback request"
                );
                true
            }
            // Keep running: the model now serves locally, and this coordinator
            // brings the split back once enough peers return.
            Ok(true) => {
                self.fallen_back = true;
                self.return_retry.record_loss(held);
                true
            }
            // The local load failed and the runtime loop ended with it.
            Ok(false) => false,
        }
    }

    async fn publish_withdrawal(
        &mut self,
        reason: &'static str,
        unavailable_stage_nodes: Vec<iroh::EndpointId>,
    ) -> bool {
        let topology_op =
            super::topology_events::TopologyWithdrawalOperation::begin(&self.active.topology_id);
        match self
            .withdraw_active_generation(reason, unavailable_stage_nodes)
            .await
        {
            Err(err) => {
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    error = %err,
                    "failed to publish split topology withdrawal"
                );
                true
            }
            _ => {
                topology_op.withdrawn();
                false
            }
        }
    }

    fn plan_replan_candidate(
        &self,
        planned_participants: &[SplitParticipant],
        pairwise_rtt: &PairwiseRtt,
    ) -> Result<PlannedReplanCandidate> {
        let generation = self.active.generation.saturating_add(1);
        let run_id = format!("mesh-split-{}-g{}", now_unix_nanos(), generation);
        let topology_id = format!("topology-{run_id}");
        let resources = SplitTopologyResourceInputs {
            ctx_size_override: Some(self.ctx_size),
            parallel_override: Some(self.slots),
            pairwise_rtt: Some(pairwise_rtt.clone()),
            ..self.topology_resources.clone()
        };
        // Stage zero stays local during recovery, even when a worker has
        // more memory or its path has not been measured yet.
        let planned = plan_runtime_slice_topology_with_resources(
            &topology_id,
            &self.model_ref,
            &self.package,
            planned_participants,
            &[],
            resources,
            self.node.id(),
        )?;
        let stages = planned.stages.clone();
        let participants = split_participants_for_stages(planned_participants, &stages);
        anyhow::ensure!(
            split_stages_meet_minimum(&stages),
            "split runtime needs at least two stage participants"
        );
        let generation =
            SplitTopologyGeneration::new(topology_id, run_id, generation, participants, stages)
                .with_speed_placement(planned.speed_aware)
                .with_activation_codec(configured_split_activation_codec(
                    &self.mesh_config,
                    self.config_model_id.as_deref(),
                ));
        Ok(PlannedReplanCandidate {
            generation,
            planned,
        })
    }

    /// Realize a planned candidate's native stage admissions off the async
    /// runtime. `None` when realization fails, as if no candidate was planned.
    async fn realize_replan_candidate(
        &self,
        reason: &'static str,
        candidate: PlannedReplanCandidate,
    ) -> Option<SplitTopologyGeneration> {
        let PlannedReplanCandidate {
            generation,
            planned,
        } = candidate;
        let model_path = self.model_path.clone();
        let model_ref = self.model_ref.clone();
        let package = self.package.clone();
        let runtime_profile = self.runtime_profile.clone();
        let realized = tokio::task::spawn_blocking(move || {
            super::realize_split_stage_admissions(
                &model_path,
                &model_ref,
                &package,
                &planned,
                &runtime_profile,
            )
        })
        .await
        .map_err(anyhow::Error::from)
        .and_then(|admissions| admissions)
        .and_then(|admissions| generation.with_admissions(admissions));
        match realized {
            Ok(candidate) => Some(candidate),
            Err(err) => {
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    error = %err,
                    "split topology replan candidate failed"
                );
                None
            }
        }
    }

    fn local_model_fits(&self) -> bool {
        let local_capacity = self.local.capacity(self.node.vram_bytes());
        // Use the package's source model bytes when available — layer-package
        // refs use `hf://` pseudo-paths that `total_model_bytes` cannot stat.
        let model_bytes = if self.package.source_model_bytes > 0 {
            self.package.source_model_bytes
        } else {
            election::total_model_bytes(&self.model_path)
        };
        model_fits_runtime_capacity(model_bytes, local_capacity)
    }

    async fn load_and_publish_candidate(
        &mut self,
        reason: &'static str,
        candidate: SplitTopologyGeneration,
        cutover_drain: Option<std::time::Instant>,
    ) -> Result<()> {
        // Voluntary changes already checked this before starting the drain.
        // Emergency replacements still overlap the previous local handle.
        if cutover_drain.is_none() {
            self.check_stage0_overlap(&candidate)?;
        }
        let loaded = load_split_runtime_generation(SplitGenerationLoadSpec {
            node: &self.node,
            mesh_config: &self.mesh_config,
            model_ref: &self.model_ref,
            config_model_id: self.config_model_id.as_deref(),
            runtime_profile: &self.runtime_profile,
            model_path: &self.model_path,
            package: &self.package,
            generation: &candidate,
            projector_path: self.projector_path.clone(),
            ctx_size: self.ctx_size,
            compact_meta: &self.compact_meta,
            capacity_budget_bytes: self.local.vram_override,
            cache_type_k_override: self.cache_type_k_override.as_deref(),
            cache_type_v_override: self.cache_type_v_override.as_deref(),
            n_batch_override: self.n_batch_override,
            n_ubatch_override: self.n_ubatch_override,
            flash_attention_override: self.flash_attention_override,
            openai_guardrail_policy: self.openai_guardrail_policy.clone(),
            pinned_gpu: self.pinned_gpu.as_ref(),
            device_override: self.device_override.as_deref(),
            slots: self.slots,
            skippy_telemetry: self.skippy_telemetry.clone(),
            survey_telemetry: self.survey_telemetry.clone(),
            serving_hooks_factory: None,
            local_source_required: self.local_source_required,
        })
        .await?;
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        let event = SplitCoordinatorEvent::Replace(Box::new(SplitCoordinatorReplaceEvent {
            reason,
            cutover_drain,
            generation: candidate.generation,
            loaded,
            ack: ack_tx,
        }));
        if let Err(err) = self.event_tx.send(event).await {
            let SplitCoordinatorEvent::Replace(event) = err.0 else {
                unreachable!("replace event send returned a non-replace event")
            };
            let event = *event;
            event.loaded.handle.shutdown().await;
            if let Some(cleanup) = event.loaded.cleanup {
                super::stop_split_generation_cleanup(cleanup, candidate.generation).await;
            }
            anyhow::bail!("publish split topology candidate to runtime loop: receiver closed");
        }
        match ack_rx.await {
            Ok(SplitCoordinatorAck::Failed | SplitCoordinatorAck::Declined) => {
                stop_split_generation(&self.node, &candidate, candidate.generation).await;
                anyhow::bail!("runtime loop ended before the split topology cutover");
            }
            Ok(SplitCoordinatorAck::Accepted) => {
                self.active = candidate;
                tracing::info!(
                    model_ref = self.model_ref,
                    topology_id = self.active.topology_id,
                    generation = self.active.generation,
                    stages = ?split_stage_plan_labels(&self.active.stages),
                    "split topology replan cutover complete"
                );
                Ok(())
            }
            Err(_) => {
                anyhow::bail!("runtime loop dropped split topology candidate ack");
            }
        }
    }

    async fn request_local_fallback(
        &mut self,
        reason: &'static str,
        unavailable_stage_nodes: Vec<iroh::EndpointId>,
    ) -> Result<bool> {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        let event = SplitCoordinatorEvent::LocalFallback(SplitCoordinatorLocalFallbackEvent {
            reason,
            generation: self.active.generation,
            topology_id: self.active.topology_id.clone(),
            run_id: self.active.run_id.clone(),
            unavailable_stage_nodes,
            ack: ack_tx,
        });
        if self.event_tx.send(event).await.is_err() {
            anyhow::bail!("publish split topology local fallback to runtime loop: receiver closed");
        }
        match ack_rx.await {
            Ok(SplitCoordinatorAck::Accepted) => Ok(true),
            Ok(SplitCoordinatorAck::Failed | SplitCoordinatorAck::Declined) => Ok(false),
            Err(_) => anyhow::bail!("runtime loop dropped split topology local fallback ack"),
        }
    }

    async fn withdraw_active_generation(
        &mut self,
        reason: &'static str,
        unavailable_stage_nodes: Vec<iroh::EndpointId>,
    ) -> Result<()> {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        let event = SplitCoordinatorEvent::Withdraw(SplitCoordinatorWithdrawEvent {
            reason,
            generation: self.active.generation,
            topology_id: self.active.topology_id.clone(),
            run_id: self.active.run_id.clone(),
            unavailable_stage_nodes,
            ack: ack_tx,
        });
        if self.event_tx.send(event).await.is_err() {
            anyhow::bail!("publish split topology withdrawal to runtime loop: receiver closed");
        }
        match ack_rx.await {
            Ok(SplitCoordinatorAck::Accepted) => Ok(()),
            Ok(SplitCoordinatorAck::Failed | SplitCoordinatorAck::Declined) => {
                anyhow::bail!("runtime loop ended before the split topology withdrawal")
            }
            Err(_) => anyhow::bail!("runtime loop dropped split topology withdrawal ack"),
        }
    }
}

pub(super) fn split_replan_local_capacity_override(
    capacity_budget_bytes: Option<u64>,
    pinned_gpu_capacity_bytes: Option<u64>,
) -> Option<u64> {
    capacity_budget_bytes
        .filter(|bytes| *bytes > 0)
        .into_iter()
        .chain(pinned_gpu_capacity_bytes)
        .min()
}

/// The other node `participants` now elect as coordinator, by the startup
/// election's rule: its takeover should not compete with a plan from this one.
/// After a stage loss this node plans anyway, because an elected node may never
/// take over (having the model on disk is enough to be a participant).
pub(super) fn split_replan_yields_to(
    participants: &[SplitParticipant],
    local_node_id: iroh::EndpointId,
    stage_loss: bool,
) -> Option<iroh::EndpointId> {
    if stage_loss {
        return None;
    }
    split_elects_another(local_node_id, participants)
}

/// Smallest predicted compute cycle improvement worth a cutover.
const AUTO_BALANCE_MIN_PREDICTED_GAIN: f64 = 0.10;

impl SplitTopologyCoordinator {
    /// Sample stage busy time and let the performance controller decide.
    async fn evaluate_auto_balance(&mut self, observed: &[mesh::StageRuntimeStatus]) {
        let Some(controller) = self.auto_balance.as_mut() else {
            return;
        };
        let sample = skippy::stage0_compute_meter(&self.active.run_id).and_then(|meter| {
            super::auto_balance::AutoBalanceSample::capture(
                &self.active,
                meter.snapshot(),
                observed,
                self.input_lookup_bytes,
            )
        });
        let Some(sample) = sample else {
            controller.note_sample_gap();
            return;
        };
        match controller.observe(sample) {
            super::auto_balance::AutoBalanceDecision::Hold { why } => {
                tracing::debug!(model_ref = self.model_ref, why, "auto-balance holding");
            }
            super::auto_balance::AutoBalanceDecision::Accept { baseline, observed } => {
                tracing::info!(
                    model_ref = self.model_ref,
                    baseline_tokens_per_second = baseline,
                    observed_tokens_per_second = observed,
                    stages = ?split_stage_plan_labels(&self.active.stages),
                    "auto-balance kept"
                );
            }
            super::auto_balance::AutoBalanceDecision::Rebalance { measurement } => {
                self.try_auto_rebalance(measurement).await;
            }
            super::auto_balance::AutoBalanceDecision::Rollback {
                boundaries,
                baseline,
                observed,
            } => {
                self.apply_auto_balance_rollback(boundaries, baseline, observed)
                    .await;
            }
        }
    }

    async fn apply_auto_balance_rollback(
        &mut self,
        boundaries: Vec<(u32, u32)>,
        baseline: f64,
        observed: f64,
    ) {
        tracing::warn!(
            model_ref = self.model_ref,
            baseline_tokens_per_second = baseline,
            observed_tokens_per_second = observed,
            "auto-balance lowered throughput; restoring previous layer boundaries"
        );
        let mut stages = self.active.stages.clone();
        stages.sort_by_key(|stage| stage.stage_index);
        let restore = stages
            .iter()
            .zip(boundaries)
            .map(|(stage, (start, end))| (stage.node_id, start, end))
            .collect::<Vec<_>>();
        if self
            .cut_over_to_boundaries("auto_balance_rollback", restore)
            .await
        {
            if let Some(controller) = self.auto_balance.as_mut() {
                controller.note_rolled_back(Instant::now());
            }
        } else if let Some(controller) = self.auto_balance.as_mut() {
            // Time spent draining is not a new observation. Keep the trial
            // but allow a fresh serving window before another drain.
            controller.note_sample_gap();
            tracing::warn!(
                model_ref = self.model_ref,
                "auto-balance rollback cutover failed; waiting for a fresh serving window"
            );
        }
    }

    /// The planner's answer for this window, or `None` when nothing is worth a
    /// cutover: either the solver found no better cut, or the predicted gain is
    /// under [`AUTO_BALANCE_MIN_PREDICTED_GAIN`]. Logging lives here so both
    /// reasons are visible in the log without the caller re-deriving them.
    fn propose_rebalance(
        &self,
        measurement: &super::auto_balance::WindowMeasurement,
        stages: &[RuntimeSliceStagePlan],
    ) -> Option<crate::runtime::split_planning::MeasuredRebalance> {
        let rates = stages
            .iter()
            .zip(&measurement.bytes_per_second)
            .map(|(stage, rate)| (stage.node_id, *rate))
            .collect::<std::collections::HashMap<_, _>>();
        let resources = SplitTopologyResourceInputs {
            ctx_size_override: Some(self.ctx_size),
            parallel_override: Some(self.slots),
            ..self.topology_resources.clone()
        };
        let proposal = crate::runtime::split_planning::measured_rebalance(
            &self.package,
            &self.active.participants,
            resources,
            stages,
            self.input_lookup_bytes,
            &rates,
        );
        let Some(proposal) = proposal else {
            tracing::info!(
                model_ref = self.model_ref,
                utilization = ?measurement.utilization,
                "auto-balance found no better cut"
            );
            return None;
        };
        let gain =
            proposal.cycle_before_nanos as f64 / proposal.cycle_after_nanos.max(1) as f64 - 1.0;
        tracing::info!(
            model_ref = self.model_ref,
            decode_tokens_per_second = measurement.decode_tokens_per_second,
            utilization = ?measurement.utilization,
            current = ?split_stage_plan_labels(stages),
            proposed = ?proposal
                .boundaries
                .iter()
                .map(|(_, start, end)| format!("{start}..{end}"))
                .collect::<Vec<_>>(),
            predicted_gain_pct = gain * 100.0,
            "auto-balance proposed from measured stage busy time"
        );
        (gain >= AUTO_BALANCE_MIN_PREDICTED_GAIN).then_some(proposal)
    }

    async fn try_auto_rebalance(&mut self, measurement: super::auto_balance::WindowMeasurement) {
        let mut stages = self.active.stages.clone();
        stages.sort_by_key(|stage| stage.stage_index);
        let Some(proposal) = self.propose_rebalance(&measurement, &stages) else {
            if let Some(controller) = self.auto_balance.as_mut() {
                controller.note_not_moved(Instant::now());
            }
            return;
        };
        let previous = stages
            .iter()
            .map(|stage| (stage.layer_start, stage.layer_end))
            .collect::<Vec<_>>();
        let moved = self
            .cut_over_to_boundaries("auto_balance_rebalance", proposal.boundaries)
            .await;
        if let Some(controller) = self.auto_balance.as_mut() {
            if moved {
                controller.note_moved(
                    self.active.generation,
                    measurement.decode_tokens_per_second,
                    previous,
                );
            } else {
                controller.note_not_moved(Instant::now());
            }
        }
    }

    /// Drain the serving generation, load one with `boundaries` (same nodes
    /// and order), and cut over. Returns whether the cutover completed.
    async fn cut_over_to_boundaries(
        &mut self,
        reason: &'static str,
        boundaries: Vec<(iroh::EndpointId, u32, u32)>,
    ) -> bool {
        let candidate = match self.plan_boundary_candidate(&boundaries) {
            Ok(candidate) => candidate,
            Err(error) => {
                tracing::warn!(model_ref = self.model_ref, reason, %error, "auto-balance cutover plan failed");
                return false;
            }
        };
        self.replace_healthy_generation(reason, candidate).await
    }

    fn plan_boundary_candidate(
        &self,
        boundaries: &[(iroh::EndpointId, u32, u32)],
    ) -> Result<SplitTopologyGeneration> {
        let generation = self.active.generation.saturating_add(1);
        let run_id = format!("mesh-split-{}-g{}", now_unix_nanos(), generation);
        let topology_id = format!("topology-{run_id}");
        let resources = SplitTopologyResourceInputs {
            ctx_size_override: Some(self.ctx_size),
            parallel_override: Some(self.slots),
            ..self.topology_resources.clone()
        };
        let locked = boundaries
            .iter()
            .map(|(node_id, layer_start, layer_end)| {
                crate::runtime::split_topology_lock::LockedSplitStageAssignment {
                    node_id: *node_id,
                    layer_start: *layer_start,
                    layer_end: *layer_end,
                }
            })
            .collect::<Vec<_>>();
        let planned = super::plan_locked_runtime_slice_topology_with_resources(
            &topology_id,
            &self.model_ref,
            &self.package,
            &self.active.participants,
            &[],
            resources,
            &locked,
        )?;
        let admissions = super::realize_split_stage_admissions(
            &self.model_path,
            &self.model_ref,
            &self.package,
            &planned,
            &self.runtime_profile,
        )?;
        let stages = planned.stages;
        let participants = split_participants_for_stages(&self.active.participants, &stages);
        SplitTopologyGeneration::new(topology_id, run_id, generation, participants, stages)
            .with_speed_placement(true)
            .with_activation_codec(configured_split_activation_codec(
                &self.mesh_config,
                self.config_model_id.as_deref(),
            ))
            .with_admissions(admissions)
    }
}

#[cfg(test)]
pub(super) fn split_replan_decision(
    active: &SplitTopologyGeneration,
    candidate: &SplitTopologyGeneration,
) -> SplitReplanDecision {
    split_replan_decision_with_reason(active, candidate).0
}

/// Late benchmarks cannot trigger a healthy cutover. Skip such searches
/// before the planner reports their cuts as selected.
pub(super) fn split_replan_needed(
    active_speed_aware: bool,
    stage_loss: bool,
    participants: &[SplitParticipant],
) -> bool {
    stage_loss
        || (!active_speed_aware
            && !crate::runtime::split_planning::has_complete_rates(participants))
}

/// Whether a healthy split reloads as `candidate`: stage losses and ineligible
/// stage peers are handled before. Counts of stages and layers can only
/// compare two capacity plans. A measured cut can be intentionally uneven.
/// Live changes to that cut belong to the drain-aware controller.
pub(super) fn split_replan_decision_with_reason(
    active: &SplitTopologyGeneration,
    candidate: &SplitTopologyGeneration,
) -> (SplitReplanDecision, &'static str) {
    if active.speed_aware || candidate.speed_aware {
        return (
            SplitReplanDecision::Keep,
            "preserve_healthy_speed_placement",
        );
    }
    if candidate.stages.len() > active.stages.len() {
        return (SplitReplanDecision::Candidate, "candidate_has_more_stages");
    }
    if candidate.participants.len() > active.participants.len()
        && candidate.stages.len() == active.stages.len()
    {
        return (
            SplitReplanDecision::Candidate,
            "candidate_has_more_participants",
        );
    }
    if candidate.stages.len() == active.stages.len()
        && split_stage_node_signature(&candidate.stages)
            != split_stage_node_signature(&active.stages)
        && split_stage_balance_score(&candidate.stages) < split_stage_balance_score(&active.stages)
    {
        return (SplitReplanDecision::Candidate, "candidate_improves_balance");
    }
    (SplitReplanDecision::Keep, "candidate_not_materially_better")
}

pub(super) fn split_recovery_candidate_participants(
    participants: &[SplitParticipant],
    unavailable_stage_nodes: &[iroh::EndpointId],
) -> Vec<SplitParticipant> {
    if unavailable_stage_nodes.is_empty() {
        return participants.to_vec();
    }
    participants
        .iter()
        .filter(|participant| !unavailable_stage_nodes.contains(&participant.node_id))
        .cloned()
        .collect()
}

pub(super) fn split_candidate_for_replan<T>(
    participant_count: usize,
    candidate: Option<T>,
) -> Option<T> {
    if participant_count < SPLIT_DEFAULT_MIN_PARTICIPANTS {
        return None;
    }
    candidate
}

pub(super) fn log_split_replan_quorum_not_met(
    model_ref: &str,
    reason: &'static str,
    participants: &[SplitParticipant],
    excluded: &[SplitParticipantExclusion],
) {
    tracing::debug!(
        model_ref,
        reason,
        participants = ?split_participant_labels(participants),
        excluded = ?split_participant_exclusion_labels(excluded),
        "split topology replan skipped; quorum not met"
    );
}

pub(super) async fn stop_split_generation(
    node: &mesh::Node,
    generation: &SplitTopologyGeneration,
    shutdown_generation: u64,
) {
    if let Some(stage0) = generation.stages.first()
        && stage0.node_id == node.id()
    {
        node.unregister_stage_transport_alias(
            &generation.topology_id,
            &generation.run_id,
            &stage0.stage_id,
        )
        .await;
        // Drop this node's compute-meter entry for the run: teardown paths
        // (withdraw, replan replace, failed load, local fallback, model
        // stop) all come through here, so the registry cannot outlive the
        // generation it describes.
        skippy::forget_stage0_compute_meter(&generation.run_id);
        node.withdraw_stage_topology(&generation.topology_id, &generation.run_id)
            .await;
    }
    for stage in generation.stages.iter().skip(1) {
        let stop = skippy::StageStopRequest {
            topology_id: generation.topology_id.clone(),
            run_id: generation.run_id.clone(),
            stage_id: stage.stage_id.clone(),
            shutdown_generation,
            coordinator_term: generation.coordinator_term,
        };
        let result = if stage.node_id == node.id() {
            node.send_local_stage_control(skippy::StageControlRequest::Stop(stop))
                .await
        } else {
            node.send_stage_control(stage.node_id, skippy::StageControlRequest::Stop(stop))
                .await
        };
        if let Err(err) = result {
            tracing::warn!(
                topology_id = %generation.topology_id,
                run_id = %generation.run_id,
                stage_id = %stage.stage_id,
                node = %stage.node_id.fmt_short(),
                error = %err,
                "failed to stop split stage generation"
            );
        }
        if stage.node_id != node.id() {
            node.stop_stage_transport_bridge(
                &generation.topology_id,
                &generation.run_id,
                &stage.stage_id,
            )
            .await;
        }
    }
}

pub(super) fn split_stage_node_signature(
    stages: &[RuntimeSliceStagePlan],
) -> Vec<iroh::EndpointId> {
    stages.iter().map(|stage| stage.node_id).collect()
}

pub(super) fn split_stage_balance_score(stages: &[RuntimeSliceStagePlan]) -> u32 {
    let Some(min) = stages
        .iter()
        .map(|stage| stage.layer_end.saturating_sub(stage.layer_start))
        .min()
    else {
        return 0;
    };
    let max = stages
        .iter()
        .map(|stage| stage.layer_end.saturating_sub(stage.layer_start))
        .max()
        .unwrap_or(min);
    max.saturating_sub(min)
}

fn drain_split_peer_changes<T>(peer_rx: &mut tokio::sync::watch::Receiver<T>) {
    while peer_rx.has_changed().unwrap_or(false) {
        let _ = peer_rx.borrow_and_update();
    }
}
