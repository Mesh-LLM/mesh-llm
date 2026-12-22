use super::activation_codec::SplitActivationCodec;
use super::drain::{
    RETURN_TO_SPLIT_DRAIN_TIMEOUT, ReturnAttempt, ReturnRecheck, drain_for_cutover,
    return_after_drain,
};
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
    OpenAiGuardrailPolicyHandle, RuntimeSliceStagePlan, SPLIT_PARTICIPANT_STABLE_FOR,
    SplitCoordinatorAck, SplitCoordinatorEvent, SplitCoordinatorLocalFallbackEvent,
    SplitCoordinatorReplaceEvent, SplitCoordinatorWithdrawEvent, SplitGenerationLoadSpec,
    SplitParticipant, SplitParticipantExclusion, SplitTopologyResourceInputs,
    collect_split_participants, collect_split_participants_excluding,
    load_split_runtime_generation, model_fits_runtime_capacity, now_unix_nanos,
    plan_runtime_slice_topology_with_resources_and_stage0, split_coordinator_lease_until_unix_ms,
    split_participant_exclusion_labels, split_participant_labels, split_participants_for_stages,
    split_stage_plan_labels,
};
use crate::inference::{election, skippy};
use crate::mesh;
use crate::plugin;
use crate::runtime::local_package::{
    SPLIT_DEFAULT_MIN_PARTICIPANTS, SplitParticipantRequest, SplitParticipantSnapshot,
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
            admissions: BTreeMap::new(),
            activation_codec: SplitActivationCodec::DEFAULT.codec,
            activation_codec_policy: SplitActivationCodec::DEFAULT.policy,
        }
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
    pub(super) capacity_budget_bytes: Option<u64>,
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
    /// `--auto-balance` closed-loop rebalancing; `None` when off or the
    /// topology is locked.
    pub(super) auto_balance: Option<super::auto_balance::AutoBalanceController>,
    /// Set once a stage loss made this node serve the whole model locally.
    /// The coordinator then only watches for enough eligible peers to plan a
    /// split again, and asks the runtime loop to relaunch it.
    pub(super) fallen_back: bool,
    /// Holds back a relaunch onto a plan the runtime loop just declined.
    pub(super) return_retry: super::return_retry::ReturnRetryGate<iroh::EndpointId>,
    /// Remote stages that stopped answering status round trips while their
    /// node also failed a gossip round trip; replanning treats them as
    /// disconnected.
    pub(super) stage_liveness: StageLiveness<iroh::EndpointId>,
    /// Stop requests for generations a cutover retired. They run beside the
    /// coordinator loop, so a retired stage that does not answer cannot hold
    /// the liveness probe of the generation now serving.
    pub(super) retired_cleanups: RetiredCleanups,
}

/// How often the coordinator checks that each remote stage still answers a
/// status request. Peer eviction alone takes over a minute after a stage
/// process dies, and every request in between fails.
pub(super) const STAGE_LIVENESS_PROBE_INTERVAL: Duration = Duration::from_secs(5);
pub(super) const STAGE_LIVENESS_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// A status request still unanswered after this also starts a gossip round
/// trip to the stage's node, so a busy node can prove it is alive.
pub(super) const STAGE_LIVENESS_GOSSIP_AFTER: Duration = Duration::from_millis(500);
const STAGE_LIVENESS_FAILURES: u32 = 2;
/// After a stage misses one round trip, the next probe runs this soon
/// instead of a full interval later, so a dead stage is confirmed lost in
/// about two rounds rather than a round plus an interval. A round on a dead
/// node lasts as long as its gossip check, which uses the heartbeat's 10 s
/// timeout (see [`stage_round_trip`]).
pub(super) const STAGE_LIVENESS_SUSPECT_REPROBE: Duration = Duration::from_millis(500);
/// First retry of a lost stage whose node stayed connected, doubled after
/// each miss. A node only busy with a load still answers gossip and is not
/// lost; one lost while its connection stayed open, through a stall that
/// held back both its status and its gossip answers, can answer again.
const STAGE_LIVENESS_RETRY_FIRST: Duration = Duration::from_secs(30);
/// Retries of a lost, still connected node: at 30 s, 1.5 min, 3.5 min and
/// 7.5 min. After that it has to leave the mesh and come back.
const STAGE_LIVENESS_RETRIES: u32 = 4;
/// How long before a locked topology's withdrawal grace ends a lost node
/// that stayed connected gets its last retry: time for the probe and for a
/// replan once it answers.
pub(super) const STAGE_LIVENESS_RETRY_BEFORE_WITHDRAWAL: Duration = Duration::from_secs(10);

/// What one liveness round found, while a replan collection is pending.
pub(super) enum ProbeRound {
    /// A stage crossed the failure threshold.
    Lost,
    /// Every stage is still counted; probe again after this delay.
    Next(Duration),
}

/// One liveness round over `state`, boxed so the coordinator task stays `Send`.
pub(super) type ProbeRoundFn<S> =
    for<'a> fn(
        &'a mut S,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ProbeRound> + Send + 'a>>;

/// Runs `collect` while `probe` keeps rounds going over `state`, first after
/// `first`. Returns `None` as soon as a round reports a lost stage, dropping
/// the collection; the caller must only pass a collection that is safe to drop.
pub(super) async fn collect_unless_stage_lost<S, T>(
    collect: impl std::future::Future<Output = T>,
    first: Duration,
    state: &mut S,
    probe: ProbeRoundFn<S>,
) -> Option<T> {
    tokio::pin!(collect);
    let next_round = tokio::time::sleep(first);
    tokio::pin!(next_round);
    loop {
        tokio::select! {
            output = &mut collect => return Some(output),
            () = &mut next_round => match probe(state).await {
                ProbeRound::Lost => return None,
                ProbeRound::Next(delay) => next_round
                    .as_mut()
                    .reset(tokio::time::Instant::now() + delay),
            },
        }
    }
}

/// The request that asks a returning node whether it answers again. A
/// rejoined peer is outside the active topology, so it may not be asked for
/// its stage status; any authenticated peer may answer an inventory request,
/// which split planning already relies on.
pub(super) fn returning_stage_probe(
    model_ref: &str,
    runtime_profile: &str,
    package: &skippy::SkippyPackageIdentity,
    local_source_required: bool,
) -> skippy::StageControlRequest {
    skippy::StageControlRequest::Inventory(skippy::StageInventoryRequest {
        model_id: model_ref.to_string(),
        runtime_profile: Some(runtime_profile.to_string()),
        package_ref: package.package_ref.clone(),
        manifest_sha256: package.manifest_sha256.clone(),
        expected_source_model_sha256: Some(package.source_model_sha256.clone()),
        local_source_required,
    })
}

/// The unavailable nodes whose control path is gone: no longer connected,
/// or declared lost. A node that reported a failed stage still answers.
pub(super) fn unreachable_stage_nodes<K: PartialEq + Copy>(
    unavailable: &[K],
    connected: &[K],
    lost: &[K],
) -> Vec<K> {
    unavailable
        .iter()
        .copied()
        .filter(|node| !connected.contains(node) || lost.contains(node))
        .collect()
}

pub(super) type MembershipObserveFn<S> =
    for<'a> fn(&'a mut S) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>>;

/// Waits out the peer-change stability window, calling `observe` for the
/// change that started it and again for every change inside it, then drains
/// the watch. A peer that leaves and rejoins within the window is otherwise
/// only seen in one snapshot, taken after it is back.
pub(super) async fn debounce_observing_membership<S, T>(
    peer_rx: &mut tokio::sync::watch::Receiver<T>,
    window: Duration,
    state: &mut S,
    observe: MembershipObserveFn<S>,
) {
    observe(state).await;
    let deadline = tokio::time::Instant::now() + window;
    loop {
        tokio::select! {
            () = tokio::time::sleep_until(deadline) => break,
            changed = peer_rx.changed() => {
                if changed.is_err() {
                    tokio::time::sleep_until(deadline).await;
                    break;
                }
                observe(state).await;
            }
        }
    }
    drain_split_peer_changes(peer_rx);
}

/// Consecutive missed round trips per remote stage (status and gossip both
/// failed, see [`stage_round_trip`]), and the stages that missed
/// `STAGE_LIVENESS_FAILURES` in a row. A stage stays lost until
/// the split falls back, until its node leaves the mesh, comes back under
/// the same ID and answers a probe again, or until a node that stayed
/// connected answers one of its bounded retries.
#[derive(Debug)]
pub(super) struct StageLiveness<K> {
    failures: std::collections::HashMap<K, u32>,
    lost: Vec<K>,
    /// Lost nodes seen absent from the mesh since they were declared lost.
    departed: std::collections::HashSet<K>,
    /// Retries made so far, when the next one is due, and the ID of the
    /// latest retry probe, per lost node.
    retries: std::collections::HashMap<K, LostStageRetry>,
    /// Last retry probe ID handed out. Never reset, so a late answer to a
    /// probe from an earlier loss can never match the current one.
    last_probe_id: u64,
    /// When the next liveness round was last scheduled for. A replan
    /// collection probes on this deadline instead of starting a fresh
    /// interval, so a suspect's quick re-probe is not pushed back.
    next_round_at: Option<tokio::time::Instant>,
    /// No retry of a lost node waits past this, see [`Self::retry_by`].
    retry_deadline: Option<tokio::time::Instant>,
}

/// Retry state of one lost node.
#[derive(Debug)]
struct LostStageRetry {
    attempts: u32,
    next_at: tokio::time::Instant,
    probe_id: Option<u64>,
}

impl<K> Default for StageLiveness<K> {
    fn default() -> Self {
        Self {
            failures: std::collections::HashMap::new(),
            lost: Vec::new(),
            departed: std::collections::HashSet::new(),
            retries: std::collections::HashMap::new(),
            last_probe_id: 0,
            next_round_at: None,
            retry_deadline: None,
        }
    }
}

impl<K: Copy + Eq + std::hash::Hash> StageLiveness<K> {
    pub(super) fn lost(&self) -> &[K] {
        &self.lost
    }

    pub(super) fn is_lost(&self, node: &K) -> bool {
        self.lost.contains(node)
    }

    /// Records one round trip. Returns the failure count when this one makes
    /// the stage lost; an answer resets the count.
    pub(super) fn record(&mut self, node: K, answered: bool) -> Option<u32> {
        if self.is_lost(&node) {
            return None;
        }
        if answered {
            self.failures.remove(&node);
            return None;
        }
        let failures = self.failures.entry(node).or_insert(0);
        *failures += 1;
        if *failures < STAGE_LIVENESS_FAILURES {
            return None;
        }
        let failures = *failures;
        self.failures.remove(&node);
        self.lost.push(node);
        self.retries.insert(
            node,
            LostStageRetry {
                attempts: 0,
                next_at: tokio::time::Instant::now() + STAGE_LIVENESS_RETRY_FIRST,
                probe_id: None,
            },
        );
        Some(failures)
    }

    /// True while a stage has missed a round trip but is not lost yet.
    pub(super) fn has_suspects(&self) -> bool {
        !self.failures.is_empty()
    }

    /// How long until the next round: soon while a stage is a suspect, at
    /// the regular interval otherwise.
    pub(super) fn next_probe_delay(&self) -> Duration {
        if self.has_suspects() {
            STAGE_LIVENESS_SUSPECT_REPROBE
        } else {
            STAGE_LIVENESS_PROBE_INTERVAL
        }
    }

    /// Schedules the next round from `now` and returns its delay.
    pub(super) fn schedule_next_round(&mut self, now: tokio::time::Instant) -> Duration {
        let delay = self.next_probe_delay();
        self.next_round_at = Some(now + delay);
        delay
    }

    /// Time left from `now` until the scheduled round; zero when it is
    /// already due, the usual delay when no round was scheduled.
    pub(super) fn delay_until_next_round(&self, now: tokio::time::Instant) -> Duration {
        self.next_round_at.map_or_else(
            || self.next_probe_delay(),
            |at| at.saturating_duration_since(now),
        )
    }

    /// Forgets the missed round trips of nodes that hold no stage in
    /// `stages`, the plan a cutover just made active. A node the cutover
    /// dropped is never probed again, so its miss would otherwise keep the
    /// probe on the suspect re-probe for good.
    pub(super) fn retain_suspects(&mut self, stages: &[K]) {
        self.failures.retain(|node, _| stages.contains(node));
    }

    /// Takes the currently connected node IDs and returns the lost nodes
    /// that have left the mesh since they were declared lost and are
    /// connected again. A lost node that never disconnected is not returned:
    /// a dead peer can stay connected for a while, and probing it on every
    /// replan would bring back the wait the probe exists to avoid.
    pub(super) fn returning(&mut self, connected: &[K]) -> Vec<K> {
        self.observe(connected);
        self.lost
            .iter()
            .filter(|node| connected.contains(node) && self.departed.contains(node))
            .copied()
            .collect()
    }

    /// Lost nodes that stayed connected and are due for another try at
    /// `now`, each with a fresh probe ID. Each is counted as retried, and its
    /// next try waits twice as long; after `STAGE_LIVENESS_RETRIES` a node is
    /// no longer returned.
    /// Nodes that left the mesh are not retried here: `returning` takes them
    /// back once they reconnect.
    pub(super) fn due_retries(
        &mut self,
        connected: &[K],
        now: tokio::time::Instant,
    ) -> Vec<(K, u64)> {
        self.observe(connected);
        let mut due = Vec::new();
        for node in &self.lost {
            if !connected.contains(node) || self.departed.contains(node) {
                continue;
            }
            let Some(retry) = self.retries.get_mut(node) else {
                continue;
            };
            if retry.attempts >= STAGE_LIVENESS_RETRIES || retry.next_at > now {
                continue;
            }
            retry.attempts += 1;
            retry.next_at = now + STAGE_LIVENESS_RETRY_FIRST * 2u32.pow(retry.attempts);
            if let Some(by) = self.retry_deadline
                && by > now
            {
                retry.next_at = retry.next_at.min(by);
            }
            self.last_probe_id += 1;
            retry.probe_id = Some(self.last_probe_id);
            due.push((*node, self.last_probe_id));
        }
        due
    }

    /// Brings the next retry of every lost node forward to `by` at the
    /// latest, now and after each retry until `by` passes. The retry count
    /// still caps them.
    pub(super) fn retry_by(&mut self, by: tokio::time::Instant) {
        self.retry_deadline = Some(by);
        for retry in self.retries.values_mut() {
            retry.next_at = retry.next_at.min(by);
        }
    }

    /// The background retry `probe_id` of `node` answered. Restores the node
    /// only while that probe is still the latest one for a current loss: an
    /// answer from before a restore, a later loss or a fallback carries an
    /// older ID and is ignored. Returns whether the node was restored.
    pub(super) fn accept_retry(&mut self, node: &K, probe_id: u64) -> bool {
        let current = self.is_lost(node)
            && self
                .retries
                .get(node)
                .is_some_and(|retry| retry.probe_id == Some(probe_id));
        if current {
            self.restore(node);
        }
        current
    }

    /// Records which lost nodes are absent from `connected`. Called on every
    /// membership change, so a node that leaves and rejoins between two
    /// replans is still seen leaving.
    pub(super) fn observe(&mut self, connected: &[K]) {
        for node in &self.lost {
            if !connected.contains(node) {
                self.departed.insert(*node);
            }
        }
    }

    /// A returning node answered a status round trip: it is a candidate
    /// again, with a fresh failure count.
    pub(super) fn restore(&mut self, node: &K) {
        self.lost.retain(|lost| lost != node);
        self.departed.remove(node);
        self.failures.remove(node);
        self.retries.remove(node);
    }

    pub(super) fn clear(&mut self) {
        self.failures.clear();
        self.lost.clear();
        self.departed.clear();
        self.retries.clear();
        self.next_round_at = None;
        self.retry_deadline = None;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SplitReplanDecision {
    Keep,
    Candidate,
}

/// What one liveness round trip to a remote stage found.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StageRoundTrip {
    /// The stage answered its status request.
    Answered,
    /// The status request failed or timed out, but the node completed a
    /// gossip round trip: it is alive, its stage-control loop is busy.
    NodeAlive,
    /// Neither answered.
    Missed,
}

impl StageRoundTrip {
    /// Only a round trip where neither path answered counts as a miss.
    pub(super) fn counts_as_answered(self) -> bool {
        self != Self::Missed
    }
}

/// Runs the stage's `status` round trip and, once it has not answered within
/// [`STAGE_LIVENESS_GOSSIP_AFTER`], a gossip round trip to its node
/// (`node_alive`) beside it. A node's stage-control loop runs one command at
/// a time, and a load for another model holds it for seconds, so a status
/// request alone would count a busy node as lost. Gossip does not go through
/// that loop. The stage is missed only if both fail.
///
/// A stage that answers at once costs no gossip. A gossip that started runs
/// on its own task to the end, even when the status answers first: dropping
/// it mid-exchange would leave the peer a broken gossip stream.
pub(super) async fn stage_round_trip<F>(
    status: impl std::future::Future<Output = bool>,
    node_alive: impl FnOnce() -> F,
) -> StageRoundTrip
where
    F: std::future::Future<Output = bool> + Send + 'static,
{
    tokio::pin!(status);
    let alive = match tokio::time::timeout(STAGE_LIVENESS_GOSSIP_AFTER, &mut status).await {
        Ok(true) => return StageRoundTrip::Answered,
        // Failed at once (no connection, refused): the gossip alone decides.
        Ok(false) => node_alive().await,
        Err(_) => {
            let gossip = tokio::spawn(node_alive());
            if status.await {
                return StageRoundTrip::Answered;
            }
            // A gossip task that died tells nothing; unknown is not lost.
            gossip.await.unwrap_or(true)
        }
    };
    if alive {
        StageRoundTrip::NodeAlive
    } else {
        StageRoundTrip::Missed
    }
}

/// Whether `node_id` completes a gossip round trip. A deferred gossip (this
/// node's own frame over budget) proves nothing either way, and an unknown
/// is not a loss, so only a failed exchange counts against the node.
async fn node_answers_gossip(node: mesh::Node, node_id: iroh::EndpointId) -> bool {
    !matches!(
        node.gossip_proof_of_life(node_id).await,
        crate::mesh::heartbeat::GossipHealth::Failed
    )
}

/// Whether `node_id` answers `request` within the probe timeout.
async fn answers_probe(
    node: mesh::Node,
    node_id: iroh::EndpointId,
    request: skippy::StageControlRequest,
) -> bool {
    matches!(
        tokio::time::timeout(
            STAGE_LIVENESS_PROBE_TIMEOUT,
            node.send_stage_control(node_id, request)
        )
        .await,
        Ok(Ok(_))
    )
}

/// Teardowns of retired generations. Each runs on its own task, which the
/// coordinator tracks but does not own to the end: a coordinator that is
/// aborted (a runtime unload) drops the handles, which detaches the tasks
/// instead of cancelling them, so every Stop and bridge close still runs.
/// A coordinator that ends normally waits for them in
/// [`RetiredCleanups::finish`].
#[derive(Default)]
pub(super) struct RetiredCleanups(Vec<tokio::task::JoinHandle<()>>);

impl RetiredCleanups {
    /// Starts `cleanup` and returns at once.
    pub(super) fn start(
        &mut self,
        cleanup: impl std::future::Future<Output = ()> + Send + 'static,
    ) {
        self.reap();
        self.0.push(tokio::spawn(cleanup));
    }

    /// Forgets the cleanups that are done.
    pub(super) fn reap(&mut self) {
        self.0.retain(|cleanup| !cleanup.is_finished());
    }

    /// Cleanups not finished yet.
    #[cfg(test)]
    pub(super) fn pending(&self) -> usize {
        self.0
            .iter()
            .filter(|cleanup| !cleanup.is_finished())
            .count()
    }

    /// Waits for every cleanup still running.
    pub(super) async fn finish(&mut self) {
        for cleanup in self.0.drain(..) {
            let _ = cleanup.await;
        }
    }
}

/// One background retry of a lost stage: the node, the retry probe ID, and
/// whether it answered.
pub(super) type LostStageRetryResult<K> = (K, u64, bool);

/// Start one background probe per due retry and return at once. Each result
/// goes to `results`; the coordinator applies it when it arrives, so a
/// stalled retry never holds the liveness probe or a replan.
pub(super) fn spawn_lost_stage_retries<K, P, F>(
    due: Vec<(K, u64)>,
    probe: P,
    results: &tokio::sync::mpsc::UnboundedSender<LostStageRetryResult<K>>,
) where
    K: Copy + Send + 'static,
    P: Fn(K) -> F,
    F: std::future::Future<Output = bool> + Send + 'static,
{
    for (node, probe_id) in due {
        let answered = probe(node);
        let results = results.clone();
        tokio::spawn(async move {
            let _ = results.send((node, probe_id, answered.await));
        });
    }
}

/// The coordinator a split relaunch would elect, when it is not `local`.
/// The relaunch elects from the mesh membership, which can hold a peer the
/// return check's inventory snapshot left out, such as a node with more VRAM
/// that refuses downloads. That peer would win, this node would stand by, and
/// the working local model would go offline for a split that may not form.
pub(super) fn relaunch_elects_another(
    local: iroh::EndpointId,
    membership: &[SplitParticipant],
) -> Option<iroh::EndpointId> {
    super::canonical_split_coordinator(membership).filter(|elected| *elected != local)
}

pub(super) fn spawn_split_topology_coordinator(
    coordinator: SplitTopologyCoordinator,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(Box::pin(coordinator.run()))
}

impl SplitTopologyCoordinator {
    async fn run(mut self) {
        let mut peer_rx = self.node.peer_change_rx.clone();
        let mut health_tick = stage_health_ticks(self.health_interval);
        health_tick.tick().await;
        let mut liveness_tick = tokio::time::interval(STAGE_LIVENESS_PROBE_INTERVAL);
        liveness_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        liveness_tick.tick().await;
        let (retry_tx, mut retry_rx) = tokio::sync::mpsc::unbounded_channel();
        self.log_active();

        loop {
            tokio::select! {
                changed = peer_rx.changed() => {
                    if !self.handle_peer_change(&mut peer_rx, changed).await {
                        break;
                    }
                }
                _ = health_tick.tick() => {
                    if !self.handle_health_tick().await {
                        break;
                    }
                }
                _ = liveness_tick.tick(), if !self.fallen_back => {
                    if !self.handle_liveness_tick(&retry_tx).await {
                        break;
                    }
                    let delay = self
                        .stage_liveness
                        .schedule_next_round(tokio::time::Instant::now());
                    if self.stage_liveness.has_suspects() {
                        liveness_tick.reset_after(delay);
                    }
                }
                Some((node_id, probe_id, answered)) = retry_rx.recv() => {
                    if answered
                        && self.accept_lost_stage_retry(node_id, probe_id)
                        && !self.evaluate_replan("stage_answering_again").await
                    {
                        break;
                    }
                }
            }
            self.retired_cleanups.reap();
        }
        self.retired_cleanups.finish().await;
    }

    /// Stops `generation` beside the coordinator loop: a stage that does not
    /// answer its Stop then holds neither the liveness probe nor a replan.
    fn retire_generation(&mut self, generation: SplitTopologyGeneration, shutdown_generation: u64) {
        let node = self.node.clone();
        self.retired_cleanups.start(async move {
            stop_split_generation(&node, &generation, shutdown_generation).await;
        });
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
        debounce_observing_membership(peer_rx, SPLIT_PARTICIPANT_STABLE_FOR, self, |coordinator| {
            Box::pin(coordinator.observe_membership())
        })
        .await;
        self.evaluate_replan("membership_changed").await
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

    fn log_active(&self) {
        tracing::info!(
            model_ref = self.model_ref,
            topology_id = self.active.topology_id,
            generation = self.active.generation,
            stages = ?split_stage_plan_labels(&self.active.stages),
            participants = ?split_participant_labels(&self.active.participants),
            "split topology coordinator active"
        );
    }

    async fn handle_health_tick(&mut self) -> bool {
        if !self.evaluate_replan("periodic_check").await {
            return false;
        }
        if !self.fallen_back {
            self.evaluate_auto_balance().await;
        }
        true
    }

    async fn handle_liveness_tick(
        &mut self,
        retries: &tokio::sync::mpsc::UnboundedSender<LostStageRetryResult<iroh::EndpointId>>,
    ) -> bool {
        if self.probe_stage_liveness().await {
            return self.evaluate_replan("stage_unreachable").await;
        }
        self.start_lost_stage_retries(retries).await;
        true
    }

    /// Gives a lost stage whose node never left the mesh a bounded number of
    /// spaced retries, so a worker that stalled and answers again can
    /// rejoin. The probes run in the background and report through
    /// `retries`.
    async fn start_lost_stage_retries(
        &mut self,
        retries: &tokio::sync::mpsc::UnboundedSender<LostStageRetryResult<iroh::EndpointId>>,
    ) {
        let connected = split_connected_node_ids(&self.node).await;
        let due = self
            .stage_liveness
            .due_retries(&connected, tokio::time::Instant::now());
        let node = self.node.clone();
        let request = returning_stage_probe(
            &self.model_ref,
            &self.runtime_profile,
            &self.package,
            self.local_source_required,
        );
        spawn_lost_stage_retries(
            due,
            |node_id| answers_probe(node.clone(), node_id, request.clone()),
            retries,
        );
    }

    /// Apply a background retry that answered, if it still matters.
    fn accept_lost_stage_retry(&mut self, node_id: iroh::EndpointId, probe_id: u64) -> bool {
        if !self.stage_liveness.accept_retry(&node_id, probe_id) {
            return false;
        }
        tracing::info!(
            model_ref = self.model_ref,
            node = %node_id.fmt_short(),
            "lost split stage node answers again; it can join the next plan"
        );
        true
    }

    async fn answers_returning_probe(&self, node_id: iroh::EndpointId) -> bool {
        answers_probe(
            self.node.clone(),
            node_id,
            returning_stage_probe(
                &self.model_ref,
                &self.runtime_profile,
                &self.package,
                self.local_source_required,
            ),
        )
        .await
    }

    /// Round-trips a status request to every remote stage, with a gossip
    /// round trip to its node beside it (see [`stage_round_trip`]). The
    /// stages are probed at once, so a dead one does not delay the others.
    /// Returns true when a stage newly crossed the failure threshold.
    async fn probe_stage_liveness(&mut self) -> bool {
        let local_id = self.node.id();
        let stages: Vec<_> = self
            .active
            .stages
            .iter()
            .filter(|stage| {
                stage.node_id != local_id && !self.stage_liveness.is_lost(&stage.node_id)
            })
            .cloned()
            .collect();
        let node = &self.node;
        let active = &self.active;
        let round_trips = futures_util::future::join_all(stages.iter().map(|stage| {
            let filter = skippy::StageStatusFilter {
                topology_id: Some(active.topology_id.clone()),
                run_id: Some(active.run_id.clone()),
                stage_id: Some(stage.stage_id.clone()),
            };
            let status = async move {
                matches!(
                    tokio::time::timeout(
                        STAGE_LIVENESS_PROBE_TIMEOUT,
                        node.send_stage_control(
                            stage.node_id,
                            skippy::StageControlRequest::Status(filter)
                        )
                    )
                    .await,
                    Ok(Ok(_))
                )
            };
            let peer = stage.node_id;
            stage_round_trip(status, move || node_answers_gossip(node.clone(), peer))
        }))
        .await;
        let mut newly_unreachable = false;
        for (stage, round_trip) in stages.into_iter().zip(round_trips) {
            if round_trip == StageRoundTrip::NodeAlive {
                tracing::debug!(
                    model_ref = self.model_ref,
                    stage_id = stage.stage_id,
                    node = %stage.node_id.fmt_short(),
                    "split stage did not answer its status request but its node answers gossip; not counted as a miss"
                );
            }
            if let Some(failures) = self
                .stage_liveness
                .record(stage.node_id, round_trip.counts_as_answered())
            {
                tracing::warn!(
                    model_ref = self.model_ref,
                    topology_id = self.active.topology_id,
                    stage_id = stage.stage_id,
                    node = %stage.node_id.fmt_short(),
                    failures,
                    "split stage and its node stopped answering status and gossip round trips; treating it as lost"
                );
                newly_unreachable = true;
            }
        }
        newly_unreachable
    }

    async fn observe_membership(&mut self) {
        let connected = split_connected_node_ids(&self.node).await;
        self.stage_liveness.observe(&connected);
    }

    /// Lets a lost node back into the split once it has left the mesh, come
    /// back under the same ID and answered a probe. Without this,
    /// a split that kept serving on the remaining peers would exclude the
    /// node from every later plan.
    async fn revalidate_returning_stages(&mut self) {
        let connected = split_connected_node_ids(&self.node).await;
        for node_id in self.stage_liveness.returning(&connected) {
            if self.answers_returning_probe(node_id).await {
                tracing::info!(
                    model_ref = self.model_ref,
                    node = %node_id.fmt_short(),
                    "lost split stage node is back and answering; it can join the next plan"
                );
                self.stage_liveness.restore(&node_id);
            }
        }
    }

    /// Collects the replan participants while the liveness probe keeps
    /// running. A peer that died since the last probe would otherwise hold
    /// the collection for its full inventory timeout, and the probe, which
    /// shares this loop, with it. Returns `None` when a stage is declared
    /// lost before the collection ends; the collection only reads, so
    /// dropping it is safe.
    async fn collect_participants_while_probing(
        &mut self,
        local_capacity_override: Option<u64>,
    ) -> Option<SplitParticipantSnapshot> {
        let node = self.node.clone();
        let model_name = self.model_name.clone();
        let model_ref = self.model_ref.clone();
        let runtime_profile = self.runtime_profile.clone();
        let package = self.package.clone();
        let local_source_required = self.local_source_required;
        let lost = self.stage_liveness.lost().to_vec();
        let collect = async move {
            collect_split_participants_excluding(
                &node,
                SplitParticipantRequest {
                    model_name: &model_name,
                    model_ref: &model_ref,
                    runtime_profile: &runtime_profile,
                    package: &package,
                    local_vram_override: local_capacity_override,
                    local_source_required,
                },
                &lost,
            )
            .await
        };
        let first = self
            .stage_liveness
            .delay_until_next_round(tokio::time::Instant::now());
        collect_unless_stage_lost(collect, first, self, |coordinator| {
            Box::pin(coordinator.liveness_round())
        })
        .await
    }

    async fn liveness_round(&mut self) -> ProbeRound {
        if self.probe_stage_liveness().await {
            ProbeRound::Lost
        } else {
            ProbeRound::Next(
                self.stage_liveness
                    .schedule_next_round(tokio::time::Instant::now()),
            )
        }
    }

    async fn evaluate_replan(&mut self, reason: &'static str) -> bool {
        if self.fallen_back {
            return self.evaluate_return_to_split(reason).await;
        }
        self.revalidate_returning_stages().await;
        self.evaluate_split_replan(reason).await
    }

    async fn evaluate_split_replan(&mut self, reason: &'static str) -> bool {
        if let Some(should_continue) = self.withdraw_if_superseded(reason).await {
            return should_continue;
        }
        let local_capacity_override = split_replan_local_capacity_override(
            self.capacity_budget_bytes,
            self.pinned_gpu
                .as_ref()
                .map(|gpu| gpu.allocatable_vram_bytes()),
        );
        let Some(snapshot) = self
            .collect_participants_while_probing(local_capacity_override)
            .await
        else {
            // A stage was declared lost while its inventory was pending: plan
            // again without it rather than act on a snapshot that still
            // counts it.
            return Box::pin(self.evaluate_split_replan("stage_unreachable")).await;
        };
        let mut connected_node_ids = split_connected_node_ids(&self.node).await;
        connected_node_ids.retain(|id| !self.stage_liveness.is_lost(id));
        let failed_stage_statuses = self
            .node
            .refresh_stage_runtime_statuses_except(
                Duration::from_secs(2),
                self.stage_liveness.lost(),
            )
            .await;
        let (missing_stage_nodes, unavailable_stage_nodes) = self
            .active_stage_loss(&connected_node_ids, &failed_stage_statuses)
            .await;
        let pending_eligibility_nodes = split_active_stage_nodes_pending_eligibility(
            &self.active,
            &connected_node_ids,
            &snapshot.participants,
            &unavailable_stage_nodes,
        );
        let candidate = if self.topology_locked {
            None
        } else if pending_eligibility_nodes.is_empty() {
            self.replan_candidate(reason, &snapshot, &unavailable_stage_nodes, None)
        } else {
            tracing::debug!(
                model_ref = self.model_ref,
                reason,
                stage_nodes = ?split_node_labels(&pending_eligibility_nodes),
                "split topology replan deferred while active stage peer eligibility settles"
            );
            None
        };

        let stage_loss = !missing_stage_nodes.is_empty() || !unavailable_stage_nodes.is_empty();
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
            return should_continue;
        }

        if self.topology_locked {
            return true;
        }
        self.apply_replan_candidate(reason, snapshot.participants.len(), candidate)
            .await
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

    fn replan_candidate(
        &self,
        reason: &'static str,
        snapshot: &SplitParticipantSnapshot,
        unavailable_stage_nodes: &[iroh::EndpointId],
        required_stage0: Option<iroh::EndpointId>,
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
        self.try_build_local_replan_candidate(
            reason,
            &planned_participants,
            snapshot,
            required_stage0,
        )
    }

    fn try_build_local_replan_candidate(
        &self,
        reason: &'static str,
        planned_participants: &[SplitParticipant],
        snapshot: &SplitParticipantSnapshot,
        required_stage0: Option<iroh::EndpointId>,
    ) -> Option<PlannedReplanCandidate> {
        let excluded = snapshot.excluded.as_slice();
        match self.plan_replan_candidate(
            planned_participants,
            &snapshot.pairwise_rtt,
            required_stage0,
        ) {
            Ok(candidate)
                if split_candidate_stage0_is_local(self.node.id(), &candidate.generation) =>
            {
                Some(candidate)
            }
            Ok(candidate) => {
                tracing::debug!(
                    model_ref = self.model_ref,
                    reason,
                    candidate_stages = ?split_stage_plan_labels(&candidate.generation.stages),
                    "split topology replan skipped; stage 0 would move to another node"
                );
                None
            }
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
                        self.retry_lost_stages_before_withdrawal();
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

    /// Makes sure every lost node that stayed connected gets one retry
    /// before the withdrawal grace ends, however far its backoff has pushed
    /// its next one: a node that recovers between two retries would
    /// otherwise be retried only after the topology is withdrawn.
    fn retry_lost_stages_before_withdrawal(&mut self) {
        let Some(first_seen) = self.stage_loss_first_seen else {
            return;
        };
        let left = SPLIT_STAGE_LOSS_WITHDRAW_GRACE
            .saturating_sub(first_seen.elapsed())
            .saturating_sub(STAGE_LIVENESS_RETRY_BEFORE_WITHDRAWAL);
        self.stage_liveness
            .retry_by(tokio::time::Instant::now() + left);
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
            .load_and_publish_candidate(reason, candidate.clone())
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
        if let Err(err) = self.load_and_publish_candidate(reason, candidate).await {
            tracing::warn!(
                model_ref = self.model_ref,
                reason,
                error = %err,
                "split topology replan candidate failed during load-and-cutover"
            );
        }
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

    async fn publish_local_fallback(
        &mut self,
        reason: &'static str,
        mut unavailable_stage_nodes: Vec<iroh::EndpointId>,
    ) -> bool {
        // Stages the liveness probe declared lost count as missing rather than
        // unavailable; the runtime loop must know them too so it sends their
        // Stop in the background instead of waiting out the control timeout.
        for node_id in self.stage_liveness.lost() {
            if !unavailable_stage_nodes.contains(node_id) {
                unavailable_stage_nodes.push(*node_id);
            }
        }
        let connected = split_connected_node_ids(&self.node).await;
        let unreachable_stage_nodes = unreachable_stage_nodes(
            &unavailable_stage_nodes,
            &connected,
            self.stage_liveness.lost(),
        );
        match self
            .request_local_fallback(reason, unavailable_stage_nodes, unreachable_stage_nodes)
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
                self.stage_liveness.clear();
                true
            }
            // The local load failed and the runtime loop ended with it.
            Ok(false) => false,
        }
    }

    /// After a local fallback, relaunch the split as soon as the eligible peers
    /// can carry a full plan again. The relaunch starts a new coordinator, so
    /// this one ends once the runtime loop accepts the request.
    async fn evaluate_return_to_split(&mut self, reason: &'static str) -> bool {
        let Some(stage_nodes) = self.viable_return(reason).await else {
            return true;
        };
        let event_tx = self.event_tx.clone();
        let model_ref = self.model_ref.clone();
        let attempt = return_after_drain(
            &event_tx,
            &model_ref,
            reason,
            RETURN_TO_SPLIT_DRAIN_TIMEOUT,
            stage_nodes,
            &mut CoordinatorReturnRecheck {
                coordinator: self,
                reason,
            },
        )
        .await;
        let (stage_nodes, requested) = match attempt {
            ReturnAttempt::NotViable => return true,
            ReturnAttempt::Unacknowledged(stage_nodes) => {
                // The local model serves on; back off as after a decline.
                self.return_retry
                    .record_decline(stage_nodes, Instant::now());
                return true;
            }
            ReturnAttempt::Requested(stage_nodes, requested) => (stage_nodes, requested),
        };
        if matches!(requested, Ok(false)) {
            self.return_retry
                .record_decline(stage_nodes, Instant::now());
        }
        self.keep_watching_after_return_request(reason, requested)
    }

    /// The stage nodes of a return to the split that can go ahead now: a plan
    /// with this node as stage 0 exists, it is not backing off after a
    /// decline, and a relaunch would elect this node. `None` otherwise.
    async fn viable_return(&mut self, reason: &'static str) -> Option<Vec<iroh::EndpointId>> {
        let local_capacity_override = split_replan_local_capacity_override(
            self.capacity_budget_bytes,
            self.pinned_gpu
                .as_ref()
                .map(|gpu| gpu.allocatable_vram_bytes()),
        );
        let snapshot = collect_split_participants(
            &self.node,
            &self.model_name,
            &self.model_ref,
            &self.runtime_profile,
            &self.package,
            local_capacity_override,
            self.local_source_required,
        )
        .await;
        // A relaunch plans with this node as stage 0, as the first split
        // start does; planning the return the same way keeps a plan that
        // would put stage 0 elsewhere from blocking the return for good.
        let candidate = self.replan_candidate(reason, &snapshot, &[], Some(self.node.id()))?;
        let stage_nodes = split_stage_node_signature(&candidate.generation.stages);
        if self.return_held_back(reason, &stage_nodes).await {
            return None;
        }
        tracing::info!(
            model_ref = self.model_ref,
            reason,
            participants = ?split_participant_labels(&snapshot.participants),
            "split peers are back after a local fallback; split relaunch is viable"
        );
        Some(stage_nodes)
    }

    /// Whether this return waits: the plan was just declined and is backing
    /// off, or a relaunch would elect another coordinator (recorded as a
    /// decline).
    async fn return_held_back(
        &mut self,
        reason: &'static str,
        stage_nodes: &[iroh::EndpointId],
    ) -> bool {
        if !self.return_retry.allows(stage_nodes, Instant::now()) {
            tracing::debug!(
                model_ref = self.model_ref,
                reason,
                "split relaunch onto the plan that was just declined is backing off"
            );
            return true;
        }
        if self.relaunch_would_elect_another(reason).await {
            self.return_retry
                .record_decline(stage_nodes.to_vec(), Instant::now());
            return true;
        }
        false
    }

    /// Whether a relaunch would elect another node coordinator; see
    /// [`relaunch_elects_another`]. Logs the reason the local model stays.
    async fn relaunch_would_elect_another(&self, reason: &'static str) -> bool {
        let membership = crate::runtime::local_package::collect_split_participant_membership(
            &self.node,
            &self.model_ref,
            &self.model_ref,
            self.local_source_required,
        )
        .await;
        let Some(elected) = relaunch_elects_another(self.node.id(), &membership.participants)
        else {
            return false;
        };
        tracing::info!(
            model_ref = self.model_ref,
            reason,
            elected = %elected.fmt_short(),
            "split peers are back, but a relaunch would elect another coordinator; keeping the local model"
        );
        true
    }

    /// Whether to keep coordinating after a return-to-split request.
    fn keep_watching_after_return_request(
        &self,
        reason: &'static str,
        requested: Result<bool>,
    ) -> bool {
        match requested {
            Ok(true) => false,
            Ok(false) => {
                // The relaunch did not start and the model is local again;
                // this coordinator is the only thing watching for peers.
                tracing::info!(
                    model_ref = self.model_ref,
                    reason,
                    "split relaunch did not start; model served locally again, still watching for split peers"
                );
                true
            }
            Err(err) => {
                // Only a runtime loop that has ended fails this request.
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    error = %err,
                    "failed to publish split relaunch request"
                );
                false
            }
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
        required_stage0: Option<iroh::EndpointId>,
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
        let planned = plan_runtime_slice_topology_with_resources_and_stage0(
            &topology_id,
            &self.model_ref,
            &self.package,
            planned_participants,
            &[],
            resources,
            required_stage0,
        )?;
        let stages = planned.stages.clone();
        let participants = split_participants_for_stages(planned_participants, &stages);
        anyhow::ensure!(
            split_stages_meet_minimum(&stages),
            "split runtime needs at least two stage participants"
        );
        let generation =
            SplitTopologyGeneration::new(topology_id, run_id, generation, participants, stages)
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
        let local_capacity = split_replan_local_capacity_override(
            self.capacity_budget_bytes,
            self.pinned_gpu
                .as_ref()
                .map(|gpu| gpu.allocatable_vram_bytes()),
        )
        .unwrap_or_else(|| self.node.vram_bytes());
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
    ) -> Result<()> {
        let previous = self.active.clone();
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
            capacity_budget_bytes: self.capacity_budget_bytes,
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
            let generation = candidate.generation;
            self.retire_generation(candidate, generation);
            anyhow::bail!("publish split topology candidate to runtime loop: receiver closed");
        }
        match ack_rx.await {
            Ok(SplitCoordinatorAck::Failed | SplitCoordinatorAck::Declined) => {
                let generation = candidate.generation;
                self.retire_generation(candidate, generation);
                anyhow::bail!("runtime loop ended before the split topology cutover");
            }
            Ok(SplitCoordinatorAck::Accepted) => {
                self.active = candidate;
                let stage_nodes: Vec<_> = self
                    .active
                    .stages
                    .iter()
                    .map(|stage| stage.node_id)
                    .collect();
                self.stage_liveness.retain_suspects(&stage_nodes);
                self.retire_generation(previous, self.active.generation);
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
                let generation = candidate.generation;
                self.retire_generation(candidate, generation);
                anyhow::bail!("runtime loop dropped split topology candidate ack");
            }
        }
    }

    async fn request_local_fallback(
        &mut self,
        reason: &'static str,
        unavailable_stage_nodes: Vec<iroh::EndpointId>,
        unreachable_stage_nodes: Vec<iroh::EndpointId>,
    ) -> Result<bool> {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        let event = SplitCoordinatorEvent::LocalFallback(SplitCoordinatorLocalFallbackEvent {
            reason,
            generation: self.active.generation,
            topology_id: self.active.topology_id.clone(),
            run_id: self.active.run_id.clone(),
            unavailable_stage_nodes,
            unreachable_stage_nodes,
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

/// The coordinator's return check, run again after a drain wait.
struct CoordinatorReturnRecheck<'a> {
    coordinator: &'a mut SplitTopologyCoordinator,
    reason: &'static str,
}

impl ReturnRecheck<Vec<iroh::EndpointId>> for CoordinatorReturnRecheck<'_> {
    fn recheck(
        &mut self,
    ) -> impl std::future::Future<Output = Option<Vec<iroh::EndpointId>>> + Send + '_ {
        self.coordinator.viable_return(self.reason)
    }
}

pub(super) fn split_replan_local_capacity_override(
    capacity_budget_bytes: Option<u64>,
    pinned_gpu_capacity_bytes: Option<u64>,
) -> Option<u64> {
    capacity_budget_bytes
        .filter(|bytes| *bytes > 0)
        .or(pinned_gpu_capacity_bytes)
}

fn split_candidate_stage0_is_local(
    local_node_id: iroh::EndpointId,
    candidate: &SplitTopologyGeneration,
) -> bool {
    candidate
        .stages
        .first()
        .is_some_and(|stage0| stage0.node_id == local_node_id)
}

/// Smallest predicted bottleneck improvement worth a cutover.
const AUTO_BALANCE_MIN_PREDICTED_GAIN: f64 = 0.10;

impl SplitTopologyCoordinator {
    /// Sample stage busy time and let the performance controller decide.
    async fn evaluate_auto_balance(&mut self) {
        if self.auto_balance.is_none() {
            return;
        }
        let Some(sample) = self.auto_balance_sample().await else {
            return;
        };
        let decision = match self.auto_balance.as_mut() {
            Some(controller) => controller.observe(sample),
            None => return,
        };
        match decision {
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
        } else {
            // The degraded candidate is still active. Keep the trial open so
            // the next sample can retry the rollback instead of cooling down
            // around a move that never completed.
            tracing::warn!(
                model_ref = self.model_ref,
                "auto-balance rollback cutover failed; keeping the trial open for the next sample"
            );
        }
    }

    /// Cumulative busy time per active stage plus stage-0 decode tokens.
    async fn auto_balance_sample(&self) -> Option<super::auto_balance::AutoBalanceSample> {
        let stage0 = skippy::stage0_compute_meter(&self.active.run_id)?.snapshot();
        let statuses = self.node.stage_runtime_statuses().await;
        let mut stages = self.active.stages.clone();
        stages.sort_by_key(|stage| stage.stage_index);
        let mut busy = Vec::with_capacity(stages.len());
        for stage in &stages {
            let busy_nanos = if stage.stage_index == 0 {
                stage0.busy_nanos
            } else {
                statuses
                    .iter()
                    .find(|status| {
                        status.run_id == self.active.run_id && status.stage_id == stage.stage_id
                    })?
                    .compute_busy_nanos
            };
            busy.push(super::auto_balance::StageBusy {
                layer_start: stage.layer_start,
                layer_end: stage.layer_end,
                weight_bytes: stage.parameter_bytes,
                busy_nanos,
            });
        }
        Some(super::auto_balance::AutoBalanceSample {
            at: Instant::now(),
            stages: busy,
            decode_tokens: stage0.decode_tokens,
        })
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
            self.ctx_size,
            self.slots,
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
        let gain = proposal.bottleneck_before_nanos as f64
            / proposal.bottleneck_after_nanos.max(1) as f64
            - 1.0;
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
        let target = proposal
            .boundaries
            .iter()
            .map(|(_, start, end)| (*start, *end))
            .collect::<Vec<_>>();
        let damped = super::auto_balance::damped_boundaries(&previous, &target);
        let next = stages
            .iter()
            .zip(&damped)
            .map(|(stage, (start, end))| (stage.node_id, *start, *end))
            .collect::<Vec<_>>();
        tracing::info!(
            model_ref = self.model_ref,
            next = ?damped,
            "auto-balance moving part of the way toward the proposed cut"
        );
        let moved = self
            .cut_over_to_boundaries("auto_balance_rebalance", next)
            .await;
        if let Some(controller) = self.auto_balance.as_mut() {
            if moved {
                controller.note_moved(measurement.decode_tokens_per_second, previous);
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
        let Some(lifecycle) = drain_for_cutover(&self.event_tx, &self.model_ref, reason).await
        else {
            return false;
        };
        let previous_run_id = self.active.run_id.clone();
        match self.load_and_publish_candidate(reason, candidate).await {
            Ok(()) => {
                skippy::forget_stage0_compute_meter(&previous_run_id);
                true
            }
            Err(error) => {
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    %error,
                    "auto-balance cutover load failed; resuming the current generation"
                );
                // Same generation: keep its in-flight count, so a request
                // that outlived the drain still holds the next one.
                let _ = lifecycle.lock().await.reopen_after_drain();
                false
            }
        }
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

pub(super) fn split_replan_decision_with_reason(
    active: &SplitTopologyGeneration,
    candidate: &SplitTopologyGeneration,
) -> (SplitReplanDecision, &'static str) {
    if split_active_stage_node_missing_from_participants(active, &candidate.participants) {
        return (
            SplitReplanDecision::Candidate,
            "active_stage_participant_missing",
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
    if split_stage_node_signature(&candidate.stages) != split_stage_node_signature(&active.stages)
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
        .copied()
        .filter(|participant| !unavailable_stage_nodes.contains(&participant.node_id))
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

pub(super) fn split_active_stage_node_missing_from_participants(
    active: &SplitTopologyGeneration,
    participants: &[SplitParticipant],
) -> bool {
    active.stages.iter().any(|stage| {
        participants
            .iter()
            .all(|participant| participant.node_id != stage.node_id)
    })
}

pub(super) async fn stop_split_generation(
    node: &mesh::Node,
    generation: &SplitTopologyGeneration,
    shutdown_generation: u64,
) {
    stop_split_generation_except(node, generation, shutdown_generation, &[]).await;
}

/// Stops every stage of `generation`. Stages on `unreachable` nodes get
/// their Stop on a background task (see [`dispatch_stage_stop`]) instead of
/// being waited for: a dead peer cannot ack it, and waiting out the stage
/// control timeout would hold a local fallback for that long. Their bridge
/// is still torn down here.
pub(super) async fn stop_split_generation_except(
    node: &mesh::Node,
    generation: &SplitTopologyGeneration,
    shutdown_generation: u64,
    unreachable: &[iroh::EndpointId],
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
    }
    for stage in generation.stages.iter().skip(1) {
        let stop = skippy::StageStopRequest {
            topology_id: generation.topology_id.clone(),
            run_id: generation.run_id.clone(),
            stage_id: stage.stage_id.clone(),
            shutdown_generation,
            coordinator_term: generation.coordinator_term,
        };
        let send = {
            let node = node.clone();
            let peer = stage.node_id;
            move || {
                let node = node.clone();
                let request = skippy::StageControlRequest::Stop(stop.clone());
                async move {
                    if peer == node.id() {
                        node.send_local_stage_control(request).await
                    } else {
                        node.send_stage_control(peer, request).await
                    }
                    .map(drop)
                }
            }
        };
        let result = dispatch_stage_stop(
            stage_stop_dispatch(stage.node_id, node.id(), unreachable),
            send,
        )
        .await;
        if let Some(Err(err)) = result {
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

/// Tries of a lost stage's background Stop.
pub(super) const LOST_STAGE_STOP_ATTEMPTS: u32 = 3;
/// Wait between two tries of a lost stage's background Stop. Each try can
/// itself wait out the 30 s stage control timeout, so the last one goes out
/// one to two minutes after the first.
pub(super) const LOST_STAGE_STOP_RETRY_AFTER: Duration = Duration::from_secs(30);

/// Sends one retired stage's Stop through `send` as `dispatch` says. Local
/// and answering stages are waited for and their result returned. A stage
/// on a lost node gets its Stop on its own task, tried up to
/// [`LOST_STAGE_STOP_ATTEMPTS`] times, and `None` is returned at once: a
/// node that was only slow, or that comes back after the first try timed
/// out, still removes the stage instead of keeping it loaded.
pub(super) async fn dispatch_stage_stop<S, F>(
    dispatch: StageStopDispatch,
    send: S,
) -> Option<Result<()>>
where
    S: Fn() -> F + Send + 'static,
    F: std::future::Future<Output = Result<()>> + Send + 'static,
{
    match dispatch {
        StageStopDispatch::Local | StageStopDispatch::Remote => Some(send().await),
        StageStopDispatch::Background => {
            tokio::spawn(async move {
                for attempt in 1..=LOST_STAGE_STOP_ATTEMPTS {
                    match send().await {
                        Ok(()) => return,
                        Err(err) => tracing::debug!(
                            attempt,
                            error = %err,
                            "background stop of a lost split stage did not complete"
                        ),
                    }
                    if attempt < LOST_STAGE_STOP_ATTEMPTS {
                        tokio::time::sleep(LOST_STAGE_STOP_RETRY_AFTER).await;
                    }
                }
            });
            None
        }
    }
}

/// How a retired stage's Stop is sent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StageStopDispatch {
    /// The stage runs on this node.
    Local,
    /// A peer that answers: wait for its Stop.
    Remote,
    /// A peer declared lost: send its Stop without waiting for it.
    Background,
}

pub(super) fn stage_stop_dispatch(
    stage_node: iroh::EndpointId,
    local: iroh::EndpointId,
    unreachable: &[iroh::EndpointId],
) -> StageStopDispatch {
    if stage_node == local {
        StageStopDispatch::Local
    } else if unreachable.contains(&stage_node) {
        StageStopDispatch::Background
    } else {
        StageStopDispatch::Remote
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
