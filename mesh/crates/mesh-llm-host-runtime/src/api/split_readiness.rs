use super::MeshApi;
use super::status::{ModelTargetCapacityAdvicePayload, ModelTargetCapacityAdviceState};
use crate::mesh::{NodeRole, PeerInfo, SplitStagePathSnapshot};
use mesh_llm_skippy_adapter::local_gguf::is_local_gguf_ref;
use serde::Serialize;
use std::path::Path;

const MIN_SPLIT_PARTICIPANTS: usize = 2;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SplitReadinessInput {
    pub(crate) model_ref: String,
    pub(crate) local: SplitReadinessNodeInput,
    pub(crate) peers: Vec<SplitReadinessNodeInput>,
    pub(crate) capacity_advice: Option<ModelTargetCapacityAdvicePayload>,
    pub(crate) active_topology_count: usize,
    pub(crate) active_stage_count: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SplitReadinessNodeInput {
    pub(crate) node_id: String,
    pub(crate) short_node_id: String,
    pub(crate) source: SplitReadinessNodeSource,
    pub(crate) role: SplitReadinessNodeRole,
    pub(crate) vram_bytes: u64,
    pub(crate) requested_models: Vec<String>,
    pub(crate) explicit_model_interests: Vec<String>,
    pub(crate) serving_models: Vec<String>,
    pub(crate) hosted_models: Vec<String>,
    pub(crate) available_models: Vec<String>,
    pub(crate) model_source: Option<String>,
    pub(crate) stage_protocol_generation_supported: bool,
    pub(crate) artifact_transfer_supported: bool,
    /// The peer advertises `runtime.peer_model_downloads = false`.
    pub(crate) refuses_peer_model_downloads: bool,
    /// The operator blocked this peer (or holds a plugin's block). Split
    /// stages receive the user's content, so a blocked peer is never a
    /// candidate.
    pub(crate) blocked: bool,
    /// The peer's host is in use and its activity policy pauses remote work.
    pub(crate) paused: bool,
    pub(crate) unavailable_channel_models: Vec<String>,
    pub(crate) stage_path: SplitStagePathSnapshot,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SplitReadinessNodeSource {
    Local,
    Peer,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SplitReadinessNodeRole {
    Worker,
    Host,
    Client,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SplitReadinessVerdict {
    Ready,
    WaitingForPeers,
    InsufficientCapacity,
    UnknownModelSize,
    NoModel,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct SplitReadinessReport {
    pub(crate) model_ref: String,
    pub(crate) verdict: SplitReadinessVerdict,
    pub(crate) participant_count: usize,
    pub(crate) exclusion_count: usize,
    pub(crate) active_topology_count: usize,
    pub(crate) active_stage_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) capacity_advice: Option<ModelTargetCapacityAdvicePayload>,
    pub(crate) participants: Vec<SplitReadinessParticipant>,
    pub(crate) exclusions: Vec<SplitReadinessExclusion>,
    pub(crate) blockers: Vec<SplitReadinessBlocker>,
    pub(crate) recommendations: Vec<String>,
    /// What `--strategy` composed on this node, and what it deferred on.
    ///
    /// #2112 scoped a resolved-plan report "at startup and in `mesh-llm doctor
    /// split`" and only the startup half was built, which left the composition
    /// visible solely in a `tracing::info!` nobody looking at a slow split
    /// would think to read. Absent when no strategy was named.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) serving_strategy: Option<crate::api::status::ServingStrategyPayload>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct SplitReadinessParticipant {
    pub(crate) node_id: String,
    pub(crate) short_node_id: String,
    pub(crate) source: SplitReadinessNodeSource,
    pub(crate) role: SplitReadinessNodeRole,
    pub(crate) vram_bytes: u64,
    pub(crate) artifact_transfer_supported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rtt_ms: Option<u32>,
    pub(crate) model_source_state: &'static str,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct SplitReadinessExclusion {
    pub(crate) node_id: String,
    pub(crate) short_node_id: String,
    pub(crate) source: SplitReadinessNodeSource,
    pub(crate) role: SplitReadinessNodeRole,
    pub(crate) reason: &'static str,
    pub(crate) recommendation: &'static str,
    pub(crate) vram_bytes: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct SplitReadinessBlocker {
    pub(crate) reason: &'static str,
    pub(crate) count: usize,
    pub(crate) short_node_ids: Vec<String>,
    pub(crate) recommendation: &'static str,
}

impl MeshApi {
    pub(crate) async fn split_readiness_report(&self, model_ref: &str) -> SplitReadinessReport {
        let node = self.inner.lock().await.node.clone();
        let served_name = served_name_of_file(&node, Path::new(model_ref)).await;
        let model_ref = served_name.as_deref().unwrap_or(model_ref);
        let model_target_lookup = self.model_target_lookup().await;
        let capacity_advice = model_target_lookup
            .target_by_model_ref(model_ref)
            .or_else(|| model_target_lookup.target_by_model_name(model_ref))
            .map(|target| target.capacity_advice.clone());

        let role = node.role().await;
        let local = SplitReadinessNodeInput {
            node_id: node.id().to_string(),
            short_node_id: node.id().fmt_short().to_string(),
            source: SplitReadinessNodeSource::Local,
            role: split_node_role(&role),
            vram_bytes: node.vram_bytes(),
            requested_models: node.requested_models().await,
            explicit_model_interests: node.explicit_model_interests().await,
            serving_models: node.serving_models().await,
            hosted_models: node.hosted_models().await,
            available_models: local_available_models(&node, model_ref).await,
            model_source: None,
            stage_protocol_generation_supported: true,
            artifact_transfer_supported: true,
            refuses_peer_model_downloads: false,
            blocked: false,
            paused: false,
            unavailable_channel_models: Vec::new(),
            stage_path: SplitStagePathSnapshot::unknown(),
        };
        let mut peers = Vec::new();
        let blocked_now_ms = crate::network::peer_blocks::now_ms();
        for peer in node.peers().await {
            let blocked = node.peer_blocks.is_blocked(&peer.id, blocked_now_ms);
            let stage_path = node.split_stage_path_snapshot(peer.id).await;
            let supported = node
                .supported_model_channels(std::slice::from_ref(&peer))
                .await;
            let unavailable = peer
                .served_model_descriptors
                .iter()
                .filter(|d| d.requires.iter().any(|ch| !supported.contains(&ch.channel)))
                .map(|d| {
                    crate::mesh::public_model_id_for_routable_model(&peer, &d.identity.model_name)
                })
                .collect();
            let mut input = peer_readiness_input(peer, stage_path, blocked);
            input.unavailable_channel_models = unavailable;
            peers.push(input);
        }
        let active_topology_count = node.stage_topologies().await.len();
        let active_stage_count = node
            .stage_runtime_statuses()
            .await
            .into_iter()
            .filter(|status| status.model_id == model_ref)
            .count();

        build_split_readiness_report(SplitReadinessInput {
            model_ref: model_ref.to_string(),
            local,
            peers,
            capacity_advice,
            active_topology_count,
            active_stage_count,
        })
    }
}

/// The name this node serves the file at `path` under. `serve --model` takes a path, but nodes
/// know the model by this name only. The path comes from a request: compare it, never open it.
/// It has to be the one `canonicalize` gives, which on Windows starts with `\\?\`.
async fn served_name_of_file(node: &crate::mesh::Node, path: &Path) -> Option<String> {
    if !path.is_absolute() {
        return None;
    }
    let mut names = node.serving_models().await;
    names.extend(node.requested_models().await);
    names.into_iter().find(|name| {
        crate::models::served_model_path(name)
            .canonicalize()
            .is_ok_and(|served| served == path)
    })
}

/// The models on this node's disk. A hashed local GGUF is listed by its content name only,
/// but still loads by its path name, so that name counts as well.
async fn local_available_models(node: &crate::mesh::Node, model_ref: &str) -> Vec<String> {
    let mut available = node.available_models().await;
    let listed = crate::models::local::listed_model_ref(model_ref.to_string());
    if listed != model_ref && available.contains(&listed) {
        available.push(model_ref.to_string());
    }
    available
}

pub(crate) fn build_split_readiness_report(input: SplitReadinessInput) -> SplitReadinessReport {
    let mut participants = Vec::new();
    let mut exclusions = Vec::new();
    for node in std::iter::once(input.local).chain(input.peers) {
        match split_node_exclusion_reason(&input.model_ref, &node) {
            Some(reason) => exclusions.push(split_exclusion(node, reason)),
            None => participants.push(split_participant(&input.model_ref, node)),
        }
    }
    let capacity_advice =
        participant_capacity_advice(input.capacity_advice, participants.as_slice());
    let verdict = split_readiness_verdict(
        &input.model_ref,
        participants.len(),
        capacity_advice.as_ref(),
    );
    let blockers = split_readiness_blockers(
        &exclusions,
        verdict,
        capacity_advice.as_ref(),
        &participants,
    );
    let recommendations = split_readiness_recommendations(&input.model_ref, verdict, &exclusions);
    SplitReadinessReport {
        model_ref: input.model_ref,
        verdict,
        participant_count: participants.len(),
        exclusion_count: exclusions.len(),
        active_topology_count: input.active_topology_count,
        active_stage_count: input.active_stage_count,
        capacity_advice,
        participants,
        exclusions,
        blockers,
        recommendations,
        serving_strategy: crate::api::status::build_serving_strategy_payload(),
    }
}

fn peer_readiness_input(
    peer: PeerInfo,
    stage_path: SplitStagePathSnapshot,
    blocked: bool,
) -> SplitReadinessNodeInput {
    let paused = peer.is_paused_for_remote_work();
    SplitReadinessNodeInput {
        node_id: peer.id.to_string(),
        short_node_id: peer.id.fmt_short().to_string(),
        source: SplitReadinessNodeSource::Peer,
        role: split_node_role(&peer.role),
        vram_bytes: peer.vram_bytes,
        requested_models: peer.requested_models,
        explicit_model_interests: peer.explicit_model_interests,
        serving_models: peer.serving_models,
        hosted_models: peer.hosted_models,
        available_models: peer.available_models,
        model_source: peer.model_source,
        stage_protocol_generation_supported: peer.stage_protocol_generation_supported,
        artifact_transfer_supported: peer.artifact_transfer_supported,
        refuses_peer_model_downloads: peer.refuses_peer_model_downloads,
        blocked,
        paused,
        unavailable_channel_models: Vec::new(),
        stage_path,
    }
}

fn split_node_role(role: &NodeRole) -> SplitReadinessNodeRole {
    match role {
        NodeRole::Worker => SplitReadinessNodeRole::Worker,
        NodeRole::Host { .. } => SplitReadinessNodeRole::Host,
        NodeRole::Client => SplitReadinessNodeRole::Client,
    }
}

fn split_node_exclusion_reason(
    model_ref: &str,
    node: &SplitReadinessNodeInput,
) -> Option<SplitReadinessExclusionReason> {
    if node
        .unavailable_channel_models
        .iter()
        .any(|m| model_matches(m, model_ref))
    {
        return Some(SplitReadinessExclusionReason::RequiresChannel);
    }
    if node.blocked {
        return Some(SplitReadinessExclusionReason::Blocked);
    }
    if node.role == SplitReadinessNodeRole::Client {
        return Some(SplitReadinessExclusionReason::Client);
    }
    if node.vram_bytes == 0 {
        return Some(SplitReadinessExclusionReason::MissingVram);
    }
    if !node_wants_model(model_ref, node) {
        return Some(SplitReadinessExclusionReason::MissingModelInterest);
    }
    if !node.stage_protocol_generation_supported {
        return Some(SplitReadinessExclusionReason::StageProtocolGeneration);
    }
    if node.source == SplitReadinessNodeSource::Peer
        && let Some(reason) = split_stage_source_exclusion_reason(model_ref, node)
    {
        return Some(reason);
    }
    // Last: a paused peer could take a stage but for the pause.
    if node.paused {
        return Some(SplitReadinessExclusionReason::HostPaused);
    }
    None
}

fn split_participant(model_ref: &str, node: SplitReadinessNodeInput) -> SplitReadinessParticipant {
    let model_source_state = model_source_state(model_ref, &node);
    SplitReadinessParticipant {
        node_id: node.node_id,
        short_node_id: node.short_node_id,
        source: node.source,
        role: node.role,
        vram_bytes: node.vram_bytes,
        artifact_transfer_supported: node.artifact_transfer_supported,
        rtt_ms: node.stage_path.rtt_ms,
        model_source_state,
    }
}

fn split_exclusion(
    node: SplitReadinessNodeInput,
    reason: SplitReadinessExclusionReason,
) -> SplitReadinessExclusion {
    SplitReadinessExclusion {
        node_id: node.node_id,
        short_node_id: node.short_node_id,
        source: node.source,
        role: node.role,
        reason: reason.as_str(),
        recommendation: reason.recommendation(),
        vram_bytes: node.vram_bytes,
    }
}

fn split_readiness_verdict(
    model_ref: &str,
    participant_count: usize,
    capacity_advice: Option<&ModelTargetCapacityAdvicePayload>,
) -> SplitReadinessVerdict {
    if model_ref.trim().is_empty() {
        return SplitReadinessVerdict::NoModel;
    }
    if participant_count < MIN_SPLIT_PARTICIPANTS {
        return SplitReadinessVerdict::WaitingForPeers;
    }
    let Some(capacity_advice) = capacity_advice else {
        return SplitReadinessVerdict::UnknownModelSize;
    };
    match capacity_advice.state {
        ModelTargetCapacityAdviceState::InsufficientCapacity
        | ModelTargetCapacityAdviceState::UnknownCapacity
        | ModelTargetCapacityAdviceState::NoEligibleHosts => {
            SplitReadinessVerdict::InsufficientCapacity
        }
        ModelTargetCapacityAdviceState::UnknownModelSize => SplitReadinessVerdict::UnknownModelSize,
        _ => SplitReadinessVerdict::Ready,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SplitReadinessCapacitySummary {
    best_single_node_capacity_bytes: Option<u64>,
    aggregate_capacity_bytes: u64,
    eligible_node_count: usize,
}

fn participant_capacity_advice(
    capacity_advice: Option<ModelTargetCapacityAdvicePayload>,
    participants: &[SplitReadinessParticipant],
) -> Option<ModelTargetCapacityAdvicePayload> {
    let mut advice = capacity_advice?;
    let summary = participant_capacity_summary(participants);
    advice.best_single_node_capacity_bytes = summary.best_single_node_capacity_bytes;
    advice.aggregate_capacity_bytes = summary.aggregate_capacity_bytes;
    advice.eligible_node_count = summary.eligible_node_count;
    advice.excluded_client_node_count = 0;
    advice.missing_capacity_node_count = 0;

    if advice.state == ModelTargetCapacityAdviceState::AlreadyServing {
        return Some(advice);
    }

    let Some(required_bytes) = advice.required_bytes else {
        advice.state = ModelTargetCapacityAdviceState::UnknownModelSize;
        advice.reason = "model_size_unknown";
        advice.shortfall_bytes = None;
        return Some(advice);
    };

    advice.state =
        participant_capacity_state(required_bytes, advice.split_capable == Some(true), summary);
    advice.reason = participant_capacity_reason(advice.state);
    advice.shortfall_bytes =
        participant_capacity_shortfall(required_bytes, advice.split_capable == Some(true), summary);
    Some(advice)
}

fn participant_capacity_summary(
    participants: &[SplitReadinessParticipant],
) -> SplitReadinessCapacitySummary {
    let mut aggregate_capacity_bytes = 0_u64;
    let mut best_single_node_capacity_bytes: Option<u64> = None;
    for participant in participants {
        aggregate_capacity_bytes = aggregate_capacity_bytes.saturating_add(participant.vram_bytes);
        best_single_node_capacity_bytes = Some(
            best_single_node_capacity_bytes
                .unwrap_or_default()
                .max(participant.vram_bytes),
        );
    }
    SplitReadinessCapacitySummary {
        best_single_node_capacity_bytes,
        aggregate_capacity_bytes,
        eligible_node_count: participants.len(),
    }
}

fn participant_capacity_state(
    required_bytes: u64,
    split_capable: bool,
    summary: SplitReadinessCapacitySummary,
) -> ModelTargetCapacityAdviceState {
    if summary.eligible_node_count == 0 {
        return ModelTargetCapacityAdviceState::NoEligibleHosts;
    }
    if summary
        .best_single_node_capacity_bytes
        .is_some_and(|capacity| capacity >= required_bytes)
    {
        return ModelTargetCapacityAdviceState::SingleNodeFit;
    }
    if split_capable
        && summary.eligible_node_count >= MIN_SPLIT_PARTICIPANTS
        && summary.aggregate_capacity_bytes >= required_bytes
    {
        return ModelTargetCapacityAdviceState::SplitCandidate;
    }
    ModelTargetCapacityAdviceState::InsufficientCapacity
}

const fn participant_capacity_reason(state: ModelTargetCapacityAdviceState) -> &'static str {
    match state {
        ModelTargetCapacityAdviceState::AlreadyServing => "already_serving",
        ModelTargetCapacityAdviceState::SingleNodeFit => "single_node_capacity_available",
        ModelTargetCapacityAdviceState::SplitCandidate => "aggregate_split_capacity_available",
        ModelTargetCapacityAdviceState::InsufficientCapacity => {
            "participant_split_capacity_insufficient"
        }
        ModelTargetCapacityAdviceState::UnknownModelSize => "model_size_unknown",
        ModelTargetCapacityAdviceState::UnknownCapacity => "capacity_unknown",
        ModelTargetCapacityAdviceState::NoEligibleHosts => "no_worker_or_host_capacity",
    }
}

fn participant_capacity_shortfall(
    required_bytes: u64,
    split_capable: bool,
    summary: SplitReadinessCapacitySummary,
) -> Option<u64> {
    let comparable_capacity = if split_capable && summary.eligible_node_count >= 2 {
        summary.aggregate_capacity_bytes
    } else {
        summary.best_single_node_capacity_bytes.unwrap_or_default()
    };
    let shortfall = required_bytes.saturating_sub(comparable_capacity);
    (shortfall > 0).then_some(shortfall)
}

fn split_readiness_recommendations(
    model_ref: &str,
    verdict: SplitReadinessVerdict,
    exclusions: &[SplitReadinessExclusion],
) -> Vec<String> {
    let mut recommendations = Vec::new();
    if verdict == SplitReadinessVerdict::WaitingForPeers {
        // Another node can't look up the name of a local file.
        let model = if is_local_gguf_ref(model_ref) {
            "<its own copy of the same GGUF file>"
        } else {
            model_ref
        };
        recommendations.push(format!(
            "Start at least one more worker/host with --model {model} --split and join it to this mesh."
        ));
        recommendations.push(
            "When testing multiple nodes on one machine, use distinct --port, --console, and --bind-port values for every process."
                .to_string(),
        );
    }
    if exclusions
        .iter()
        .any(|item| item.reason == SplitReadinessExclusionReason::StageProtocolGeneration.as_str())
    {
        recommendations.push(
            "Upgrade excluded peers so they advertise current stage protocol support.".to_string(),
        );
    }
    if exclusions
        .iter()
        .any(|item| item.reason == SplitReadinessExclusionReason::MissingVram.as_str())
    {
        recommendations.push(
            "Run mesh-llm gpus on excluded peers and check backend/device visibility before attempting split serving."
                .to_string(),
        );
    }
    if exclusions
        .iter()
        .any(|item| item.reason == SplitReadinessExclusionReason::MissingModelSource.as_str())
    {
        recommendations.push(
            "Start excluded peers with a resolvable package source or wait until stage inventory can prove the package is available before retrying split serving."
                .to_string(),
        );
    }
    if exclusions
        .iter()
        .any(|item| item.reason == SplitReadinessExclusionReason::StageControlUnreachable.as_str())
    {
        recommendations.push(
            "Check excluded peer runtime logs and stage-control connectivity; preflight passed but inventory/control did not return usable data."
                .to_string(),
        );
    }
    if exclusions.iter().any(|item| {
        item.reason == SplitReadinessExclusionReason::ArtifactTransferUnavailable.as_str()
    }) {
        recommendations.push(
            "Enable artifact transfer, use an HF-resolvable package, or choose peers that already have the requested package cached."
                .to_string(),
        );
    }
    if exclusions
        .iter()
        .any(|item| item.reason == SplitReadinessExclusionReason::StageInventoryEmpty.as_str())
    {
        recommendations.push(
            "Wait for stage inventory refresh or prepare the requested package on excluded peers."
                .to_string(),
        );
    }
    if exclusions
        .iter()
        .any(|item| item.reason == SplitReadinessExclusionReason::PackageManifestMismatch.as_str())
    {
        recommendations.push(
            "Refresh stale layer packages so excluded peers advertise the package manifest requested by this split."
                .to_string(),
        );
    }
    if verdict == SplitReadinessVerdict::InsufficientCapacity {
        recommendations.push(
            "Add split-capable workers with enough aggregate VRAM, lower the requested context, or choose a smaller package before retrying split serving."
                .to_string(),
        );
    }
    recommendations
}

fn split_readiness_blockers(
    exclusions: &[SplitReadinessExclusion],
    verdict: SplitReadinessVerdict,
    capacity_advice: Option<&ModelTargetCapacityAdvicePayload>,
    participants: &[SplitReadinessParticipant],
) -> Vec<SplitReadinessBlocker> {
    let mut blockers = split_readiness_exclusion_reason_order()
        .into_iter()
        .filter_map(|reason| split_readiness_blocker(exclusions, reason))
        .collect::<Vec<_>>();
    if let Some(blocker) = split_capacity_shortfall_blocker(verdict, capacity_advice, participants)
    {
        blockers.push(blocker);
    }
    blockers.sort_by(|left, right| {
        right
            .count
            .cmp(&left.count)
            .then_with(|| blocker_rank(left.reason).cmp(&blocker_rank(right.reason)))
    });
    blockers
}

fn split_readiness_blocker(
    exclusions: &[SplitReadinessExclusion],
    reason: SplitReadinessExclusionReason,
) -> Option<SplitReadinessBlocker> {
    let matching = exclusions
        .iter()
        .filter(|item| item.reason == reason.as_str())
        .collect::<Vec<_>>();
    if matching.is_empty() {
        return None;
    }
    Some(SplitReadinessBlocker {
        reason: reason.as_str(),
        count: matching.len(),
        short_node_ids: matching
            .into_iter()
            .map(|item| item.short_node_id.clone())
            .collect(),
        recommendation: reason.recommendation(),
    })
}

fn split_capacity_shortfall_blocker(
    verdict: SplitReadinessVerdict,
    capacity_advice: Option<&ModelTargetCapacityAdvicePayload>,
    participants: &[SplitReadinessParticipant],
) -> Option<SplitReadinessBlocker> {
    if verdict != SplitReadinessVerdict::InsufficientCapacity {
        return None;
    }
    let advice = capacity_advice?;
    if !matches!(
        advice.state,
        ModelTargetCapacityAdviceState::InsufficientCapacity
            | ModelTargetCapacityAdviceState::NoEligibleHosts
            | ModelTargetCapacityAdviceState::UnknownCapacity
    ) {
        return None;
    }
    Some(SplitReadinessBlocker {
        reason: "split_capacity_shortfall",
        count: participants.len(),
        short_node_ids: participants
            .iter()
            .map(|participant| participant.short_node_id.clone())
            .collect(),
        recommendation: "Add split-capable workers with enough aggregate VRAM, lower the requested context, or choose a smaller package before retrying split serving.",
    })
}

const fn split_readiness_exclusion_reason_order() -> [SplitReadinessExclusionReason; 13] {
    [
        SplitReadinessExclusionReason::Blocked,
        SplitReadinessExclusionReason::RequiresChannel,
        SplitReadinessExclusionReason::StageControlUnreachable,
        SplitReadinessExclusionReason::PackageManifestMismatch,
        SplitReadinessExclusionReason::PeerModelDownloadsRefused,
        SplitReadinessExclusionReason::ArtifactTransferUnavailable,
        SplitReadinessExclusionReason::StageInventoryEmpty,
        SplitReadinessExclusionReason::MissingModelSource,
        SplitReadinessExclusionReason::StageProtocolGeneration,
        SplitReadinessExclusionReason::HostPaused,
        SplitReadinessExclusionReason::MissingVram,
        SplitReadinessExclusionReason::MissingModelInterest,
        SplitReadinessExclusionReason::Client,
    ]
}

fn blocker_rank(reason: &str) -> usize {
    if reason == "split_capacity_shortfall" {
        return 0;
    }
    split_readiness_exclusion_reason_order()
        .iter()
        .position(|candidate| candidate.as_str() == reason)
        .unwrap_or(usize::MAX)
}

fn node_wants_model(model_ref: &str, node: &SplitReadinessNodeInput) -> bool {
    [
        node.requested_models.as_slice(),
        node.explicit_model_interests.as_slice(),
        node.serving_models.as_slice(),
        node.hosted_models.as_slice(),
        node.available_models.as_slice(),
    ]
    .into_iter()
    .flatten()
    .any(|candidate| model_matches(candidate, model_ref))
        || node
            .model_source
            .as_deref()
            .is_some_and(|candidate| model_matches(candidate, model_ref))
}

fn model_source_state(model_ref: &str, node: &SplitReadinessNodeInput) -> &'static str {
    if node
        .model_source
        .as_deref()
        .is_some_and(|source| !source.trim().is_empty())
    {
        return "declared";
    }
    if node
        .serving_models
        .iter()
        .chain(node.hosted_models.iter())
        .any(|candidate| model_matches(candidate, model_ref))
    {
        return "serving";
    }
    if node
        .available_models
        .iter()
        .any(|candidate| model_matches(candidate, model_ref))
    {
        return "available";
    }
    if node.artifact_transfer_supported {
        return "transfer_supported";
    }
    "unknown"
}

fn node_has_stage_source(model_ref: &str, node: &SplitReadinessNodeInput) -> bool {
    matches!(
        model_source_state(model_ref, node),
        "declared" | "serving" | "available"
    )
}

fn split_stage_source_exclusion_reason(
    model_ref: &str,
    node: &SplitReadinessNodeInput,
) -> Option<SplitReadinessExclusionReason> {
    // A declared model source does not name the model, so it cannot show that
    // a refusing peer has this one on disk. Only serving or advertising it can.
    if node.refuses_peer_model_downloads && !node_advertises_model(model_ref, node) {
        return Some(SplitReadinessExclusionReason::PeerModelDownloadsRefused);
    }
    if node_has_stage_source(model_ref, node) {
        return None;
    }
    if node_has_package_manifest_mismatch_signal(model_ref, node) {
        return Some(SplitReadinessExclusionReason::PackageManifestMismatch);
    }
    if !node.artifact_transfer_supported {
        return Some(SplitReadinessExclusionReason::ArtifactTransferUnavailable);
    }
    if node_has_stage_inventory_surface(node) {
        return Some(SplitReadinessExclusionReason::StageInventoryEmpty);
    }
    Some(SplitReadinessExclusionReason::MissingModelSource)
}

fn node_advertises_model(model_ref: &str, node: &SplitReadinessNodeInput) -> bool {
    node.serving_models
        .iter()
        .chain(node.hosted_models.iter())
        .chain(node.available_models.iter())
        .any(|candidate| model_matches(candidate, model_ref))
}

fn node_has_package_manifest_mismatch_signal(
    model_ref: &str,
    node: &SplitReadinessNodeInput,
) -> bool {
    node.model_source
        .as_deref()
        .is_some_and(|source| non_matching_model_signal(source, model_ref))
        || node
            .serving_models
            .iter()
            .chain(node.hosted_models.iter())
            .chain(node.available_models.iter())
            .any(|candidate| non_matching_model_signal(candidate, model_ref))
}

fn node_has_stage_inventory_surface(node: &SplitReadinessNodeInput) -> bool {
    node.artifact_transfer_supported
        || node
            .model_source
            .as_deref()
            .is_some_and(|source| !source.trim().is_empty())
        || node
            .serving_models
            .iter()
            .chain(node.hosted_models.iter())
            .chain(node.available_models.iter())
            .any(|candidate| !candidate.trim().is_empty())
}

fn non_matching_model_signal(candidate: &str, model_ref: &str) -> bool {
    !candidate.trim().is_empty() && !model_matches(candidate, model_ref)
}

fn model_matches(candidate: &str, model_ref: &str) -> bool {
    let candidate = candidate.trim();
    let model_ref = model_ref.trim();
    if candidate.eq_ignore_ascii_case(model_ref) {
        return true;
    }
    let candidate_base = candidate.rsplit('/').next().unwrap_or(candidate);
    let model_base = model_ref.rsplit('/').next().unwrap_or(model_ref);
    candidate_base.eq_ignore_ascii_case(model_base)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SplitReadinessExclusionReason {
    Blocked,
    RequiresChannel,
    Client,
    HostPaused,
    MissingVram,
    MissingModelInterest,
    StageProtocolGeneration,
    StageControlUnreachable,
    ArtifactTransferUnavailable,
    StageInventoryEmpty,
    PackageManifestMismatch,
    MissingModelSource,
    PeerModelDownloadsRefused,
}

impl SplitReadinessExclusionReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Blocked => "blocked",
            Self::RequiresChannel => "requires_channel",
            Self::Client => "client",
            Self::HostPaused => "host_paused",
            Self::MissingVram => "missing_vram",
            Self::MissingModelInterest => "missing_model_interest",
            Self::StageProtocolGeneration => "stage_protocol_generation",
            Self::StageControlUnreachable => "stage_control_unreachable",
            Self::ArtifactTransferUnavailable => "artifact_transfer_unavailable",
            Self::StageInventoryEmpty => "stage_inventory_empty",
            Self::PackageManifestMismatch => "package_manifest_mismatch",
            Self::MissingModelSource => "missing_model_source",
            Self::PeerModelDownloadsRefused => "peer_model_downloads_refused",
        }
    }

    const fn recommendation(self) -> &'static str {
        match self {
            Self::RequiresChannel => "A required plugin channel is unavailable locally",
            Self::Blocked => {
                "Unblock this peer, or remove the plugin block, to let it join split serving."
            }
            Self::Client => "Run this peer in serve mode if it should contribute compute.",
            Self::HostPaused => {
                "This peer is paused because its host is in use. It can take a stage again once the host is idle."
            }
            Self::MissingVram => {
                "This peer offers no memory. Without a GPU, start it with --max-vram <GB>. With one, check that its backend is detected."
            }
            Self::MissingModelInterest => {
                "Start the peer with the same --model value or add explicit model interest."
            }
            Self::StageProtocolGeneration => {
                "Upgrade this peer; its stage protocol generation is too old for split serving."
            }
            Self::StageControlUnreachable => {
                "Check stage-control connectivity and peer runtime logs before retrying."
            }
            Self::ArtifactTransferUnavailable => {
                "Enable artifact transfer, use an HF-resolvable package, or choose a peer with the package already cached."
            }
            Self::StageInventoryEmpty => {
                "Wait for inventory refresh or prepare the requested package on this peer."
            }
            Self::PackageManifestMismatch => {
                "Refresh stale layer packages so this peer advertises the requested package manifest."
            }
            Self::MissingModelSource => {
                "Ensure this peer can resolve or inventory the layer package before split serving."
            }
            Self::PeerModelDownloadsRefused => {
                "This peer refuses peer model downloads. Download the model on it first, or turn runtime.peer_model_downloads back on."
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::status::{ModelTargetCapacityAdvicePayload, ModelTargetCapacityAdviceState};

    fn advice(state: ModelTargetCapacityAdviceState) -> ModelTargetCapacityAdvicePayload {
        ModelTargetCapacityAdvicePayload {
            state,
            reason: "test",
            required_bytes: Some(10_000_000_000),
            best_single_node_capacity_bytes: Some(6_000_000_000),
            aggregate_capacity_bytes: 12_000_000_000,
            shortfall_bytes: None,
            eligible_node_count: 2,
            missing_capacity_node_count: 0,
            excluded_client_node_count: 0,
            split_capable: Some(true),
        }
    }

    fn node(
        id: &str,
        role: SplitReadinessNodeRole,
        requested_models: &[&str],
    ) -> SplitReadinessNodeInput {
        SplitReadinessNodeInput {
            node_id: id.to_string(),
            short_node_id: id.chars().take(8).collect(),
            source: SplitReadinessNodeSource::Peer,
            role,
            vram_bytes: 8_000_000_000,
            requested_models: requested_models
                .iter()
                .map(|value| value.to_string())
                .collect(),
            explicit_model_interests: Vec::new(),
            serving_models: Vec::new(),
            hosted_models: Vec::new(),
            available_models: Vec::new(),
            model_source: None,
            stage_protocol_generation_supported: true,
            artifact_transfer_supported: true,
            refuses_peer_model_downloads: false,
            blocked: false,
            paused: false,
            unavailable_channel_models: Vec::new(),
            stage_path: crate::mesh::SplitStagePathSnapshot::direct(Some(4)),
        }
    }

    fn local_node(requested_models: &[&str]) -> SplitReadinessNodeInput {
        let mut local = node(
            "local00000000000000000000000000000000",
            SplitReadinessNodeRole::Host,
            requested_models,
        );
        local.source = SplitReadinessNodeSource::Local;
        local.stage_path = crate::mesh::SplitStagePathSnapshot::unknown();
        local
    }

    #[tokio::test]
    async fn a_served_file_is_diagnosed_by_its_path() {
        let node = crate::mesh::Node::new_for_tests(NodeRole::Worker)
            .await
            .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let [served, other] = ["served.gguf", "other.gguf"].map(|file| directory.path().join(file));
        std::fs::write(&served, b"GGUF").unwrap();
        std::fs::write(&other, b"GGUF").unwrap();
        let name = format!("local-gguf/sha256-{}", "5a".repeat(32));
        crate::models::remember_served_model_ref(&name, &served);
        let [served, other] = [served, other].map(|file| file.canonicalize().unwrap());

        assert_eq!(served_name_of_file(&node, &served).await, None);
        node.set_requested_models(vec![name.clone()]).await;
        assert_eq!(
            served_name_of_file(&node, &served).await,
            Some(name.clone())
        );
        assert_eq!(served_name_of_file(&node, &other).await, None);
        assert_eq!(served_name_of_file(&node, Path::new(&name)).await, None);
    }

    #[test]
    fn the_advice_never_names_a_local_file_by_its_digest() {
        let digest = "5a".repeat(32);
        let local = format!("local-gguf/sha256-{digest}");
        for (model_ref, shown) in [
            (local.as_str(), "same GGUF file"),
            ("org/model:Q4", "org/model:Q4"),
        ] {
            let advice = split_readiness_recommendations(
                model_ref,
                SplitReadinessVerdict::WaitingForPeers,
                &[],
            )
            .join("\n");
            assert!(advice.contains(shown), "{advice}");
            assert!(!advice.contains(&digest), "{advice}");
        }
    }

    #[test]
    fn split_readiness_waits_when_only_local_node_wants_model() {
        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![node(
                "peer000000000000000000000000000000000",
                SplitReadinessNodeRole::Worker,
                &[],
            )],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.verdict, SplitReadinessVerdict::WaitingForPeers);
        assert_eq!(report.participants.len(), 1);
        assert_eq!(report.exclusions[0].reason, "missing_model_interest");
        assert!(
            report
                .recommendations
                .iter()
                .any(|item| item.contains("--model meshllm/Qwen3-8B-Q4_K_M-layers"))
        );
    }

    #[test]
    fn split_readiness_names_a_paused_peer() {
        let model = "meshllm/Qwen3-8B-Q4_K_M-layers";
        let mut peer = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &[model],
        );
        peer.available_models = vec![model.to_string()];
        peer.paused = true;
        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: model.to_string(),
            local: local_node(&[model]),
            peers: vec![peer],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.verdict, SplitReadinessVerdict::WaitingForPeers);
        assert_eq!(report.exclusions[0].reason, "host_paused");
        assert!(
            report.exclusions[0]
                .recommendation
                .contains("its host is in use")
        );
    }

    #[test]
    fn split_readiness_is_ready_with_two_interested_stage_hosts() {
        let mut peer = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        peer.available_models = vec!["meshllm/Qwen3-8B-Q4_K_M-layers".to_string()];
        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![peer],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.verdict, SplitReadinessVerdict::Ready);
        assert_eq!(report.participants.len(), 2);
        assert!(report.exclusions.is_empty());
    }

    #[test]
    fn split_readiness_does_not_borrow_capacity_from_excluded_peer() {
        let mut local = local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]);
        local.vram_bytes = 4_000_000_000;
        let mut peer = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        peer.available_models = vec!["meshllm/Qwen3-8B-Q4_K_M-layers".to_string()];
        peer.vram_bytes = 4_000_000_000;
        let mut excluded = node(
            "excluded000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &[],
        );
        excluded.vram_bytes = 40_000_000_000;
        let mut stale_advice = advice(ModelTargetCapacityAdviceState::SplitCandidate);
        stale_advice.aggregate_capacity_bytes = 48_000_000_000;
        stale_advice.best_single_node_capacity_bytes = Some(40_000_000_000);

        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local,
            peers: vec![peer, excluded],
            capacity_advice: Some(stale_advice),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        let capacity = report.capacity_advice.as_ref().expect("capacity advice");
        assert_eq!(report.verdict, SplitReadinessVerdict::InsufficientCapacity);
        assert_eq!(report.participant_count, 2);
        assert_eq!(report.exclusions[0].reason, "missing_model_interest");
        assert_eq!(capacity.aggregate_capacity_bytes, 8_000_000_000);
        assert_eq!(
            capacity.state,
            ModelTargetCapacityAdviceState::InsufficientCapacity
        );
        assert_eq!(capacity.shortfall_bytes, Some(2_000_000_000));
        assert!(
            report
                .blockers
                .iter()
                .any(|blocker| blocker.reason == "split_capacity_shortfall")
        );
    }

    #[test]
    fn split_readiness_counts_peer_with_available_model_as_participant() {
        let mut peer = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &[],
        );
        peer.available_models = vec!["Qwen3-8B-Q4_K_M-layers".to_string()];

        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![peer],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.verdict, SplitReadinessVerdict::Ready);
        assert_eq!(report.participants.len(), 2);
        assert!(report.exclusions.is_empty());
    }

    #[test]
    fn split_readiness_excludes_peer_refusing_downloads_without_the_model() {
        let model_ref = "meshllm/Qwen3-8B-Q4_K_M-layers";
        let mut refusing = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &[model_ref],
        );
        refusing.refuses_peer_model_downloads = true;
        // As on a live node: it declares the source of the model it serves,
        // which is not the one being split.
        refusing.model_source = Some("/models/Qwen3-1.7B-Q4_K_M.gguf".to_string());
        let mut refusing_with_model = node(
            "peer111111111111111111111111111111111",
            SplitReadinessNodeRole::Worker,
            &[model_ref],
        );
        refusing_with_model.refuses_peer_model_downloads = true;
        refusing_with_model.available_models = vec![model_ref.to_string()];

        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: model_ref.to_string(),
            local: local_node(&[model_ref]),
            peers: vec![refusing, refusing_with_model],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.participant_count, 2);
        assert_eq!(report.exclusions.len(), 1);
        assert_eq!(report.exclusions[0].reason, "peer_model_downloads_refused");
        assert!(
            report.exclusions[0]
                .recommendation
                .contains("runtime.peer_model_downloads")
        );
    }

    #[test]
    fn split_readiness_excludes_peer_without_transfer_or_cached_artifacts() {
        let mut peer = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        peer.artifact_transfer_supported = false;

        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![peer],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.verdict, SplitReadinessVerdict::WaitingForPeers);
        assert_eq!(report.participant_count, 1);
        assert_eq!(report.exclusions[0].reason, "artifact_transfer_unavailable");
        assert_eq!(
            report.blockers,
            vec![SplitReadinessBlocker {
                reason: "artifact_transfer_unavailable",
                count: 1,
                short_node_ids: vec!["peer0000".to_string()],
                recommendation: "Enable artifact transfer, use an HF-resolvable package, or choose a peer with the package already cached.",
            }]
        );
        assert!(
            report
                .recommendations
                .iter()
                .any(|item| item.contains("Enable artifact transfer"))
        );
    }

    #[test]
    fn split_readiness_excludes_peer_with_empty_stage_inventory_surface() {
        let peer = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );

        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![peer],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.verdict, SplitReadinessVerdict::WaitingForPeers);
        assert_eq!(report.exclusions[0].reason, "stage_inventory_empty");
        assert_eq!(report.blockers[0].reason, "stage_inventory_empty");
        assert!(
            report
                .recommendations
                .iter()
                .any(|item| item.contains("inventory refresh"))
        );
    }

    #[test]
    fn split_readiness_excludes_peer_with_package_manifest_mismatch() {
        let mut peer = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        peer.available_models = vec!["meshllm/OtherModel-Q4_K_M-layers".to_string()];

        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![peer],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.verdict, SplitReadinessVerdict::WaitingForPeers);
        assert_eq!(report.exclusions[0].reason, "package_manifest_mismatch");
        assert_eq!(report.blockers[0].reason, "package_manifest_mismatch");
        assert!(
            report
                .recommendations
                .iter()
                .any(|item| item.contains("stale layer packages"))
        );
    }

    #[test]
    fn split_readiness_does_not_gate_on_transport_path_or_rtt() {
        let mut unknown_path = node(
            "unknown00000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        unknown_path.available_models = vec!["meshllm/Qwen3-8B-Q4_K_M-layers".to_string()];
        unknown_path.stage_path = crate::mesh::SplitStagePathSnapshot::unknown();

        let mut relay_path = node(
            "relay000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        relay_path.available_models = vec!["meshllm/Qwen3-8B-Q4_K_M-layers".to_string()];
        relay_path.stage_path = crate::mesh::SplitStagePathSnapshot::relay(Some(u32::MAX));

        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![unknown_path, relay_path],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.verdict, SplitReadinessVerdict::Ready);
        assert_eq!(report.participant_count, 3);
        assert!(report.exclusions.is_empty());
        assert!(report.blockers.is_empty());
    }

    #[test]
    fn split_readiness_blockers_prioritize_largest_actionable_group() {
        let mut missing_source_a = node(
            "missinga000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        missing_source_a.artifact_transfer_supported = false;
        let mut missing_source_b = node(
            "missingb000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        missing_source_b.artifact_transfer_supported = false;
        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![missing_source_a, missing_source_b],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.blockers[0].reason, "artifact_transfer_unavailable");
        assert_eq!(report.blockers[0].count, 2);
        assert_eq!(
            report.blockers[0].short_node_ids,
            vec!["missinga".to_string(), "missingb".to_string()]
        );
    }

    #[test]
    fn split_readiness_reports_a_blocked_peer_as_excluded() {
        let mut blocked = node(
            "peer000000000000000000000000000000000",
            SplitReadinessNodeRole::Worker,
            &["meshllm/Qwen3-8B-Q4_K_M-layers"],
        );
        blocked.available_models = vec!["meshllm/Qwen3-8B-Q4_K_M-layers".to_string()];
        blocked.blocked = true;

        let report = build_split_readiness_report(SplitReadinessInput {
            model_ref: "meshllm/Qwen3-8B-Q4_K_M-layers".to_string(),
            local: local_node(&["meshllm/Qwen3-8B-Q4_K_M-layers"]),
            peers: vec![blocked],
            capacity_advice: Some(advice(ModelTargetCapacityAdviceState::SplitCandidate)),
            active_topology_count: 0,
            active_stage_count: 0,
        });

        assert_eq!(report.participant_count, 1, "only the local node remains");
        assert_eq!(report.exclusions.len(), 1);
        assert_eq!(report.exclusions[0].reason, "blocked");
        assert_eq!(report.exclusions[0].vram_bytes, 8_000_000_000);
        assert_eq!(report.blockers[0].reason, "blocked");
        assert_eq!(report.blockers[0].count, 1);
    }
}
