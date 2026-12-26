mod activation_codec;
mod activation_edge;
mod attestation;
mod auto_balance;
mod coordinator;
mod drain;
mod loading;
mod receipts;
mod recovery;
mod return_retry;
#[cfg(test)]
pub(super) mod test_support;
#[cfg(test)]
mod tests;
mod topology_events;

use super::capacity::model_fits_runtime_capacity;
use super::local::{
    LocalRuntimeBackendHandle, LocalRuntimeModelHandle, LocalRuntimeModelStartSpec,
    OpenAiGuardrailPolicyHandle, alloc_local_port, mmproj_path_for_model, pinned_stage_device,
    resolved_model_name,
};
use super::local_package::{
    SplitParticipant, SplitParticipantExclusion, SplitParticipantSnapshot,
    collect_split_participants, resolve_split_runtime_package, split_runtime_compact_meta,
    split_runtime_kv_bytes_per_token,
};
use super::split_participant_settle::{
    SplitParticipantWaitRequest, wait_for_split_membership, wait_for_split_participants,
};
use super::split_planning::{
    PlannedRuntimeSliceTopology, RuntimeSliceStagePlan, SplitTopologyResourceInputs,
    plan_locked_runtime_slice_topology_with_resources, plan_runtime_slice_topology_with_resources,
    split_participant_exclusion_labels, split_participant_labels, split_participants_for_stages,
    split_stage_plan_labels,
};
use super::split_topology_lock::{
    load_configured_split_assignments, load_locked_split_assignments,
};
use crate::inference::skippy;
use crate::mesh;
use crate::models;
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const SPLIT_PARTICIPANT_STABLE_FOR: Duration = Duration::from_secs(2);
const SPLIT_INITIAL_SHUTDOWN_GENERATION: u64 = 1;
const SPLIT_COORDINATOR_LEASE_SECS: u64 = 4 * 60 * 60;

use activation_codec::SplitActivationCodec;
use coordinator::{
    SplitTopologyCoordinator, SplitTopologyGeneration, spawn_split_topology_coordinator,
    stop_split_generation,
};
pub(super) use drain::{DrainAnswer, answer_drain};
use recovery::split_stages_meet_minimum;
pub(super) use return_retry::ReturnRetryGate;

fn split_coordinator_lease_until_unix_ms() -> u64 {
    super::local::current_time_unix_ms()
        .saturating_add(SPLIT_COORDINATOR_LEASE_SECS.saturating_mul(1000))
}

pub(super) enum SplitRuntimeStart {
    Started(Box<SplitRuntimeGenerationHandle>),
    Standby { coordinator: iroh::EndpointId },
}

enum CanonicalCoordinatorGate<T> {
    Coordinator(T),
    Standby { coordinator: iroh::EndpointId },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StartupRuntimePlan {
    Local,
    Split { reason: SplitRuntimeReason },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SplitRuntimeReason {
    Forced,
    LocalCapacity,
}

pub(super) struct SplitRuntimeGenerationHandle {
    pub(super) loaded_name: String,
    pub(super) handle: LocalRuntimeModelHandle,
    pub(super) death_rx: tokio::sync::oneshot::Receiver<()>,
    pub(super) cleanup: Option<SplitGenerationCleanup>,
    pub(super) coordinator_rx: Option<tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>>,
    pub(super) coordinator_task: Option<tokio::task::JoinHandle<()>>,
}

pub(super) enum SplitCoordinatorEvent {
    /// Stop admitting new requests to the serving generation and hand back its
    /// lifecycle record so the coordinator can wait for in-flight work before
    /// a planned cutover. Admission resumes when the next `Replace` re-arms
    /// the record, or when the coordinator re-arms it after a failed load.
    Drain(SplitCoordinatorDrainEvent),
    Replace(Box<SplitCoordinatorReplaceEvent>),
    LocalFallback(SplitCoordinatorLocalFallbackEvent),
    Withdraw(SplitCoordinatorWithdrawEvent),
    /// Enough peers are back after a local fallback: tear the local runtime
    /// down and relaunch the split.
    ReturnToSplit(SplitCoordinatorReturnEvent),
}

pub(super) struct SplitCoordinatorDrainEvent {
    pub(super) reason: &'static str,
    pub(super) deadline: std::time::Instant,
    pub(super) ack: tokio::sync::oneshot::Sender<
        Option<
            std::sync::Arc<tokio::sync::Mutex<super::instance_lifecycle::InstanceLifecycleRecord>>,
        >,
    >,
}

pub(super) struct SplitCoordinatorReplaceEvent {
    pub(super) reason: &'static str,
    pub(super) generation: u64,
    pub(super) loaded: SplitRuntimeGenerationHandle,
    pub(super) ack: tokio::sync::oneshot::Sender<SplitCoordinatorAck>,
}

pub(super) struct SplitCoordinatorLocalFallbackEvent {
    pub(super) reason: &'static str,
    pub(super) generation: u64,
    pub(super) topology_id: String,
    pub(super) run_id: String,
    pub(super) unavailable_stage_nodes: Vec<iroh::EndpointId>,
    pub(super) ack: tokio::sync::oneshot::Sender<SplitCoordinatorAck>,
}

pub(super) struct SplitCoordinatorWithdrawEvent {
    pub(super) reason: &'static str,
    pub(super) generation: u64,
    pub(super) topology_id: String,
    pub(super) run_id: String,
    pub(super) unavailable_stage_nodes: Vec<iroh::EndpointId>,
    pub(super) ack: tokio::sync::oneshot::Sender<SplitCoordinatorAck>,
}

pub(super) struct SplitCoordinatorReturnEvent {
    pub(super) reason: &'static str,
    pub(super) ack: tokio::sync::oneshot::Sender<SplitCoordinatorAck>,
}

pub(super) enum SplitCoordinatorAck {
    Accepted,
    /// The runtime loop could not carry the request out and has ended: the
    /// coordinator has nothing left to coordinate.
    Failed,
    /// The runtime loop tried a split relaunch, it did not start, and the
    /// model is served locally again: the coordinator keeps watching for a
    /// later chance to return to the split.
    Declined,
}

#[derive(Clone, Debug)]
pub(super) struct SplitGenerationCleanup {
    generation: SplitTopologyGeneration,
}

pub(super) async fn stop_split_generation_cleanup(
    node: &mesh::Node,
    cleanup: SplitGenerationCleanup,
    shutdown_generation: u64,
) {
    stop_split_generation(node, &cleanup.generation, shutdown_generation).await;
}

pub(super) fn startup_runtime_plan(
    explicit_split: bool,
    local_vram_bytes: u64,
    model_bytes: u64,
) -> StartupRuntimePlan {
    if explicit_split {
        return StartupRuntimePlan::Split {
            reason: SplitRuntimeReason::Forced,
        };
    }
    if model_fits_runtime_capacity(model_bytes, local_vram_bytes) {
        StartupRuntimePlan::Local
    } else {
        StartupRuntimePlan::Split {
            reason: SplitRuntimeReason::LocalCapacity,
        }
    }
}

pub(super) async fn start_runtime_split_model(
    mut spec: LocalRuntimeModelStartSpec<'_>,
    model_ref: &str,
) -> Result<SplitRuntimeStart> {
    // A zero optional override means no explicit budget. Preserve a real zero
    // from the selected device/node fallback, where it correctly means that no
    // capacity is allocatable.
    spec.capacity_budget_bytes = spec.capacity_budget_bytes.filter(|bytes| *bytes > 0);
    let local_source_required = spec.local_source_required;
    skippy::register_local_source_policy(model_ref, spec.runtime_profile, local_source_required);
    // Resolve immutable identity and architecture, then fail closed before
    // coordinator election. This keeps unsupported architectures out of
    // topology planning and ensures every candidate applies the same policy.
    let preindexed_package = match spec.preindexed_split_package {
        Some(package) => package.clone(),
        None => {
            resolve_split_runtime_package(spec.model_path, model_ref, local_source_required).await?
        }
    };
    let preindexed_compact_meta = split_runtime_compact_meta(&preindexed_package).await?;
    let coordinator_start = elect_split_start_coordinator(
        &spec,
        model_ref,
        Some(&preindexed_package),
        local_source_required,
    )
    .await?;
    let (canonical_coordinator, settled_membership) = match coordinator_start {
        CanonicalCoordinatorGate::Coordinator(membership) => (spec.node.id(), membership),
        CanonicalCoordinatorGate::Standby { coordinator } => {
            return Ok(SplitRuntimeStart::Standby { coordinator });
        }
    };

    let run_id = format!("mesh-split-{}", now_unix_nanos());
    let topology_id = format!("topology-{run_id}");
    let split_setup = prepare_split_runtime_start(
        &spec,
        model_ref,
        &topology_id,
        &settled_membership,
        canonical_coordinator,
        Duration::from_secs(30),
        Some((preindexed_package, preindexed_compact_meta)),
    )
    .await?;
    let SplitRuntimeStartPreparation {
        package,
        participant_snapshot,
        compact_meta,
        kv_bytes_per_token,
        planned_topology,
        stage_admissions,
        topology_locked,
    } = split_setup;
    let stages = planned_topology.stages;
    let planned_participants =
        split_participants_for_stages(&participant_snapshot.participants, &stages);
    anyhow::ensure!(
        split_stages_meet_minimum(&stages),
        "split runtime needs at least two stage participants"
    );
    let stage0 = stages
        .first()
        .context("split topology did not produce stage 0")?;
    anyhow::ensure!(
        stage0.node_id == canonical_coordinator,
        "split topology stage 0 {} does not match canonical coordinator {}",
        stage0.node_id.fmt_short(),
        canonical_coordinator.fmt_short()
    );
    tracing::info!(
        model_ref,
        topology_id,
        run_id,
        context_length = planned_topology.context_length,
        parallel_lanes = planned_topology.slots,
        local_node = %spec.node.id().fmt_short(),
        elected_coordinator = %stage0.node_id.fmt_short(),
        stages = ?split_stage_plan_labels(&stages),
        participants = ?split_participant_labels(&planned_participants),
        excluded = ?split_participant_exclusion_labels(&participant_snapshot.excluded),
        "split topology planned; elected coordinator from stage 0"
    );
    let ctx_size = planned_topology.context_length;
    let slots = planned_topology.slots;
    let projector_path = spec
        .mmproj_override
        .map(Path::to_path_buf)
        .or_else(|| mmproj_path_for_model(&resolved_model_name(spec.model_path), spec.model_path))
        .filter(|path| path.exists())
        .map(|path| path.to_string_lossy().to_string());
    let active = SplitTopologyGeneration::new(
        topology_id.clone(),
        run_id.clone(),
        SPLIT_INITIAL_SHUTDOWN_GENERATION,
        planned_participants,
        stages,
    )
    .with_activation_codec(loading::configured_split_activation_codec(
        spec.mesh_config,
        spec.config_model_id,
    ))
    .with_admissions(stage_admissions)?;
    let mut loaded = load_split_runtime_generation(SplitGenerationLoadSpec {
        node: spec.node,
        mesh_config: spec.mesh_config,
        model_ref,
        config_model_id: spec.config_model_id,
        runtime_profile: spec.runtime_profile,
        model_path: spec.model_path,
        package: &package,
        generation: &active,
        projector_path: projector_path.clone(),
        ctx_size,
        compact_meta: &compact_meta,
        capacity_budget_bytes: spec.capacity_budget_bytes,
        cache_type_k_override: spec.cache_type_k_override,
        cache_type_v_override: spec.cache_type_v_override,
        n_batch_override: spec.n_batch_override,
        n_ubatch_override: spec.n_ubatch_override,
        flash_attention_override: spec.flash_attention_override,
        openai_guardrail_policy: spec.openai_guardrail_policy.clone(),
        pinned_gpu: spec.pinned_gpu,
        device_override: spec.device_override.as_deref(),
        slots,
        skippy_telemetry: spec.skippy_telemetry.clone(),
        survey_telemetry: spec.survey_telemetry.clone(),
        serving_hooks_factory: None,
        local_source_required,
    })
    .await?;
    let (coordinator_tx, coordinator_rx) = tokio::sync::mpsc::channel(1);
    loaded.coordinator_rx = Some(coordinator_rx);
    loaded.coordinator_task = Some(spawn_split_topology_coordinator(SplitTopologyCoordinator {
        node: spec.node.clone(),
        mesh_config: spec.mesh_config.clone(),
        model_name: model_ref.to_string(),
        model_path: spec.model_path.to_path_buf(),
        model_ref: model_ref.to_string(),
        config_model_id: spec.config_model_id.map(str::to_string),
        runtime_profile: spec.runtime_profile.to_string(),
        package: package.clone(),
        compact_meta: compact_meta.clone(),
        active,
        projector_path,
        ctx_size,
        topology_resources: {
            let dflash = split_dflash_final_stage_charge(&spec, model_ref, &package, &compact_meta);
            SplitTopologyResourceInputs {
                native_context_length: compact_meta.context_length,
                kv_bytes_per_token,
                recurrent_bytes_per_sequence_by_layer: compact_meta
                    .recurrent_bytes_per_configured_lane_by_layer(),
                ctx_size_override: spec.ctx_size_override,
                parallel_override: spec.parallel_override,
                placement: spec.placement,
                final_stage_reserve_bytes: dflash.reserve_bytes,
                final_stage_kv_bytes_per_token: dflash.kv_bytes_per_token,
                pairwise_rtt: Some(participant_snapshot.pairwise_rtt.clone()),
            }
        },
        cache_type_k_override: spec.cache_type_k_override.map(str::to_string),
        cache_type_v_override: spec.cache_type_v_override.map(str::to_string),
        n_batch_override: spec.n_batch_override,
        n_ubatch_override: spec.n_ubatch_override,
        flash_attention_override: spec.flash_attention_override,
        openai_guardrail_policy: spec.openai_guardrail_policy.clone(),
        capacity_budget_bytes: spec.capacity_budget_bytes,
        pinned_gpu: spec.pinned_gpu.cloned(),
        device_override: spec.device_override.clone(),
        slots,
        skippy_telemetry: spec.skippy_telemetry.clone(),
        survey_telemetry: spec.survey_telemetry.clone(),
        event_tx: coordinator_tx,
        stage_loss_first_seen: None,
        previously_unavailable_stage_nodes: Vec::new(),
        fallen_back: false,
        return_retry: spec.return_retry.clone(),
        split_started_at: tokio::time::Instant::now(),
        auto_balance: (spec.placement.closed_loop && !topology_locked).then(|| {
            auto_balance::AutoBalanceController::new(
                auto_balance::AutoBalanceControllerConfig::from_env(),
            )
        }),
        topology_locked,
        local_source_required,
        health_interval: loading::configured_stage_lifecycle_intervals(
            spec.mesh_config,
            spec.config_model_id,
        )
        .health_interval,
    }));

    Ok(SplitRuntimeStart::Started(Box::new(loaded)))
}

struct SplitRuntimeStartPreparation {
    package: skippy::SkippyPackageIdentity,
    participant_snapshot: SplitParticipantSnapshot,
    compact_meta: models::gguf::GgufCompactMeta,
    kv_bytes_per_token: u64,
    planned_topology: PlannedRuntimeSliceTopology,
    stage_admissions: Vec<skippy_protocol::StageAdmissionDescriptor>,
    topology_locked: bool,
}

/// See [`loading::split_dflash_final_stage_charge`].
fn split_dflash_final_stage_charge(
    spec: &LocalRuntimeModelStartSpec<'_>,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    compact_meta: &models::gguf::GgufCompactMeta,
) -> loading::SplitDFlashFinalStageCharge {
    loading::split_dflash_final_stage_charge(
        skippy::SkippyConfigResolveRequest {
            mesh_config: spec.mesh_config,
            model_id: model_ref,
            model_path: spec.model_path,
            model_bytes: package.source_model_bytes,
            allocatable_memory_bytes: spec
                .capacity_budget_bytes
                .or_else(|| spec.pinned_gpu.map(|gpu| gpu.allocatable_vram_bytes())),
            request_defaults: None,
            package_generation: package.generation.as_ref(),
            compact_meta: Some(compact_meta),
        },
        spec.config_model_id,
        package,
    )
}

async fn prepare_split_runtime_start(
    spec: &LocalRuntimeModelStartSpec<'_>,
    model_ref: &str,
    topology_id: &str,
    settled_membership: &[SplitParticipant],
    canonical_coordinator: iroh::EndpointId,
    timeout: Duration,
    preindexed: Option<(skippy::SkippyPackageIdentity, models::gguf::GgufCompactMeta)>,
) -> Result<SplitRuntimeStartPreparation> {
    let local_source_required = spec.local_source_required;
    let (package, compact_meta) = match preindexed {
        Some(preindexed) => preindexed,
        None => {
            let package =
                resolve_split_runtime_package(spec.model_path, model_ref, local_source_required)
                    .await?;
            let compact_meta = split_runtime_compact_meta(&package).await?;
            (package, compact_meta)
        }
    };
    let participant_snapshot = wait_for_split_participants(SplitParticipantWaitRequest {
        node: spec.node,
        model_name: model_ref,
        model_ref,
        runtime_profile: spec.runtime_profile,
        package: &package,
        local_vram_override: spec.pinned_gpu.map(|gpu| gpu.allocatable_vram_bytes()),
        expected_membership: settled_membership,
        local_source_required,
        timeout,
    })
    .await?;
    let kv_bytes_per_token = split_runtime_kv_bytes_per_token(
        &package,
        &compact_meta,
        spec.cache_type_k_override,
        spec.cache_type_v_override,
    )?;
    let dflash = split_dflash_final_stage_charge(spec, model_ref, &package, &compact_meta);
    let resources = SplitTopologyResourceInputs {
        native_context_length: compact_meta.context_length,
        kv_bytes_per_token,
        recurrent_bytes_per_sequence_by_layer: compact_meta
            .recurrent_bytes_per_configured_lane_by_layer(),
        ctx_size_override: spec.ctx_size_override,
        parallel_override: spec.parallel_override,
        placement: spec.placement,
        final_stage_reserve_bytes: dflash.reserve_bytes,
        final_stage_kv_bytes_per_token: dflash.kv_bytes_per_token,
        pairwise_rtt: Some(participant_snapshot.pairwise_rtt.clone()),
    };
    if dflash.reserve_bytes > 0 {
        tracing::info!(
            bytes = dflash.reserve_bytes,
            kv_bytes_per_token = dflash.kv_bytes_per_token,
            "split DFlash: the final stage also holds its draft, its context, and the target tensors it borrows"
        );
    }
    let configured_locked_stages = load_configured_split_assignments(
        spec.mesh_config,
        spec.config_model_id,
        spec.node,
        &package,
        &participant_snapshot.participants,
    )
    .await?;
    let topology_locked = configured_locked_stages.is_some() || spec.split_topology_lock.is_some();
    let planned_topology = if let Some(locked_stages) = configured_locked_stages {
        anyhow::ensure!(
            locked_stages
                .first()
                .is_some_and(|stage| stage.node_id == canonical_coordinator),
            "configured topology stage 0 must be canonical coordinator {}",
            canonical_coordinator.fmt_short()
        );
        plan_locked_runtime_slice_topology_with_resources(
            topology_id,
            model_ref,
            &package,
            &participant_snapshot.participants,
            &participant_snapshot.excluded,
            resources,
            &locked_stages,
        )?
    } else if let Some(path) = spec.split_topology_lock {
        let locked_stages = load_locked_split_assignments(
            path,
            spec.node,
            model_ref,
            &package,
            &participant_snapshot.participants,
        )
        .await?;
        anyhow::ensure!(
            locked_stages
                .first()
                .is_some_and(|stage| stage.node_id == canonical_coordinator),
            "split topology lock stage 0 must be canonical coordinator {}",
            canonical_coordinator.fmt_short()
        );
        plan_locked_runtime_slice_topology_with_resources(
            topology_id,
            model_ref,
            &package,
            &participant_snapshot.participants,
            &participant_snapshot.excluded,
            resources,
            &locked_stages,
        )?
    } else {
        plan_runtime_slice_topology_with_resources(
            topology_id,
            model_ref,
            &package,
            &participant_snapshot.participants,
            &participant_snapshot.excluded,
            resources,
            canonical_coordinator,
        )?
    };
    // The mesh may have changed since the return to this split was decided.
    anyhow::ensure!(
        spec.return_retry
            .relaunch_keeps_layers(&planned_topology.stages, spec.node.id()),
        "the split would come back with layers its peers have not run"
    );
    let stage_admissions = realize_split_stage_admissions(
        spec.model_path,
        model_ref,
        &package,
        &planned_topology,
        spec.runtime_profile,
    )?;
    Ok(SplitRuntimeStartPreparation {
        package,
        participant_snapshot,
        compact_meta,
        kv_bytes_per_token,
        planned_topology,
        stage_admissions,
        topology_locked,
    })
}

fn realize_split_stage_admissions(
    model_path: &Path,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    topology: &PlannedRuntimeSliceTopology,
    runtime_profile: &str,
) -> Result<Vec<skippy_protocol::StageAdmissionDescriptor>> {
    let package_ref = Path::new(&package.package_ref);
    let resolved_package_dir = if [model_path, package_ref]
        .into_iter()
        .any(|path| path.join("model-package.json").is_file())
    {
        None
    } else if skippy::is_layer_package_ref(&package.package_ref) {
        Some(PathBuf::from(skippy::resolve_hf_package_to_local(
            &package.package_ref,
            0,
            0,
            false,
            false,
        )?))
    } else {
        None
    };
    let lanes = u32::try_from(topology.slots).context("split lane count exceeds u32")?;
    let batched_tokens = lanes
        .checked_mul(8)
        .context("batched native planning token count overflow")?;
    let profiles = [
        super::stage_admission::StagePlannerProfile {
            profile_id: "batched".to_string(),
            n_tokens: batched_tokens,
            n_sequences: lanes,
            n_outputs: batched_tokens,
            n_recurrent_rollback_sequences: 0,
        },
        super::stage_admission::StagePlannerProfile {
            profile_id: "decode".to_string(),
            n_tokens: lanes,
            n_sequences: lanes,
            n_outputs: lanes,
            n_recurrent_rollback_sequences: 0,
        },
        super::stage_admission::StagePlannerProfile {
            profile_id: "prefill".to_string(),
            n_tokens: 8,
            n_sequences: 1,
            n_outputs: 8,
            n_recurrent_rollback_sequences: 0,
        },
    ];
    let mut graph_configuration = Sha256::new();
    graph_configuration.update(b"skippy-graph-configuration:v1\0");
    graph_configuration.update(topology.context_length.to_le_bytes());
    graph_configuration.update(lanes.to_le_bytes());
    graph_configuration.update((runtime_profile.len() as u64).to_le_bytes());
    graph_configuration.update(runtime_profile.as_bytes());
    let graph_configuration_id = format!(
        "skippy-graph-configuration:v1:{}",
        hex::encode(graph_configuration.finalize())
    );
    let ranges = topology
        .stages
        .iter()
        .map(|stage| (stage.layer_start, stage.layer_end))
        .collect::<Vec<_>>();
    if let Some(package_dir) = [model_path, package_ref]
        .into_iter()
        .chain(resolved_package_dir.as_deref())
        .find(|path| path.join("model-package.json").is_file())
    {
        super::stage_admission::realize_stage_admissions(
            package_dir,
            &ranges,
            &profiles,
            &graph_configuration_id,
            "skippy-backend:auto:v1",
        )
    } else {
        anyhow::ensure!(
            model_path.is_file(),
            "generation-11 direct-GGUF split source must be a local file: {}",
            model_path.display()
        );
        super::stage_admission::realize_direct_gguf_stage_admissions(
            model_ref,
            package,
            &ranges,
            &profiles,
            &graph_configuration_id,
            "skippy-backend:auto:v1",
        )
    }
    .context("realize and admit generation-11 native stage chain")
}

async fn elect_split_start_coordinator(
    spec: &LocalRuntimeModelStartSpec<'_>,
    model_ref: &str,
    preindexed_package: Option<&skippy::SkippyPackageIdentity>,
    local_source_required: bool,
) -> Result<CanonicalCoordinatorGate<Vec<SplitParticipant>>> {
    let mut membership = wait_for_split_membership(
        spec.node,
        model_ref,
        model_ref,
        local_source_required,
        Duration::from_secs(30),
    )
    .await?;
    if local_source_required {
        let package = preindexed_package
            .context("local-required coordinator election is missing local content identity")?;
        membership = wait_for_split_participants(SplitParticipantWaitRequest {
            node: spec.node,
            model_name: model_ref,
            model_ref,
            runtime_profile: spec.runtime_profile,
            package,
            local_vram_override: spec.capacity_budget_bytes,
            expected_membership: &membership.participants,
            local_source_required: true,
            timeout: Duration::from_secs(30),
        })
        .await?;
    }
    let gate = split_start_gate(spec.node.id(), &membership)?;
    if let CanonicalCoordinatorGate::Standby { coordinator } = gate {
        tracing::info!(
            model_ref,
            local_node = %spec.node.id().fmt_short(),
            elected_coordinator = %coordinator.fmt_short(),
            "canonical split coordinator is remote; local node entering standby before package planning"
        );
        return Ok(CanonicalCoordinatorGate::Standby { coordinator });
    }
    Ok(gate)
}

/// Elects among the nodes that can take a stage and those paused for now.
fn split_start_gate(
    local_node: iroh::EndpointId,
    membership: &SplitParticipantSnapshot,
) -> Result<CanonicalCoordinatorGate<Vec<SplitParticipant>>> {
    canonical_coordinator_gate(local_node, membership.electorate(&membership.participants))
}

fn canonical_coordinator_gate(
    local_node: iroh::EndpointId,
    membership: Vec<SplitParticipant>,
) -> Result<CanonicalCoordinatorGate<Vec<SplitParticipant>>> {
    let coordinator = canonical_split_coordinator(&membership)
        .context("split membership did not produce a canonical coordinator")?;
    if coordinator == local_node {
        Ok(CanonicalCoordinatorGate::Coordinator(membership))
    } else {
        Ok(CanonicalCoordinatorGate::Standby { coordinator })
    }
}

fn canonical_split_coordinator(membership: &[SplitParticipant]) -> Option<iroh::EndpointId> {
    membership
        .iter()
        .max_by(|left, right| {
            left.vram_bytes
                .cmp(&right.vram_bytes)
                .then_with(|| right.node_id.to_string().cmp(&left.node_id.to_string()))
        })
        .map(|participant| participant.node_id)
}

pub(super) use loading::{MIN_STAGE_SOURCE_LOAD_TIMEOUT, STAGE_SOURCE_LOAD_ALLOWANCE};
use loading::{SplitGenerationLoadSpec, load_split_runtime_generation};
pub(super) fn now_unix_nanos() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}
