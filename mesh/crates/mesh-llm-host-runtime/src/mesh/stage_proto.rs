//! Proto <-> domain conversion helpers for Skippy staged-runtime control,
//! status, topology, and load-request messages exchanged over the mesh wire
//! protocol (`skippy_stage_proto`). Extracted from `mesh/mod.rs` because this
//! cluster of pure conversion functions had grown large enough to obscure the
//! rest of the mesh runtime; these functions depend only on
//! `crate::inference::skippy::*` domain types, `skippy_protocol`/
//! `skippy_stage_proto` wire types, and a handful of `mesh` module types
//! (`StageRuntimeStatus`, `StageTopologyInstance`, `StageAssignment`,
//! `StageEndpoint`), not on `Node` or other mesh runtime state.

use super::{StageAssignment, StageEndpoint, StageRuntimeStatus, StageTopologyInstance};
use anyhow::Context;
use iroh::EndpointId;
use skippy_protocol::proto::stage as skippy_stage_proto;
use std::collections::BTreeMap;

pub(super) fn stage_topology_key(topology_id: &str, run_id: &str) -> String {
    format!("{topology_id}\n{run_id}")
}

pub(super) fn stage_runtime_status_key(topology_id: &str, run_id: &str, stage_id: &str) -> String {
    format!("{topology_id}\n{run_id}\n{stage_id}")
}

fn path_free_stage_projector_path(
    package_ref: Option<&str>,
    projector_path: Option<String>,
) -> Option<String> {
    if package_ref.is_some_and(crate::inference::skippy::is_content_addressed_gguf_ref) {
        None
    } else {
        projector_path
    }
}

pub(super) fn endpoint_id_from_bytes(bytes: Vec<u8>) -> anyhow::Result<EndpointId> {
    let arr: [u8; 32] = bytes.as_slice().try_into().map_err(|_| {
        anyhow::anyhow!(
            "invalid endpoint id length: expected 32, got {}",
            bytes.len()
        )
    })?;
    let public_key = iroh::PublicKey::from_bytes(&arr)
        .map_err(|error| anyhow::anyhow!("invalid endpoint id bytes: {error}"))?;
    Ok(EndpointId::from(public_key))
}

pub(super) fn stage_runtime_status_from_snapshot(
    node_id: Option<EndpointId>,
    status: crate::inference::skippy::StageStatusSnapshot,
) -> StageRuntimeStatus {
    let projector_path =
        path_free_stage_projector_path(status.package_ref.as_deref(), status.projector_path);
    StageRuntimeStatus {
        topology_id: status.topology_id,
        run_id: status.run_id,
        model_id: status.model_id,
        backend: status.backend,
        package_ref: status.package_ref,
        manifest_sha256: status.manifest_sha256,
        source_model_path: status.source_model_path,
        source_model_sha256: status.source_model_sha256,
        source_model_bytes: status.source_model_bytes,
        materialized_path: status.materialized_path,
        materialized_pinned: status.materialized_pinned,
        projector_path,
        stage_id: status.stage_id,
        stage_index: status.stage_index,
        node_id,
        layer_start: status.layer_start,
        layer_end: status.layer_end,
        admission: status.admission,
        activation_codec: status.activation_codec,
        activation_codec_policy: status.activation_codec_policy,
        state: status.state,
        bind_addr: status.bind_addr,
        input_activation_boundary: status.input_activation_boundary,
        output_activation_boundary: status.output_activation_boundary,
        selected_device: status.selected_device,
        ctx_size: status.ctx_size,
        lane_count: status.lane_count,
        n_batch: status.n_batch,
        n_ubatch: status.n_ubatch,
        flash_attn_type: status.flash_attn_type,
        error: status.error,
        shutdown_generation: status.shutdown_generation,
        compute_busy_nanos: status.compute_busy_nanos,
        compute_operations: status.compute_operations,
        compute_decode_tokens: status.compute_decode_tokens,
        compute_verify_tokens: status.compute_verify_tokens,
    }
}

pub(crate) fn stage_snapshot_from_runtime_status(
    status: &StageRuntimeStatus,
    state: crate::inference::skippy::StageRuntimeState,
    error: Option<String>,
) -> crate::inference::skippy::StageStatusSnapshot {
    let projector_path = path_free_stage_projector_path(
        status.package_ref.as_deref(),
        status.projector_path.clone(),
    );
    crate::inference::skippy::StageStatusSnapshot {
        topology_id: status.topology_id.clone(),
        run_id: status.run_id.clone(),
        model_id: status.model_id.clone(),
        backend: status.backend.clone(),
        package_ref: status.package_ref.clone(),
        manifest_sha256: status.manifest_sha256.clone(),
        source_model_path: status.source_model_path.clone(),
        source_model_sha256: status.source_model_sha256.clone(),
        source_model_bytes: status.source_model_bytes,
        materialized_path: status.materialized_path.clone(),
        materialized_pinned: status.materialized_pinned,
        projector_path,
        stage_id: status.stage_id.clone(),
        stage_index: status.stage_index,
        layer_start: status.layer_start,
        layer_end: status.layer_end,
        admission: status.admission.clone(),
        activation_codec: status.activation_codec,
        activation_codec_policy: status.activation_codec_policy,
        state,
        bind_addr: status.bind_addr.clone(),
        input_activation_boundary: status.input_activation_boundary,
        output_activation_boundary: status.output_activation_boundary,
        selected_device: status.selected_device.clone(),
        ctx_size: status.ctx_size,
        lane_count: status.lane_count,
        n_batch: status.n_batch,
        n_ubatch: status.n_ubatch,
        flash_attn_type: status.flash_attn_type,
        error,
        shutdown_generation: status.shutdown_generation,
        coordinator_term: 0,
        coordinator_id: None,
        lease_until_unix_ms: 0,
        compute_busy_nanos: status.compute_busy_nanos,
        compute_operations: status.compute_operations,
        compute_decode_tokens: status.compute_decode_tokens,
        compute_verify_tokens: status.compute_verify_tokens,
        dflash_target_layers: None,
        dflash_context_window: None,
        dflash_feature_encodings: Vec::new(),
        issues_receipts: false,
        receipts_keep_recurrent_state: None,
    }
}

pub(super) fn stage_topology_from_load(
    _node_id: EndpointId,
    load: &crate::inference::skippy::StageLoadRequest,
) -> StageTopologyInstance {
    StageTopologyInstance {
        topology_id: load.topology_id.clone(),
        run_id: load.run_id.clone(),
        model_id: load.model_id.clone(),
        package_ref: load.package_ref.clone(),
        manifest_sha256: load.manifest_sha256.clone(),
        admissions: BTreeMap::from([(load.stage_id.clone(), load.admission.clone())]),
        stages: load
            .topology_stages
            .iter()
            .map(|stage| StageAssignment {
                stage_id: stage.stage_id.clone(),
                stage_index: stage.stage_index,
                node_id: stage.node_id,
                layer_start: stage.layer_start,
                layer_end: stage.layer_end,
                endpoint: StageEndpoint {
                    bind_addr: stage.bind_addr.clone(),
                },
            })
            .collect(),
    }
}

pub(super) fn stage_control_request_to_proto(
    requester_id: EndpointId,
    request: crate::inference::skippy::StageControlRequest,
) -> anyhow::Result<skippy_stage_proto::StageControlRequest> {
    use skippy_stage_proto::stage_control_request::Command;

    let command = match request {
        crate::inference::skippy::StageControlRequest::Claim(claim) => {
            Command::ClaimCoordinator(stage_coordinator_claim_to_proto(claim))
        }
        crate::inference::skippy::StageControlRequest::Load(load) => {
            anyhow::ensure!(
                !load.local_source_required
                    && !crate::inference::skippy::is_content_addressed_gguf_ref(&load.package_ref),
                "local-required stage load must use the fail-closed LoadLocal command"
            );
            Command::LoadStage(stage_load_to_proto(load))
        }
        crate::inference::skippy::StageControlRequest::LoadLocal(mut load) => {
            // The command discriminant is the fail-closed contract. Do not let
            // a stale or manually constructed domain request weaken it by
            // carrying the fallback policy bit.
            load.local_source_required = true;
            Command::LoadLocalStage(stage_load_to_proto(load))
        }
        crate::inference::skippy::StageControlRequest::Stop(stop) => {
            Command::StopStage(skippy_stage_proto::StopStage {
                topology_id: stop.topology_id,
                run_id: stop.run_id,
                stage_id: stop.stage_id,
                shutdown_generation: stop.shutdown_generation,
                coordinator_term: stop.coordinator_term,
            })
        }
        crate::inference::skippy::StageControlRequest::Status(status) => {
            Command::GetStageStatus(skippy_stage_proto::GetStageStatus {
                topology_id: status.topology_id,
                run_id: status.run_id,
                stage_id: status.stage_id,
            })
        }
        crate::inference::skippy::StageControlRequest::Inventory(inventory) => {
            Command::GetLayerInventory(skippy_stage_proto::GetLayerInventory {
                model_id: inventory.model_id,
                runtime_profile: inventory.runtime_profile,
                package_ref: inventory.package_ref,
                manifest_sha256: inventory.manifest_sha256,
                expected_source_model_sha256: inventory.expected_source_model_sha256,
                source_resolution_policy: source_resolution_policy_to_proto(
                    inventory.local_source_required,
                ) as i32,
            })
        }
    };

    let frame = skippy_stage_proto::StageControlRequest {
        r#gen: skippy_protocol::STAGE_PROTOCOL_GENERATION,
        requester_id: requester_id.as_bytes().to_vec(),
        command: Some(command),
        traceparent: None,
        tracestate: None,
    };
    skippy_protocol::validate_stage_control_request(&frame)
        .map_err(|error| anyhow::anyhow!("invalid outbound stage-control request: {error}"))?;
    Ok(frame)
}

pub(super) fn stage_load_to_proto(
    load: crate::inference::skippy::StageLoadRequest,
) -> skippy_stage_proto::LoadStage {
    skippy_stage_proto::LoadStage {
        topology_id: load.topology_id,
        run_id: load.run_id,
        model_id: load.model_id,
        runtime_profile: load.runtime_profile,
        backend: load.backend,
        package_ref: load.package_ref,
        manifest_sha256: load.manifest_sha256,
        stage_id: load.stage_id,
        stage_index: load.stage_index,
        layer_start: load.layer_start,
        layer_end: load.layer_end,
        source_model_bytes: load.source_model_bytes,
        source_model_sha256: load.source_model_sha256,
        source_resolution_policy: source_resolution_policy_to_proto(load.local_source_required)
            as i32,
        projector_use_gpu: load.projector_use_gpu,
        media_marker: load.media_marker,
        image_min_tokens: load.image_min_tokens,
        image_max_tokens: load.image_max_tokens,
        batch_max_tokens: load.batch_max_tokens,
        glm_dsa_policy: stage_glm_dsa_policy_to_proto(load.glm_dsa_policy) as i32,
        generation_signal_window: load.generation_signal_window,
        selected_device: load.selected_device.map(stage_device_to_proto),
        ctx_size: load.ctx_size,
        lane_count: load.lane_count,
        continuous_batching: load.continuous_batching,
        last_stage_decode_batch: load.last_stage_decode_batch,
        n_batch: load.n_batch,
        n_ubatch: load.n_ubatch,
        n_gpu_layers: load.n_gpu_layers,
        mmap: load.mmap,
        mlock: Some(load.mlock),
        cache_type_k: load.cache_type_k,
        cache_type_v: load.cache_type_v,
        flash_attn_type: stage_flash_attn_type_to_proto(load.flash_attn_type) as i32,
        runtime_settings: Some(stage_runtime_settings_to_proto(load.runtime_settings)),
        native_mtp_enabled: Some(load.native_mtp_enabled),
        dflash: load.dflash.as_ref().map(stage_dflash_to_proto),
        issue_receipts: load.issue_receipts,
        shutdown_generation: load.shutdown_generation,
        coordinator_term: load.coordinator_term,
        coordinator_id: load.coordinator_id.map(|id| id.to_string()),
        lease_until_unix_ms: load.lease_until_unix_ms,
        load_mode: match load.load_mode {
            skippy_protocol::LoadMode::RuntimeSlice => {
                skippy_stage_proto::StageLoadMode::RuntimeSlice as i32
            }
            skippy_protocol::LoadMode::LayerPackage => {
                skippy_stage_proto::StageLoadMode::LayerPackage as i32
            }
            skippy_protocol::LoadMode::ArtifactSlice => {
                skippy_stage_proto::StageLoadMode::ArtifactSlice as i32
            }
        },
        upstream: load.upstream.map(stage_peer_to_proto),
        downstream: load.downstream.map(stage_peer_to_proto),
        admission: Some(load.admission.into()),
        participant_set_hash: load.participant_set_hash,
        topology_hash: load.topology_hash,
        activation_codec: stage_activation_codec_to_proto(load.activation_codec) as i32,
        activation_codec_policy: stage_activation_codec_policy_to_proto(
            load.activation_codec_policy,
        ) as i32,
        topology_stages: load
            .topology_stages
            .into_iter()
            .map(stage_topology_stage_to_proto)
            .collect(),
    }
}

fn stage_topology_stage_to_proto(
    stage: crate::inference::skippy::StageTopologyStageDescriptor,
) -> skippy_stage_proto::StageTopologyStage {
    skippy_stage_proto::StageTopologyStage {
        stage_id: stage.stage_id,
        stage_index: stage.stage_index,
        node_id: stage.node_id.as_bytes().to_vec(),
        layer_start: stage.layer_start,
        layer_end: stage.layer_end,
    }
}

fn stage_runtime_settings_to_proto(
    settings: crate::inference::skippy::StageLoadRuntimeSettings,
) -> skippy_stage_proto::StageLoadRuntimeSettings {
    skippy_stage_proto::StageLoadRuntimeSettings {
        repack: Some(settings.repack),
        op_offload: settings.op_offload,
        no_host_buffer: Some(settings.no_host_buffer),
        check_tensors: Some(settings.check_tensors),
        direct_io: Some(settings.direct_io),
        main_gpu: settings.main_gpu,
        split_mode: Some(match settings.split_mode {
            skippy_protocol::SplitMode::Auto => -1,
            skippy_protocol::SplitMode::None => 0,
            skippy_protocol::SplitMode::Layer => 1,
            skippy_protocol::SplitMode::Row => 2,
            skippy_protocol::SplitMode::Tensor => 3,
        }),
        kv_offload: settings.kv_offload,
        kv_unified: settings.kv_unified,
        swa_full: settings.swa_full,
        cache_idle_slots: settings.cache_idle_slots,
        cpu_moe: settings.host_experts.cpu_moe,
        n_cpu_moe: settings.host_experts.n_cpu_moe,
        activation_codec_policy: stage_activation_codec_policy_to_proto(
            settings.activation_codec_policy,
        ) as i32,
    }
}

pub(super) fn stage_coordinator_claim_to_proto(
    claim: crate::inference::skippy::StageCoordinatorClaim,
) -> skippy_stage_proto::ClaimCoordinator {
    skippy_stage_proto::ClaimCoordinator {
        model_id: claim.model_id,
        package_ref: claim.package_ref,
        manifest_sha256: claim.manifest_sha256,
        topology_id: claim.topology_id,
        run_id: claim.run_id,
        coordinator_id: claim.coordinator_id,
        coordinator_term: claim.coordinator_term,
        participant_set_hash: claim.participant_set_hash,
        topology_hash: claim.topology_hash,
        lease_until_unix_ms: claim.lease_until_unix_ms,
    }
}

pub(super) fn stage_peer_to_proto(
    peer: crate::inference::skippy::StagePeerDescriptor,
) -> skippy_stage_proto::StagePeer {
    skippy_stage_proto::StagePeer {
        stage_id: peer.stage_id,
        stage_index: peer.stage_index,
        node_id: peer.node_id.map(|id| id.as_bytes().to_vec()),
    }
}

pub(super) fn stage_device_to_proto(
    device: skippy_protocol::StageDevice,
) -> skippy_stage_proto::StageDevice {
    skippy_stage_proto::StageDevice {
        backend_device: device.backend_device,
        stable_id: device.stable_id,
        index: device.index.map(|value| value as u64),
        vram_bytes: device.vram_bytes,
    }
}

pub(super) fn stage_control_request_from_proto(
    frame: skippy_stage_proto::StageControlRequest,
) -> anyhow::Result<crate::inference::skippy::StageControlRequest> {
    use skippy_stage_proto::stage_control_request::Command;

    // The frame's requester_id is the authenticated QUIC peer identity: the
    // inbound decode pins it against the connection before conversion
    // (#2217). Commands that carry a self-asserted coordinator identity must
    // be issued by that identity, or they never reach the stage transition.
    // Stop/Status/Inventory carry no identity in the command body; they are
    // bound to the requester downstream, where the running stage and topology
    // state live.
    let requester_id =
        endpoint_id_from_bytes(frame.requester_id).context("invalid stage control requester_id")?;

    match frame
        .command
        .ok_or_else(|| anyhow::anyhow!("missing stage control command"))?
    {
        Command::ClaimCoordinator(claim) => {
            let claim = stage_coordinator_claim_from_proto(claim)?;
            anyhow::ensure!(
                claim.coordinator_id.parse::<EndpointId>().ok() == Some(requester_id),
                "stage claim coordinator identity does not match the authenticated requester"
            );
            Ok(crate::inference::skippy::StageControlRequest::Claim(claim))
        }
        Command::LoadStage(load) => {
            let load = stage_load_from_proto(load)?;
            stage_load_requester_matches(&load, requester_id)?;
            Ok(crate::inference::skippy::StageControlRequest::Load(load))
        }
        Command::LoadLocalStage(load) => {
            let mut load = stage_load_from_proto(load)?;
            // Preserve the command-level invariant even if this conversion is
            // called on a frame that did not pass the wire validator first.
            load.local_source_required = true;
            stage_load_requester_matches(&load, requester_id)?;
            Ok(crate::inference::skippy::StageControlRequest::LoadLocal(
                load,
            ))
        }
        Command::StopStage(stop) => Ok(crate::inference::skippy::StageControlRequest::Stop(
            crate::inference::skippy::StageStopRequest {
                topology_id: stop.topology_id,
                run_id: stop.run_id,
                stage_id: stop.stage_id,
                shutdown_generation: stop.shutdown_generation,
                coordinator_term: stop.coordinator_term,
            },
        )),
        Command::GetStageStatus(status) => {
            Ok(crate::inference::skippy::StageControlRequest::Status(
                crate::inference::skippy::StageStatusFilter {
                    topology_id: status.topology_id,
                    run_id: status.run_id,
                    stage_id: status.stage_id,
                },
            ))
        }
        Command::GetLayerInventory(inventory) => {
            Ok(crate::inference::skippy::StageControlRequest::Inventory(
                crate::inference::skippy::StageInventoryRequest {
                    model_id: inventory.model_id,
                    runtime_profile: inventory.runtime_profile,
                    package_ref: inventory.package_ref,
                    manifest_sha256: inventory.manifest_sha256,
                    expected_source_model_sha256: inventory.expected_source_model_sha256,
                    local_source_required: source_resolution_policy_from_proto(
                        inventory.source_resolution_policy,
                    )?,
                },
            ))
        }
    }
}

/// A claimed load must be issued by the coordinator identity it names
/// (#2217). An unbound load (no coordinator identity) keeps converting at the
/// wire boundary; the execution boundary rejects it where it would fence a
/// coordinator-bound stage.
fn stage_load_requester_matches(
    load: &crate::inference::skippy::StageLoadRequest,
    requester_id: EndpointId,
) -> anyhow::Result<()> {
    if let Some(coordinator_id) = load.coordinator_id {
        anyhow::ensure!(
            coordinator_id == requester_id,
            "stage load coordinator identity does not match the authenticated requester"
        );
    }
    Ok(())
}

pub(super) fn stage_load_from_proto(
    load: skippy_stage_proto::LoadStage,
) -> anyhow::Result<crate::inference::skippy::StageLoadRequest> {
    let local_source_required = source_resolution_policy_from_proto(load.source_resolution_policy)?;
    let admission = load
        .admission
        .clone()
        .ok_or_else(|| anyhow::anyhow!("stage load missing admission descriptor"))?
        .try_into()
        .map_err(|error| anyhow::anyhow!("invalid stage load admission descriptor: {error}"))?;
    Ok(crate::inference::skippy::StageLoadRequest {
        topology_id: load.topology_id,
        run_id: load.run_id,
        model_id: load.model_id,
        runtime_profile: load.runtime_profile,
        backend: load.backend,
        package_ref: load.package_ref,
        manifest_sha256: load.manifest_sha256,
        stage_id: load.stage_id,
        stage_index: load.stage_index,
        layer_start: load.layer_start,
        layer_end: load.layer_end,
        admission,
        participant_set_hash: load.participant_set_hash,
        topology_hash: load.topology_hash,
        activation_codec: stage_activation_codec_from_proto(load.activation_codec)?,
        activation_codec_policy: stage_activation_codec_policy_from_proto(
            load.activation_codec_policy,
        )?,
        topology_stages: load
            .topology_stages
            .into_iter()
            .map(stage_topology_stage_from_proto)
            .collect::<anyhow::Result<Vec<_>>>()?,
        model_path: None,
        source_model_bytes: load.source_model_bytes,
        source_model_sha256: load.source_model_sha256,
        local_source_required,
        projector_path: None,
        projector_use_gpu: load.projector_use_gpu,
        media_marker: load.media_marker,
        image_min_tokens: load.image_min_tokens,
        image_max_tokens: load.image_max_tokens,
        batch_max_tokens: load.batch_max_tokens,
        glm_dsa_policy: stage_glm_dsa_policy_from_proto(load.glm_dsa_policy),
        generation_signal_window: load.generation_signal_window,
        selected_device: load
            .selected_device
            .map(stage_device_from_proto)
            .transpose()?,
        // The receiving host owns the stage listener.
        bind_addr: "127.0.0.1:0".to_string(),
        ctx_size: load.ctx_size,
        lane_count: if load.lane_count == 0 {
            4
        } else {
            load.lane_count
        },
        continuous_batching: load.continuous_batching,
        last_stage_decode_batch: load.last_stage_decode_batch,
        n_batch: load.n_batch,
        n_ubatch: load.n_ubatch,
        n_gpu_layers: load.n_gpu_layers,
        mmap: load.mmap,
        mlock: load.mlock.unwrap_or(false),
        cache_type_k: load.cache_type_k,
        cache_type_v: load.cache_type_v,
        flash_attn_type: stage_flash_attn_type_from_proto(load.flash_attn_type),
        runtime_settings: stage_runtime_settings_from_proto(load.runtime_settings)?,
        native_mtp_enabled: load.native_mtp_enabled.unwrap_or(true),
        dflash: load.dflash.map(stage_dflash_from_proto),
        issue_receipts: load.issue_receipts,
        shutdown_generation: load.shutdown_generation,
        coordinator_term: load.coordinator_term,
        coordinator_id: load
            .coordinator_id
            .map(|id| id.parse())
            .transpose()
            .context("invalid stage load coordinator_id")?,
        lease_until_unix_ms: load.lease_until_unix_ms,
        load_mode: stage_load_mode_from_proto(load.load_mode)?,
        upstream: load.upstream.map(stage_peer_from_proto).transpose()?,
        downstream: load.downstream.map(stage_peer_from_proto).transpose()?,
    })
}

fn stage_topology_stage_from_proto(
    stage: skippy_stage_proto::StageTopologyStage,
) -> anyhow::Result<crate::inference::skippy::StageTopologyStageDescriptor> {
    Ok(crate::inference::skippy::StageTopologyStageDescriptor {
        stage_id: stage.stage_id,
        stage_index: stage.stage_index,
        node_id: endpoint_id_from_bytes(stage.node_id).context("invalid topology stage node_id")?,
        layer_start: stage.layer_start,
        layer_end: stage.layer_end,
        bind_addr: String::new(),
    })
}

fn stage_runtime_settings_from_proto(
    settings: Option<skippy_stage_proto::StageLoadRuntimeSettings>,
) -> anyhow::Result<crate::inference::skippy::StageLoadRuntimeSettings> {
    let Some(settings) = settings else {
        return Ok(crate::inference::skippy::StageLoadRuntimeSettings::default());
    };
    Ok(crate::inference::skippy::StageLoadRuntimeSettings {
        repack: settings.repack.unwrap_or(false),
        op_offload: settings.op_offload,
        no_host_buffer: settings.no_host_buffer.unwrap_or(false),
        check_tensors: settings.check_tensors.unwrap_or(false),
        direct_io: settings.direct_io.unwrap_or(false),
        main_gpu: settings.main_gpu,
        split_mode: match settings.split_mode.unwrap_or(-1) {
            0 => skippy_protocol::SplitMode::None,
            1 => skippy_protocol::SplitMode::Layer,
            2 => skippy_protocol::SplitMode::Row,
            3 => skippy_protocol::SplitMode::Tensor,
            _ => skippy_protocol::SplitMode::Auto,
        },
        kv_offload: settings.kv_offload,
        kv_unified: settings.kv_unified,
        swa_full: settings.swa_full,
        cache_idle_slots: settings.cache_idle_slots,
        host_experts: skippy_protocol::HostExpertPolicy {
            cpu_moe: settings.cpu_moe,
            n_cpu_moe: settings.n_cpu_moe,
        },
        activation_codec_policy: stage_activation_codec_policy_from_proto(
            settings.activation_codec_policy,
        )?,
    })
}

pub(super) fn stage_coordinator_claim_from_proto(
    claim: skippy_stage_proto::ClaimCoordinator,
) -> anyhow::Result<crate::inference::skippy::StageCoordinatorClaim> {
    Ok(crate::inference::skippy::StageCoordinatorClaim {
        model_id: claim.model_id,
        package_ref: claim.package_ref,
        manifest_sha256: claim.manifest_sha256,
        topology_id: claim.topology_id,
        run_id: claim.run_id,
        coordinator_id: claim.coordinator_id,
        coordinator_term: claim.coordinator_term,
        participant_set_hash: claim.participant_set_hash,
        topology_hash: claim.topology_hash,
        lease_until_unix_ms: claim.lease_until_unix_ms,
    })
}

pub(super) fn stage_device_from_proto(
    device: skippy_stage_proto::StageDevice,
) -> anyhow::Result<skippy_protocol::StageDevice> {
    Ok(skippy_protocol::StageDevice {
        backend_device: device.backend_device,
        stable_id: device.stable_id,
        index: device
            .index
            .map(usize::try_from)
            .transpose()
            .context("stage selected_device.index exceeds usize")?,
        vram_bytes: device.vram_bytes,
    })
}

pub(super) fn stage_peer_from_proto(
    peer: skippy_stage_proto::StagePeer,
) -> anyhow::Result<crate::inference::skippy::StagePeerDescriptor> {
    Ok(crate::inference::skippy::StagePeerDescriptor {
        persistent_lane_marker: false,
        stage_id: peer.stage_id,
        stage_index: peer.stage_index,
        endpoint: String::new(),
        node_id: peer
            .node_id
            .map(endpoint_id_from_bytes)
            .transpose()
            .context("invalid stage peer node_id")?,
    })
}

pub(super) fn stage_load_mode_from_proto(value: i32) -> anyhow::Result<skippy_protocol::LoadMode> {
    match skippy_stage_proto::StageLoadMode::try_from(value) {
        Ok(skippy_stage_proto::StageLoadMode::RuntimeSlice) => {
            Ok(skippy_protocol::LoadMode::RuntimeSlice)
        }
        Ok(skippy_stage_proto::StageLoadMode::LayerPackage) => {
            Ok(skippy_protocol::LoadMode::LayerPackage)
        }
        Ok(skippy_stage_proto::StageLoadMode::ArtifactSlice) => {
            Ok(skippy_protocol::LoadMode::ArtifactSlice)
        }
        Ok(skippy_stage_proto::StageLoadMode::Unspecified) | Err(_) => {
            anyhow::bail!("unsupported generation-11 stage load mode {value}")
        }
    }
}

fn stage_activation_codec_to_proto(
    codec: skippy_protocol::StageActivationCodec,
) -> skippy_stage_proto::StageActivationCodec {
    match codec {
        skippy_protocol::StageActivationCodec::RawF32V1 => {
            skippy_stage_proto::StageActivationCodec::RawF32V1
        }
        skippy_protocol::StageActivationCodec::F16RneV1 => {
            skippy_stage_proto::StageActivationCodec::F16RneV1
        }
        skippy_protocol::StageActivationCodec::Bf16RneV1 => {
            skippy_stage_proto::StageActivationCodec::Bf16RneV1
        }
        skippy_protocol::StageActivationCodec::S8RowF32RneV1 => {
            skippy_stage_proto::StageActivationCodec::S8RowF32RneV1
        }
        skippy_protocol::StageActivationCodec::Fp8E4m3RowF32RneV1 => {
            skippy_stage_proto::StageActivationCodec::Fp8E4m3RowF32RneV1
        }
        skippy_protocol::StageActivationCodec::Fp8E4m3Block32E8m0RneV1 => {
            skippy_stage_proto::StageActivationCodec::Fp8E4m3Block32E8m0RneV1
        }
        skippy_protocol::StageActivationCodec::Fp8E5m2RowF32RneV1 => {
            skippy_stage_proto::StageActivationCodec::Fp8E5m2RowF32RneV1
        }
        skippy_protocol::StageActivationCodec::Turbo4Group128V1 => {
            skippy_stage_proto::StageActivationCodec::Turbo4Group128V1
        }
    }
}

fn stage_activation_codec_from_proto(
    value: i32,
) -> anyhow::Result<skippy_protocol::StageActivationCodec> {
    match skippy_stage_proto::StageActivationCodec::try_from(value) {
        Ok(skippy_stage_proto::StageActivationCodec::RawF32V1) => {
            Ok(skippy_protocol::StageActivationCodec::RawF32V1)
        }
        Ok(skippy_stage_proto::StageActivationCodec::F16RneV1) => {
            Ok(skippy_protocol::StageActivationCodec::F16RneV1)
        }
        Ok(skippy_stage_proto::StageActivationCodec::Bf16RneV1) => {
            Ok(skippy_protocol::StageActivationCodec::Bf16RneV1)
        }
        Ok(skippy_stage_proto::StageActivationCodec::S8RowF32RneV1) => {
            Ok(skippy_protocol::StageActivationCodec::S8RowF32RneV1)
        }
        Ok(skippy_stage_proto::StageActivationCodec::Fp8E4m3RowF32RneV1) => {
            Ok(skippy_protocol::StageActivationCodec::Fp8E4m3RowF32RneV1)
        }
        Ok(skippy_stage_proto::StageActivationCodec::Fp8E4m3Block32E8m0RneV1) => {
            Ok(skippy_protocol::StageActivationCodec::Fp8E4m3Block32E8m0RneV1)
        }
        Ok(skippy_stage_proto::StageActivationCodec::Fp8E5m2RowF32RneV1) => {
            Ok(skippy_protocol::StageActivationCodec::Fp8E5m2RowF32RneV1)
        }
        Ok(skippy_stage_proto::StageActivationCodec::Turbo4Group128V1) => {
            Ok(skippy_protocol::StageActivationCodec::Turbo4Group128V1)
        }
        _ => anyhow::bail!("unsupported generation-11 activation codec {value}"),
    }
}

fn stage_activation_codec_policy_to_proto(
    policy: skippy_protocol::StageActivationCodecPolicy,
) -> skippy_stage_proto::StageActivationCodecPolicy {
    match policy {
        skippy_protocol::StageActivationCodecPolicy::Fixed => {
            skippy_stage_proto::StageActivationCodecPolicy::FixedV1
        }
        skippy_protocol::StageActivationCodecPolicy::AutoLosslessV1 => {
            skippy_stage_proto::StageActivationCodecPolicy::AutoLosslessV1
        }
    }
}

fn stage_activation_codec_policy_from_proto(
    value: i32,
) -> anyhow::Result<skippy_protocol::StageActivationCodecPolicy> {
    match skippy_stage_proto::StageActivationCodecPolicy::try_from(value) {
        Ok(skippy_stage_proto::StageActivationCodecPolicy::Unspecified) => {
            anyhow::bail!("generation-11 activation codec policy must be explicit")
        }
        Ok(skippy_stage_proto::StageActivationCodecPolicy::FixedV1) => {
            Ok(skippy_protocol::StageActivationCodecPolicy::Fixed)
        }
        Ok(skippy_stage_proto::StageActivationCodecPolicy::AutoLosslessV1) => {
            Ok(skippy_protocol::StageActivationCodecPolicy::AutoLosslessV1)
        }
        _ => anyhow::bail!("unsupported generation-11 activation codec policy {value}"),
    }
}

pub(super) fn stage_control_unavailable_response(
    request: crate::inference::skippy::StageControlRequest,
) -> crate::inference::skippy::StageControlResponse {
    let status = match request {
        crate::inference::skippy::StageControlRequest::Claim(claim) => {
            return crate::inference::skippy::StageControlResponse::ClaimAccepted(
                crate::inference::skippy::StageCoordinatorClaimAck {
                    accepted: false,
                    claim,
                    error: Some("stage control is not available".to_string()),
                },
            );
        }
        crate::inference::skippy::StageControlRequest::Load(load) => {
            stage_status_from_load(&load, crate::inference::skippy::StageRuntimeState::Failed)
        }
        crate::inference::skippy::StageControlRequest::LoadLocal(load) => {
            stage_status_from_load(&load, crate::inference::skippy::StageRuntimeState::Failed)
        }
        crate::inference::skippy::StageControlRequest::Stop(stop) => {
            crate::inference::skippy::StageStatusSnapshot {
                topology_id: stop.topology_id,
                run_id: stop.run_id,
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
                stage_id: stop.stage_id,
                stage_index: 0,
                layer_start: 0,
                layer_end: 0,
                admission: None,
                activation_codec: skippy_protocol::StageActivationCodec::default(),
                activation_codec_policy: Default::default(),
                state: crate::inference::skippy::StageRuntimeState::Failed,
                bind_addr: String::new(),
                input_activation_boundary: None,
                output_activation_boundary: None,
                selected_device: None,
                ctx_size: 0,
                lane_count: 0,
                n_batch: None,
                n_ubatch: None,
                flash_attn_type: skippy_protocol::FlashAttentionType::Auto,
                error: Some("stage control is not available".to_string()),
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
        crate::inference::skippy::StageControlRequest::Status(_) => {
            return crate::inference::skippy::StageControlResponse::Status(Vec::new());
        }
        crate::inference::skippy::StageControlRequest::Inventory(inventory) => {
            return crate::inference::skippy::StageControlResponse::Inventory(
                crate::inference::skippy::StageLayerInventory {
                    model_id: inventory.model_id,
                    package_ref: inventory.package_ref,
                    manifest_sha256: inventory.manifest_sha256,
                    layer_count: 0,
                    ready_ranges: Vec::new(),
                    available_ranges: Vec::new(),
                    missing_ranges: Vec::new(),
                    source_model_path: None,
                    source_model_bytes: None,
                    source_model_sha256: None,
                    content_addressed_local_source: None,
                    source_model_kind: crate::inference::skippy::SourceModelKind::Unknown,
                },
            );
        }
    };
    crate::inference::skippy::StageControlResponse::Ready(
        crate::inference::skippy::StageReadyResponse {
            accepted: false,
            removed_running_stage: false,
            status,
            error: Some("stage control is not available".to_string()),
        },
    )
}

pub(crate) fn stage_status_from_load(
    load: &crate::inference::skippy::StageLoadRequest,
    state: crate::inference::skippy::StageRuntimeState,
) -> crate::inference::skippy::StageStatusSnapshot {
    let content_addressed_ref =
        crate::inference::skippy::is_content_addressed_gguf_ref(&load.package_ref);
    crate::inference::skippy::StageStatusSnapshot {
        topology_id: load.topology_id.clone(),
        run_id: load.run_id.clone(),
        model_id: load.model_id.clone(),
        backend: load.backend.clone(),
        package_ref: Some(load.package_ref.clone()),
        manifest_sha256: Some(load.manifest_sha256.clone()),
        source_model_path: (!load.local_source_required && !content_addressed_ref)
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
        state,
        bind_addr: load.bind_addr.clone(),
        input_activation_boundary: None,
        output_activation_boundary: None,
        selected_device: load.selected_device.clone(),
        ctx_size: load.ctx_size,
        lane_count: load.lane_count,
        n_batch: load.n_batch,
        n_ubatch: load.n_ubatch,
        flash_attn_type: load.flash_attn_type,
        error: Some("stage control is not available".to_string()),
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

pub(super) fn stage_control_response_to_proto(
    response: crate::inference::skippy::StageControlResponse,
    enumerate_host: bool,
) -> skippy_stage_proto::StageControlResponse {
    use crate::inference::skippy::StageStatusSnapshot;
    use skippy_stage_proto::stage_control_response::Response;

    // Preserve the actual device in the worker's local status. Both ready
    // replies and later status queries cross the same privacy boundary.
    let peer_status = |mut status: StageStatusSnapshot| {
        if !enumerate_host {
            status.selected_device = None;
            // A live status carries server.last_error even on an unpinned
            // worker. It has no protocol-level guarantee of safe content.
            status.error = status
                .error
                .map(|_| "stage error (see worker log)".to_string());
        }
        stage_status_to_proto(status)
    };
    let response = match response {
        crate::inference::skippy::StageControlResponse::ClaimAccepted(accepted) => {
            Response::CoordinatorClaimAccepted(skippy_stage_proto::CoordinatorClaimAccepted {
                accepted: accepted.accepted,
                claim: Some(stage_coordinator_claim_to_proto(accepted.claim)),
                error: accepted.error,
            })
        }
        crate::inference::skippy::StageControlResponse::Ready(ready) => {
            // Execution errors are sanitized where they are distinguished
            // from protocol rejections. Keep e.g. session and fencing errors
            // actionable, even when a rejected stop names a pinned stage.
            Response::StageReady(skippy_stage_proto::StageReady {
                accepted: ready.accepted,
                status: Some(peer_status(ready.status)),
                error: ready.error,
            })
        }
        crate::inference::skippy::StageControlResponse::Status(statuses) => {
            Response::StageStatuses(skippy_stage_proto::StageStatusList {
                statuses: statuses.into_iter().map(peer_status).collect(),
            })
        }
        crate::inference::skippy::StageControlResponse::Inventory(inventory) => {
            Response::LayerInventory(layer_inventory_to_proto(inventory))
        }
    };

    skippy_stage_proto::StageControlResponse {
        r#gen: skippy_protocol::STAGE_PROTOCOL_GENERATION,
        response: Some(response),
    }
}

pub(super) fn stage_control_response_from_proto(
    frame: skippy_stage_proto::StageControlResponse,
) -> anyhow::Result<crate::inference::skippy::StageControlResponse> {
    use skippy_stage_proto::stage_control_response::Response;

    match frame
        .response
        .ok_or_else(|| anyhow::anyhow!("missing stage control response"))?
    {
        Response::CoordinatorClaimAccepted(accepted) => {
            let claim = accepted
                .claim
                .ok_or_else(|| anyhow::anyhow!("coordinator claim accepted missing claim"))?;
            Ok(
                crate::inference::skippy::StageControlResponse::ClaimAccepted(
                    crate::inference::skippy::StageCoordinatorClaimAck {
                        accepted: accepted.accepted,
                        claim: stage_coordinator_claim_from_proto(claim)?,
                        error: accepted.error,
                    },
                ),
            )
        }
        Response::StageReady(ready) => {
            let status = ready
                .status
                .ok_or_else(|| anyhow::anyhow!("stage ready missing status"))?;
            Ok(crate::inference::skippy::StageControlResponse::Ready(
                crate::inference::skippy::StageReadyResponse {
                    accepted: ready.accepted,
                    removed_running_stage: false,
                    status: stage_status_from_proto(status)?,
                    error: ready.error,
                },
            ))
        }
        Response::StageStatuses(statuses) => {
            Ok(crate::inference::skippy::StageControlResponse::Status(
                statuses
                    .statuses
                    .into_iter()
                    .map(stage_status_from_proto)
                    .collect::<anyhow::Result<Vec<_>>>()?,
            ))
        }
        Response::LayerInventory(inventory) => {
            Ok(crate::inference::skippy::StageControlResponse::Inventory(
                layer_inventory_from_proto(inventory)?,
            ))
        }
    }
}

pub(super) fn layer_inventory_to_proto(
    inventory: crate::inference::skippy::StageLayerInventory,
) -> skippy_stage_proto::LayerInventory {
    skippy_stage_proto::LayerInventory {
        model_id: inventory.model_id,
        package_ref: inventory.package_ref,
        manifest_sha256: inventory.manifest_sha256,
        layer_count: inventory.layer_count,
        ready_ranges: inventory
            .ready_ranges
            .into_iter()
            .map(layer_range_to_proto)
            .collect(),
        available_ranges: inventory
            .available_ranges
            .into_iter()
            .map(layer_range_to_proto)
            .collect(),
        missing_ranges: inventory
            .missing_ranges
            .into_iter()
            .map(layer_range_to_proto)
            .collect(),
        source_model_bytes: inventory.source_model_bytes,
        source_model_kind: source_model_kind_to_proto(inventory.source_model_kind) as i32,
        source_model_sha256: inventory.source_model_sha256,
        content_addressed_local_source: inventory.content_addressed_local_source,
    }
}

pub(super) fn layer_inventory_from_proto(
    inventory: skippy_stage_proto::LayerInventory,
) -> anyhow::Result<crate::inference::skippy::StageLayerInventory> {
    Ok(crate::inference::skippy::StageLayerInventory {
        model_id: inventory.model_id,
        package_ref: inventory.package_ref,
        manifest_sha256: inventory.manifest_sha256,
        layer_count: inventory.layer_count,
        ready_ranges: inventory
            .ready_ranges
            .into_iter()
            .map(layer_range_from_proto)
            .collect(),
        available_ranges: inventory
            .available_ranges
            .into_iter()
            .map(layer_range_from_proto)
            .collect(),
        missing_ranges: inventory
            .missing_ranges
            .into_iter()
            .map(layer_range_from_proto)
            .collect(),
        source_model_path: None,
        source_model_bytes: inventory.source_model_bytes,
        source_model_sha256: inventory.source_model_sha256,
        content_addressed_local_source: inventory.content_addressed_local_source,
        source_model_kind: source_model_kind_from_proto(inventory.source_model_kind),
    })
}

fn source_resolution_policy_to_proto(
    local_source_required: bool,
) -> skippy_stage_proto::SourceResolutionPolicy {
    if local_source_required {
        skippy_stage_proto::SourceResolutionPolicy::LocalRequired
    } else {
        skippy_stage_proto::SourceResolutionPolicy::Fallback
    }
}

fn source_resolution_policy_from_proto(value: i32) -> anyhow::Result<bool> {
    match skippy_stage_proto::SourceResolutionPolicy::try_from(value) {
        Ok(skippy_stage_proto::SourceResolutionPolicy::Fallback) => Ok(false),
        Ok(skippy_stage_proto::SourceResolutionPolicy::LocalRequired) => Ok(true),
        Ok(skippy_stage_proto::SourceResolutionPolicy::Unspecified) | Err(_) => {
            anyhow::bail!("unsupported generation-11 stage source resolution policy {value}")
        }
    }
}

pub(super) fn layer_range_to_proto(
    range: crate::inference::skippy::LayerRange,
) -> skippy_stage_proto::LayerRange {
    skippy_stage_proto::LayerRange {
        layer_start: range.layer_start,
        layer_end: range.layer_end,
    }
}

pub(super) fn layer_range_from_proto(
    range: skippy_stage_proto::LayerRange,
) -> crate::inference::skippy::LayerRange {
    crate::inference::skippy::LayerRange {
        layer_start: range.layer_start,
        layer_end: range.layer_end,
    }
}

pub(super) fn source_model_kind_to_proto(
    kind: crate::inference::skippy::SourceModelKind,
) -> skippy_stage_proto::SourceModelKind {
    match kind {
        crate::inference::skippy::SourceModelKind::Unknown => {
            skippy_stage_proto::SourceModelKind::Unspecified
        }
        crate::inference::skippy::SourceModelKind::LayerPackage => {
            skippy_stage_proto::SourceModelKind::LayerPackage
        }
        crate::inference::skippy::SourceModelKind::PlainGguf => {
            skippy_stage_proto::SourceModelKind::PlainGguf
        }
        crate::inference::skippy::SourceModelKind::SplitGguf => {
            skippy_stage_proto::SourceModelKind::SplitGguf
        }
    }
}

pub(super) fn source_model_kind_from_proto(
    value: i32,
) -> crate::inference::skippy::SourceModelKind {
    match skippy_stage_proto::SourceModelKind::try_from(value)
        .unwrap_or(skippy_stage_proto::SourceModelKind::Unspecified)
    {
        skippy_stage_proto::SourceModelKind::Unspecified => {
            crate::inference::skippy::SourceModelKind::Unknown
        }
        skippy_stage_proto::SourceModelKind::LayerPackage => {
            crate::inference::skippy::SourceModelKind::LayerPackage
        }
        skippy_stage_proto::SourceModelKind::PlainGguf => {
            crate::inference::skippy::SourceModelKind::PlainGguf
        }
        skippy_stage_proto::SourceModelKind::SplitGguf => {
            crate::inference::skippy::SourceModelKind::SplitGguf
        }
    }
}

pub(super) fn stage_status_to_proto(
    status: crate::inference::skippy::StageStatusSnapshot,
) -> skippy_stage_proto::StageStatus {
    use skippy_stage_proto::stage_status::AdmissionState;
    let admission_state = Some(match status.admission {
        Some(descriptor) => AdmissionState::Admitted(skippy_stage_proto::StageAdmissionAdmitted {
            descriptor: Some(descriptor.into()),
        }),
        None => AdmissionState::Idle(skippy_stage_proto::StageAdmissionIdle {}),
    });
    skippy_stage_proto::StageStatus {
        topology_id: status.topology_id,
        run_id: status.run_id,
        model_id: status.model_id,
        backend: status.backend,
        stage_id: status.stage_id,
        stage_index: status.stage_index,
        layer_start: status.layer_start,
        layer_end: status.layer_end,
        state: stage_runtime_state_to_proto(status.state) as i32,
        bind_addr: status.bind_addr,
        input_activation_boundary: status
            .input_activation_boundary
            .map(activation_boundary_to_proto),
        output_activation_boundary: status
            .output_activation_boundary
            .map(activation_boundary_to_proto),
        error: status.error,
        shutdown_generation: status.shutdown_generation,
        selected_device: status.selected_device.map(stage_device_to_proto),
        ctx_size: status.ctx_size,
        lane_count: status.lane_count,
        n_batch: status.n_batch,
        n_ubatch: status.n_ubatch,
        package_ref: status.package_ref,
        manifest_sha256: status.manifest_sha256,
        source_model_sha256: status.source_model_sha256,
        source_model_bytes: status.source_model_bytes,
        materialized_pinned: Some(status.materialized_pinned),
        flash_attn_type: stage_flash_attn_type_to_proto(status.flash_attn_type) as i32,
        coordinator_term: status.coordinator_term,
        coordinator_id: status.coordinator_id.map(|id| id.to_string()),
        lease_until_unix_ms: status.lease_until_unix_ms,
        admission_state,
        activation_codec: stage_activation_codec_to_proto(status.activation_codec) as i32,
        activation_codec_policy: stage_activation_codec_policy_to_proto(
            status.activation_codec_policy,
        ) as i32,
        compute_busy_nanos: status.compute_busy_nanos,
        compute_operations: status.compute_operations,
        compute_decode_tokens: status.compute_decode_tokens,
        compute_verify_tokens: status.compute_verify_tokens,
        dflash_draft: status.dflash_target_layers.map(|target_layers| {
            skippy_stage_proto::StageDFlashDraftStatus {
                target_layers,
                context_window: status.dflash_context_window,
                feature_encodings: status.dflash_feature_encodings.clone(),
            }
        }),
    }
}

pub(super) fn stage_status_from_proto(
    status: skippy_stage_proto::StageStatus,
) -> anyhow::Result<crate::inference::skippy::StageStatusSnapshot> {
    use skippy_stage_proto::stage_status::AdmissionState;
    let admission = match status.admission_state {
        Some(AdmissionState::Idle(_)) => None,
        Some(AdmissionState::Admitted(admitted)) => Some(
            admitted
                .descriptor
                .ok_or_else(|| anyhow::anyhow!("admitted stage status missing descriptor"))?
                .try_into()
                .map_err(|error| {
                    anyhow::anyhow!("invalid stage status admission descriptor: {error}")
                })?,
        ),
        None => return Err(anyhow::anyhow!("stage status missing admission state")),
    };
    Ok(crate::inference::skippy::StageStatusSnapshot {
        topology_id: status.topology_id,
        run_id: status.run_id,
        model_id: status.model_id,
        backend: status.backend,
        stage_id: status.stage_id,
        stage_index: status.stage_index,
        layer_start: status.layer_start,
        layer_end: status.layer_end,
        admission,
        activation_codec: stage_activation_codec_from_proto(status.activation_codec)?,
        activation_codec_policy: stage_activation_codec_policy_from_proto(
            status.activation_codec_policy,
        )?,
        state: stage_runtime_state_from_proto(status.state),
        bind_addr: status.bind_addr,
        input_activation_boundary: status
            .input_activation_boundary
            .map(activation_boundary_from_proto)
            .transpose()?,
        output_activation_boundary: status
            .output_activation_boundary
            .map(activation_boundary_from_proto)
            .transpose()?,
        selected_device: status
            .selected_device
            .map(stage_device_from_proto)
            .transpose()?,
        ctx_size: status.ctx_size,
        lane_count: if status.lane_count == 0 {
            4
        } else {
            status.lane_count
        },
        n_batch: status.n_batch,
        n_ubatch: status.n_ubatch,
        package_ref: status.package_ref,
        manifest_sha256: status.manifest_sha256,
        source_model_path: None,
        source_model_sha256: status.source_model_sha256,
        source_model_bytes: status.source_model_bytes,
        materialized_path: None,
        materialized_pinned: status.materialized_pinned.unwrap_or(false),
        projector_path: None,
        flash_attn_type: stage_flash_attn_type_from_proto(status.flash_attn_type),
        error: status.error,
        shutdown_generation: status.shutdown_generation,
        coordinator_term: status.coordinator_term,
        coordinator_id: status
            .coordinator_id
            .map(|id| id.parse())
            .transpose()
            .context("invalid stage status coordinator_id")?,
        lease_until_unix_ms: status.lease_until_unix_ms,
        compute_busy_nanos: status.compute_busy_nanos,
        compute_operations: status.compute_operations,
        compute_decode_tokens: status.compute_decode_tokens,
        compute_verify_tokens: status.compute_verify_tokens,
        dflash_context_window: status
            .dflash_draft
            .as_ref()
            .and_then(|draft| draft.context_window),
        dflash_feature_encodings: status
            .dflash_draft
            .as_ref()
            .map(|draft| draft.feature_encodings.clone())
            .unwrap_or_default(),
        dflash_target_layers: status.dflash_draft.map(|draft| draft.target_layers),
        issues_receipts: false,
        receipts_keep_recurrent_state: None,
    })
}

fn activation_boundary_to_proto(
    value: skippy_runtime::ActivationBoundaryDesc,
) -> skippy_stage_proto::ActivationBoundaryDescriptor {
    let part_count = usize::try_from(value.part_count)
        .unwrap_or(usize::MAX)
        .min(value.parts.len());
    skippy_stage_proto::ActivationBoundaryDescriptor {
        version: value.version,
        frontier_identity: value.frontier_identity.to_vec(),
        parts: value.parts[..part_count]
            .iter()
            .map(|part| skippy_stage_proto::ActivationPartDescriptor {
                identity: part.identity.to_vec(),
                ggml_type: part.ggml_type,
                rank: part.rank,
                token_axis: part.token_axis,
                flags: part.flags,
                dimensions: part.dimensions.to_vec(),
                byte_strides: part.byte_strides.to_vec(),
                payload_offset: part.payload_offset,
                payload_bytes: part.payload_bytes,
            })
            .collect(),
    }
}

fn activation_boundary_from_proto(
    value: skippy_stage_proto::ActivationBoundaryDescriptor,
) -> anyhow::Result<skippy_runtime::ActivationBoundaryDesc> {
    anyhow::ensure!(
        value.frontier_identity.len() == skippy_runtime::ACTIVATION_IDENTITY_BYTES,
        "activation frontier identity must contain exactly {} bytes",
        skippy_runtime::ACTIVATION_IDENTITY_BYTES
    );
    anyhow::ensure!(
        !value.parts.is_empty() && value.parts.len() <= skippy_runtime::ACTIVATION_MAX_PARTS,
        "activation boundary must contain between 1 and {} parts",
        skippy_runtime::ACTIVATION_MAX_PARTS
    );
    let part_count = value.parts.len();
    let mut parts =
        [skippy_runtime::ActivationPartDesc::default(); skippy_runtime::ACTIVATION_MAX_PARTS];
    for (index, part) in value.parts.into_iter().enumerate() {
        anyhow::ensure!(
            part.identity.len() == skippy_runtime::ACTIVATION_IDENTITY_BYTES,
            "activation part identity must contain exactly {} bytes",
            skippy_runtime::ACTIVATION_IDENTITY_BYTES
        );
        anyhow::ensure!(
            part.dimensions.len() == skippy_runtime::ACTIVATION_MAX_DIMS,
            "activation part dimensions must contain exactly {} entries",
            skippy_runtime::ACTIVATION_MAX_DIMS
        );
        anyhow::ensure!(
            part.byte_strides.len() == skippy_runtime::ACTIVATION_MAX_DIMS,
            "activation part byte strides must contain exactly {} entries",
            skippy_runtime::ACTIVATION_MAX_DIMS
        );
        parts[index] = skippy_runtime::ActivationPartDesc {
            identity: part.identity.try_into().expect("validated identity length"),
            ggml_type: part.ggml_type,
            rank: part.rank,
            token_axis: part.token_axis,
            flags: part.flags,
            dimensions: part
                .dimensions
                .try_into()
                .expect("validated dimensions length"),
            byte_strides: part
                .byte_strides
                .try_into()
                .expect("validated byte strides length"),
            payload_offset: part.payload_offset,
            payload_bytes: part.payload_bytes,
        };
    }
    Ok(skippy_runtime::ActivationBoundaryDesc {
        version: value.version,
        part_count: u32::try_from(part_count).expect("part count is bounded"),
        frontier_identity: value
            .frontier_identity
            .try_into()
            .expect("validated frontier identity length"),
        parts,
    })
}

pub(super) fn stage_flash_attn_type_to_proto(
    value: skippy_protocol::FlashAttentionType,
) -> skippy_stage_proto::StageFlashAttnType {
    match value {
        skippy_protocol::FlashAttentionType::Auto => skippy_stage_proto::StageFlashAttnType::Auto,
        skippy_protocol::FlashAttentionType::Disabled => {
            skippy_stage_proto::StageFlashAttnType::Disabled
        }
        skippy_protocol::FlashAttentionType::Enabled => {
            skippy_stage_proto::StageFlashAttnType::Enabled
        }
    }
}

pub(super) fn stage_flash_attn_type_from_proto(value: i32) -> skippy_protocol::FlashAttentionType {
    match skippy_stage_proto::StageFlashAttnType::try_from(value)
        .unwrap_or(skippy_stage_proto::StageFlashAttnType::Unspecified)
    {
        skippy_stage_proto::StageFlashAttnType::Unspecified
        | skippy_stage_proto::StageFlashAttnType::Auto => skippy_protocol::FlashAttentionType::Auto,
        skippy_stage_proto::StageFlashAttnType::Disabled => {
            skippy_protocol::FlashAttentionType::Disabled
        }
        skippy_stage_proto::StageFlashAttnType::Enabled => {
            skippy_protocol::FlashAttentionType::Enabled
        }
    }
}

fn stage_glm_dsa_policy_to_proto(
    value: skippy_protocol::GlmDsaPolicy,
) -> skippy_stage_proto::StageGlmDsaPolicy {
    match value {
        skippy_protocol::GlmDsaPolicy::Auto => skippy_stage_proto::StageGlmDsaPolicy::Auto,
        skippy_protocol::GlmDsaPolicy::V1 => skippy_stage_proto::StageGlmDsaPolicy::V1,
    }
}

fn stage_glm_dsa_policy_from_proto(value: i32) -> skippy_protocol::GlmDsaPolicy {
    match skippy_stage_proto::StageGlmDsaPolicy::try_from(value)
        .unwrap_or(skippy_stage_proto::StageGlmDsaPolicy::Auto)
    {
        skippy_stage_proto::StageGlmDsaPolicy::Auto => skippy_protocol::GlmDsaPolicy::Auto,
        skippy_stage_proto::StageGlmDsaPolicy::V1 => skippy_protocol::GlmDsaPolicy::V1,
    }
}

pub(super) fn stage_runtime_state_from_proto(
    value: i32,
) -> crate::inference::skippy::StageRuntimeState {
    match skippy_stage_proto::StageRuntimeState::try_from(value)
        .unwrap_or(skippy_stage_proto::StageRuntimeState::Failed)
    {
        skippy_stage_proto::StageRuntimeState::Starting => {
            crate::inference::skippy::StageRuntimeState::Starting
        }
        skippy_stage_proto::StageRuntimeState::Ready => {
            crate::inference::skippy::StageRuntimeState::Ready
        }
        skippy_stage_proto::StageRuntimeState::Stopping => {
            crate::inference::skippy::StageRuntimeState::Stopping
        }
        skippy_stage_proto::StageRuntimeState::Stopped
        | skippy_stage_proto::StageRuntimeState::Unspecified => {
            crate::inference::skippy::StageRuntimeState::Stopped
        }
        skippy_stage_proto::StageRuntimeState::Failed => {
            crate::inference::skippy::StageRuntimeState::Failed
        }
    }
}

pub(super) fn stage_runtime_state_to_proto(
    state: crate::inference::skippy::StageRuntimeState,
) -> skippy_stage_proto::StageRuntimeState {
    match state {
        crate::inference::skippy::StageRuntimeState::Starting => {
            skippy_stage_proto::StageRuntimeState::Starting
        }
        crate::inference::skippy::StageRuntimeState::Ready => {
            skippy_stage_proto::StageRuntimeState::Ready
        }
        crate::inference::skippy::StageRuntimeState::Stopping => {
            skippy_stage_proto::StageRuntimeState::Stopping
        }
        crate::inference::skippy::StageRuntimeState::Stopped => {
            skippy_stage_proto::StageRuntimeState::Stopped
        }
        crate::inference::skippy::StageRuntimeState::Failed => {
            skippy_stage_proto::StageRuntimeState::Failed
        }
    }
}

fn stage_dflash_to_proto(
    plan: &skippy_serving::split_dflash::SplitDFlashStage,
) -> skippy_stage_proto::StageDFlashPlan {
    skippy_stage_proto::StageDFlashPlan {
        target_layers: plan.target_layers.clone(),
        max_draft_tokens: plan
            .max_draft_tokens
            .map(|tokens| u32::try_from(tokens).unwrap_or(u32::MAX)),
        draft_n_gpu_layers: plan.draft_n_gpu_layers,
        draft_device: plan.draft_device.clone(),
        feature_encoding: plan
            .feature_encoding
            .map(|encoding| encoding.as_str().to_string()),
        draft_source: plan.draft_source.as_ref().map(|source| {
            skippy_stage_proto::StageDFlashDraftSource {
                repo: source.repo.clone(),
                revision: source.revision.clone(),
                file: source.file.clone(),
                sha256: source.sha256.clone(),
                bytes: source.bytes,
            }
        }),
    }
}

fn stage_dflash_from_proto(
    plan: skippy_stage_proto::StageDFlashPlan,
) -> skippy_serving::split_dflash::SplitDFlashStage {
    skippy_serving::split_dflash::SplitDFlashStage {
        target_layers: plan.target_layers,
        draft_model_path: None,
        max_draft_tokens: plan.max_draft_tokens.map(|tokens| tokens as usize),
        draft_n_gpu_layers: plan.draft_n_gpu_layers,
        draft_device: plan.draft_device,
        feature_encoding: plan
            .feature_encoding
            .as_deref()
            .and_then(skippy_runtime::DFlashFeatureEncoding::parse),
        draft_source: plan.draft_source.map(|source| {
            skippy_serving::split_dflash::SplitDFlashDraftSource {
                repo: source.repo,
                revision: source.revision,
                file: source.file,
                sha256: source.sha256,
                bytes: source.bytes,
            }
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    #[test]
    fn stage_load_wire_round_trip_preserves_runtime_controls() {
        let settings = skippy_stage_proto::StageLoadRuntimeSettings {
            repack: Some(true),
            op_offload: Some(false),
            no_host_buffer: Some(true),
            check_tensors: Some(true),
            direct_io: Some(true),
            main_gpu: Some(2),
            split_mode: Some(3),
            kv_offload: Some(false),
            kv_unified: Some(true),
            swa_full: Some(false),
            cache_idle_slots: Some(3),
            cpu_moe: Some(false),
            n_cpu_moe: Some(4),
            activation_codec_policy: skippy_stage_proto::StageActivationCodecPolicy::FixedV1 as i32,
        };
        let load = skippy_stage_proto::LoadStage {
            admission: Some(crate::inference::skippy::test_stage_admission(0, 1).into()),
            activation_codec: skippy_stage_proto::StageActivationCodec::F16RneV1 as i32,
            activation_codec_policy: skippy_stage_proto::StageActivationCodecPolicy::FixedV1 as i32,
            source_resolution_policy: skippy_stage_proto::SourceResolutionPolicy::Fallback as i32,
            load_mode: skippy_stage_proto::StageLoadMode::RuntimeSlice as i32,
            runtime_settings: Some(settings),
            ..Default::default()
        };
        let decoded = skippy_stage_proto::LoadStage::decode(load.encode_to_vec().as_slice())
            .expect("production load stage decode");
        let request = stage_load_from_proto(decoded).expect("domain load request");
        let observed = stage_load_to_proto(request)
            .runtime_settings
            .expect("runtime settings must survive production round trip");

        assert_eq!(observed, settings);
        assert_eq!(
            stage_runtime_settings_from_proto(None).unwrap(),
            crate::inference::skippy::StageLoadRuntimeSettings::default()
        );
    }

    #[test]
    fn activation_boundary_descriptor_wire_round_trip_preserves_every_field() {
        let mut parts =
            [skippy_runtime::ActivationPartDesc::default(); skippy_runtime::ACTIVATION_MAX_PARTS];
        parts[0] = skippy_runtime::ActivationPartDesc {
            identity: [0x22; skippy_runtime::ACTIVATION_IDENTITY_BYTES],
            ggml_type: skippy_runtime::GGML_TYPE_F32,
            rank: 2,
            token_axis: 1,
            flags: 0,
            dimensions: [2_560, -1, 1, 1],
            byte_strides: [4, 10_240, 10_240, 10_240],
            payload_offset: 0,
            payload_bytes: 20_480,
        };
        let expected = skippy_runtime::ActivationBoundaryDesc {
            version: skippy_runtime::ACTIVATION_BOUNDARY_DESC_VERSION,
            part_count: 1,
            frontier_identity: [0x11; skippy_runtime::ACTIVATION_IDENTITY_BYTES],
            parts,
        };
        let encoded = activation_boundary_to_proto(expected).encode_to_vec();
        let decoded = skippy_stage_proto::ActivationBoundaryDescriptor::decode(encoded.as_slice())
            .expect("decode activation boundary descriptor");

        assert_eq!(activation_boundary_from_proto(decoded).unwrap(), expected);
    }
}
