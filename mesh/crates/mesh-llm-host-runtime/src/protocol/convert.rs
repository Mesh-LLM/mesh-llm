#[cfg(test)]
use crate::mesh::RouteEntry;
use crate::mesh::{ModelDemand, NodeRole, PeerAnnouncement, RoutingTable};
use crate::network::receipt_audit::{hidden, printable_label};
use crate::protocol::NODE_PROTOCOL_GENERATION;
pub(crate) use crate::protocol::config_diagnostic::{
    config_diagnostic_to_proto, proto_config_diagnostic_to_local,
};
use anyhow::{Context, Result};
use iroh::{EndpointAddr, EndpointId};
use std::collections::{HashMap, HashSet};

mod served_descriptors;

const STAGE_GENERATION_V17: &str = "stage-generation-17";

/// Build the stage advertisement from this node's supported capabilities.
/// Bound on gossiped peer RTT entries, so a hostile peer cannot grow the map.
const MAX_PEER_RTT_ENTRIES: usize = 256;

fn skippy_stage_subprotocol(ann: &PeerAnnouncement) -> crate::proto::node::MeshSubprotocol {
    let mut features = vec![
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL.to_string(),
        // No build-time variability to gate on, unlike artifact transfer: any
        // node running this code honours `StageLoad.last_stage_decode_batch`.
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_DECODE_BATCH_POLICY_V1.to_string(),
    ];
    // Membership can clear capabilities on unsigned relays for local
    // scheduling. A V17 bundle that we relay still needs all of its features.
    if ann.local_gguf_content_id_supported || ann.stage_protocol_v17_supported {
        features
            .push(skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1.to_string());
    }
    if ann.persistent_lane_marker_supported {
        features
            .push(skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_PERSISTENT_LANE_MARKER.to_string());
    }
    if ann.stage_protocol_generation_supported {
        features.push(skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_GENERATION.to_string());
    }
    if ann.stage_protocol_v17_supported {
        features.push(STAGE_GENERATION_V17.to_string());
    }
    if ann.artifact_transfer_supported {
        features.push(skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_ARTIFACT_TRANSFER.to_string());
    }
    if ann.stage_status_list_supported || ann.stage_protocol_v17_supported {
        features.push(skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST.to_string());
    }
    crate::proto::node::MeshSubprotocol {
        name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
        major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
        features,
    }
}

fn supports_skippy_artifact_transfer(subprotocols: &[crate::proto::node::MeshSubprotocol]) -> bool {
    supports_skippy_stage_feature(
        subprotocols,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_ARTIFACT_TRANSFER,
    )
}

fn supports_skippy_status_list(subprotocols: &[crate::proto::node::MeshSubprotocol]) -> bool {
    supports_skippy_stage_feature(
        subprotocols,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST,
    )
}

fn supports_local_gguf_content_id(subprotocols: &[crate::proto::node::MeshSubprotocol]) -> bool {
    supports_skippy_stage_feature(
        subprotocols,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1,
    )
}

/// Whether a peer can act on a planned last-stage decode batching policy.
///
/// A peer predating the feature ignores `StageLoad.last_stage_decode_batch`
/// and serves correctly, just unbatched — so the operator asks for batching,
/// gets none, and sees only lower throughput with no diagnostic. That is the
/// silently-ignored-setting failure #2112 is about, which is why the
/// coordinator warns rather than leaving it to be inferred from a number.
fn supports_decode_batch_policy(subprotocols: &[crate::proto::node::MeshSubprotocol]) -> bool {
    supports_skippy_stage_feature(
        subprotocols,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_DECODE_BATCH_POLICY_V1,
    )
}

/// Accept a stage generation only when one descriptor contains its entire bundle.
fn supports_skippy_stage_generation(
    subprotocols: &[crate::proto::node::MeshSubprotocol],
    generation: &str,
) -> bool {
    let required_features = [
        generation,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1,
    ];
    subprotocols.iter().any(|subprotocol| {
        subprotocol.name == skippy_protocol::STAGE_SUBPROTOCOL_NAME
            && subprotocol.major == skippy_protocol::STAGE_SUBPROTOCOL_MAJOR
            && required_features.iter().all(|required| {
                subprotocol
                    .features
                    .iter()
                    .any(|feature| feature == required)
            })
    })
}

fn supports_skippy_stage_feature(
    subprotocols: &[crate::proto::node::MeshSubprotocol],
    expected_feature: &str,
) -> bool {
    subprotocols.iter().any(|subprotocol| {
        subprotocol.name == skippy_protocol::STAGE_SUBPROTOCOL_NAME
            && subprotocol.major == skippy_protocol::STAGE_SUBPROTOCOL_MAJOR
            && subprotocol
                .features
                .iter()
                .any(|feature| feature == expected_feature)
    })
}

fn split_optional_csv(values: Option<&str>) -> Vec<Option<String>> {
    values
        .map(|values| {
            values
                .split(',')
                .map(|value| {
                    let value = value.trim();
                    (!value.is_empty()).then(|| value.to_string())
                })
                .collect()
        })
        .unwrap_or_default()
}

fn join_optional_csv(values: &[Option<String>]) -> Option<String> {
    if values.is_empty() {
        return None;
    }

    let has_present_value = values.iter().any(|value| {
        value
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty())
    });

    if !has_present_value {
        return None;
    }

    Some(
        values
            .iter()
            .map(|value| value.clone().unwrap_or_default())
            .collect::<Vec<_>>()
            .join(","),
    )
}

fn local_owner_attestation_to_proto(
    attestation: &crate::crypto::SignedNodeOwnership,
) -> Option<crate::proto::node::SignedNodeOwnership> {
    let owner_sign_public_key = decode_local_owner_attestation_hex(
        "owner_sign_public_key",
        &attestation.claim.owner_sign_public_key,
    )?;
    let node_endpoint_id = decode_local_owner_attestation_hex(
        "node_endpoint_id",
        &attestation.claim.node_endpoint_id,
    )?;
    let signature = decode_local_owner_attestation_hex("signature", &attestation.signature)?;
    Some(crate::proto::node::SignedNodeOwnership {
        version: attestation.claim.version,
        cert_id: attestation.claim.cert_id.clone(),
        owner_id: attestation.claim.owner_id.clone(),
        owner_sign_public_key,
        node_endpoint_id,
        issued_at_unix_ms: attestation.claim.issued_at_unix_ms,
        expires_at_unix_ms: attestation.claim.expires_at_unix_ms,
        node_label: attestation.claim.node_label.clone(),
        hostname_hint: attestation.claim.hostname_hint.clone(),
        signature,
    })
}

fn decode_local_owner_attestation_hex(field_name: &str, value: &str) -> Option<Vec<u8>> {
    match hex::decode(value) {
        Ok(bytes) => Some(bytes),
        Err(err) => {
            tracing::warn!(
                "dropping local owner attestation from gossip: invalid {field_name} hex: {err}"
            );
            None
        }
    }
}

fn proto_owner_attestation_to_local(
    attestation: &crate::proto::node::SignedNodeOwnership,
) -> crate::crypto::SignedNodeOwnership {
    crate::crypto::SignedNodeOwnership {
        claim: crate::crypto::NodeOwnershipClaim {
            version: attestation.version,
            cert_id: attestation.cert_id.clone(),
            owner_id: attestation.owner_id.clone(),
            owner_sign_public_key: hex::encode(&attestation.owner_sign_public_key),
            node_endpoint_id: hex::encode(&attestation.node_endpoint_id),
            issued_at_unix_ms: attestation.issued_at_unix_ms,
            expires_at_unix_ms: attestation.expires_at_unix_ms,
            node_label: attestation.node_label.clone(),
            hostname_hint: attestation.hostname_hint.clone(),
        },
        signature: hex::encode(&attestation.signature),
    }
}

fn proto_release_attestation_to_local(
    attestation: &crate::proto::node::ReleaseBuildAttestation,
) -> crate::ReleaseBuildAttestation {
    crate::ReleaseBuildAttestation {
        version: attestation.version,
        node_version: attestation.node_version.clone(),
        build_id: attestation.build_id.clone(),
        commit: attestation.commit.clone(),
        target_triple: attestation.target_triple.clone(),
        supported_protocol_generation_min: attestation.supported_protocol_generation_min,
        supported_protocol_generation_max: attestation.supported_protocol_generation_max,
        artifact_digest: attestation.artifact_digest.clone(),
        signer_key_id: attestation.signer_key_id.clone(),
        signature_algorithm: attestation.signature_algorithm.clone(),
        signature: attestation.signature.clone(),
    }
}

fn local_source_kind_to_proto(kind: crate::mesh::ModelSourceKind) -> i32 {
    match kind {
        crate::mesh::ModelSourceKind::Catalog => {
            crate::proto::node::ModelSourceKind::Catalog as i32
        }
        crate::mesh::ModelSourceKind::HuggingFace => {
            crate::proto::node::ModelSourceKind::HuggingFace as i32
        }
        crate::mesh::ModelSourceKind::LocalGguf => {
            crate::proto::node::ModelSourceKind::LocalGguf as i32
        }
        crate::mesh::ModelSourceKind::DirectUrl => {
            crate::proto::node::ModelSourceKind::DirectUrl as i32
        }
        crate::mesh::ModelSourceKind::Unknown => {
            crate::proto::node::ModelSourceKind::Unknown as i32
        }
    }
}

fn proto_source_kind_to_local(kind: i32) -> crate::mesh::ModelSourceKind {
    match crate::proto::node::ModelSourceKind::try_from(kind)
        .unwrap_or(crate::proto::node::ModelSourceKind::Unknown)
    {
        crate::proto::node::ModelSourceKind::Catalog => crate::mesh::ModelSourceKind::Catalog,
        crate::proto::node::ModelSourceKind::HuggingFace => {
            crate::mesh::ModelSourceKind::HuggingFace
        }
        crate::proto::node::ModelSourceKind::LocalGguf => crate::mesh::ModelSourceKind::LocalGguf,
        crate::proto::node::ModelSourceKind::DirectUrl => crate::mesh::ModelSourceKind::DirectUrl,
        crate::proto::node::ModelSourceKind::Unknown
        | crate::proto::node::ModelSourceKind::Unspecified => crate::mesh::ModelSourceKind::Unknown,
    }
}

fn local_capability_level_to_proto(level: crate::models::CapabilityLevel) -> i32 {
    match level {
        crate::models::CapabilityLevel::None => crate::proto::node::CapabilityLevel::None as i32,
        crate::models::CapabilityLevel::Likely => {
            crate::proto::node::CapabilityLevel::Likely as i32
        }
        crate::models::CapabilityLevel::Supported => {
            crate::proto::node::CapabilityLevel::Supported as i32
        }
    }
}

fn proto_capability_level_to_local(level: i32) -> crate::models::CapabilityLevel {
    match crate::proto::node::CapabilityLevel::try_from(level)
        .unwrap_or(crate::proto::node::CapabilityLevel::None)
    {
        crate::proto::node::CapabilityLevel::Likely => crate::models::CapabilityLevel::Likely,
        crate::proto::node::CapabilityLevel::Supported => crate::models::CapabilityLevel::Supported,
        crate::proto::node::CapabilityLevel::None
        | crate::proto::node::CapabilityLevel::Unspecified => crate::models::CapabilityLevel::None,
    }
}

fn descriptor_identity_to_proto(
    identity: &crate::mesh::ServedModelIdentity,
) -> crate::proto::node::ServedModelIdentity {
    crate::proto::node::ServedModelIdentity {
        model_name: identity.model_name.clone(),
        is_primary: identity.is_primary,
        source_kind: local_source_kind_to_proto(identity.source_kind),
        canonical_ref: identity.canonical_ref.clone(),
        repository: identity.repository.clone(),
        revision: identity.revision.clone(),
        artifact: identity.artifact.clone(),
        local_file_name: identity.local_file_name.clone(),
        identity_hash: identity.identity_hash.clone(),
        // `weights_digest` deliberately does NOT cross the gossip wire: it is
        // a hash of file bytes only THIS node can read, so a peer receiving
        // it over gossip could never verify it against anything -- it would
        // be a claim, not a locally-checkable fact. The serving node instead
        // returns it per response to the peer that asked it to serve
        // (`x-mesh-weights-digest`), which records it as that node's
        // statement -- see `runtime/local.rs::set_local_model_weights_digest`.
    }
}

/// Decodes an identity whose model name the caller has checked. Its other texts
/// stay as the peer wrote them until the gates that name them are matched.
fn proto_identity_to_local(
    identity: &crate::proto::node::ServedModelIdentity,
) -> crate::mesh::ServedModelIdentity {
    crate::mesh::ServedModelIdentity {
        model_name: identity.model_name.clone(),
        is_primary: identity.is_primary,
        source_kind: proto_source_kind_to_local(identity.source_kind),
        canonical_ref: identity.canonical_ref.clone(),
        repository: identity.repository.clone(),
        revision: identity.revision.clone(),
        artifact: identity.artifact.clone(),
        local_file_name: identity.local_file_name.clone(),
        identity_hash: identity.identity_hash.clone(),
        // Never carried on the gossip wire (see `descriptor_identity_to_proto`)
        // -- a descriptor rebuilt from a peer's proto message has no
        // load-time weights digest to report, honestly `None`.
        weights_digest: None,
    }
}

#[cfg(test)]
mod thinking_efforts;

/// Encode optional serving metadata without inventing a class for legacy models.
fn local_model_metadata_to_proto(
    metadata: &crate::mesh::ServedModelMetadata,
) -> crate::proto::node::ServedModelMetadata {
    crate::proto::node::ServedModelMetadata {
        thinking_efforts: metadata.thinking_efforts.as_ref().map(|values| {
            crate::proto::node::ThinkingEfforts {
                values: values.clone(),
            }
        }),
        workload_class: metadata.workload_class.map(local_workload_class_to_proto),
        artifact_format: metadata.artifact_format.clone(),
        operations: metadata.operations.clone(),
        input_modalities: metadata.input_modalities.clone(),
        output_modalities: metadata.output_modalities.clone(),
        specialties: metadata
            .specialties
            .iter()
            .map(|specialty| crate::proto::node::ModelSpecialty {
                domain: specialty.domain.clone(),
                scope: specialty.scope.clone(),
                description: specialty.description.clone(),
            })
            .collect(),
        architecture: metadata.architecture.clone(),
        parameter_size: metadata.parameter_size.clone(),
        parameter_count_b: metadata.parameter_count_b,
        quant: metadata.quant.clone(),
        native_context_length: metadata.native_context_length,
        tokenizer: metadata.tokenizer.clone(),
        layer_count: metadata.layer_count,
        embedding_size: metadata.embedding_size,
        head_count: metadata.head_count,
        kv_head_count: metadata.kv_head_count,
        expert_count: metadata.expert_count,
        active_expert_count: metadata.active_expert_count,
    }
}

/// Decode serving metadata while distinguishing unknown workload values from absent fields.
fn proto_model_metadata_to_local(
    metadata: &crate::proto::node::ServedModelMetadata,
) -> crate::mesh::ServedModelMetadata {
    crate::mesh::ServedModelMetadata {
        thinking_efforts: metadata
            .thinking_efforts
            .as_ref()
            .map(|efforts| efforts.values.clone()),
        // Keep an explicit unknown descriptor: dropping it can re-enable the
        // legacy model-name fallback elsewhere in routing and gossip.
        workload_class: metadata
            .workload_class
            .and_then(proto_workload_class_to_local),
        artifact_format: metadata.artifact_format.clone(),
        operations: metadata.operations.clone(),
        input_modalities: metadata.input_modalities.clone(),
        output_modalities: metadata.output_modalities.clone(),
        specialties: metadata
            .specialties
            .iter()
            .filter(|specialty| !specialty.domain.trim().is_empty())
            .map(|specialty| crate::mesh::ModelSpecialty {
                domain: specialty.domain.clone(),
                scope: specialty.scope.clone(),
                description: specialty.description.clone(),
            })
            .collect(),
        architecture: metadata.architecture.clone(),
        parameter_size: metadata.parameter_size.clone(),
        parameter_count_b: metadata.parameter_count_b,
        quant: metadata.quant.clone(),
        native_context_length: metadata.native_context_length,
        tokenizer: metadata.tokenizer.clone(),
        layer_count: metadata.layer_count,
        embedding_size: metadata.embedding_size,
        head_count: metadata.head_count,
        kv_head_count: metadata.kv_head_count,
        expert_count: metadata.expert_count,
        active_expert_count: metadata.active_expert_count,
    }
}

/// Encode workload classes using additive protobuf discriminants.
fn local_workload_class_to_proto(workload: crate::mesh::ModelWorkloadClass) -> i32 {
    use crate::mesh::ModelWorkloadClass as Local;
    use crate::proto::node::ModelWorkloadClass as Proto;

    match workload {
        Local::CausalGeneration => Proto::CausalGeneration as i32,
        Local::Embedding => Proto::Embedding as i32,
        Local::Rerank => Proto::Rerank as i32,
        Local::EncoderDecoder => Proto::EncoderDecoder as i32,
        Local::SpeechSynthesis => Proto::SpeechSynthesis as i32,
        Local::Decision => Proto::Decision as i32,
        Local::SpeechRecognition => Proto::SpeechRecognition as i32,
        Local::DocumentOcr => Proto::DocumentOcr as i32,
        Local::ImageTextSimilarity => Proto::ImageTextSimilarity as i32,
        Local::DepthEstimation => Proto::DepthEstimation as i32,
        Local::ImageClassification => Proto::ImageClassification as i32,
        Local::Transcription => Proto::Transcription as i32,
        // Preserve explicit denial when relaying metadata. Zero is the legacy
        // unspecified value and must not erase an unknown workload.
        Local::Unknown => -1,
    }
}

/// Distinguish legacy-unspecified workload metadata from unknown future values.
fn proto_workload_class_to_local(value: i32) -> Option<crate::mesh::ModelWorkloadClass> {
    use crate::mesh::ModelWorkloadClass as Local;
    use crate::proto::node::ModelWorkloadClass as Proto;

    match Proto::try_from(value) {
        Ok(Proto::CausalGeneration) => Some(Local::CausalGeneration),
        Ok(Proto::Embedding) => Some(Local::Embedding),
        Ok(Proto::Rerank) => Some(Local::Rerank),
        Ok(Proto::EncoderDecoder) => Some(Local::EncoderDecoder),
        Ok(Proto::SpeechSynthesis) => Some(Local::SpeechSynthesis),
        Ok(Proto::Decision) => Some(Local::Decision),
        Ok(Proto::SpeechRecognition) => Some(Local::SpeechRecognition),
        Ok(Proto::DocumentOcr) => Some(Local::DocumentOcr),
        Ok(Proto::ImageTextSimilarity) => Some(Local::ImageTextSimilarity),
        Ok(Proto::DepthEstimation) => Some(Local::DepthEstimation),
        Ok(Proto::ImageClassification) => Some(Local::ImageClassification),
        Ok(Proto::Transcription) => Some(Local::Transcription),
        Ok(Proto::Unspecified) => None,
        Err(_) => Some(Local::Unknown),
    }
}

fn runtime_descriptor_to_proto(
    descriptor: &crate::mesh::ModelRuntimeDescriptor,
) -> crate::proto::node::ModelRuntimeDescriptor {
    crate::proto::node::ModelRuntimeDescriptor {
        model_name: descriptor.model_name.clone(),
        identity_hash: descriptor.identity_hash.clone(),
        context_length: descriptor.context_length,
        ready: descriptor.ready,
    }
}

fn proto_runtime_descriptor_to_local(
    descriptor: &crate::proto::node::ModelRuntimeDescriptor,
) -> crate::mesh::ModelRuntimeDescriptor {
    crate::mesh::ModelRuntimeDescriptor {
        model_name: descriptor.model_name.clone(),
        identity_hash: descriptor.identity_hash.clone(),
        context_length: descriptor.context_length,
        ready: descriptor.ready,
    }
}

fn local_gpu_info_to_proto(ann: &PeerAnnouncement) -> Vec<crate::proto::node::GpuInfo> {
    let mem_bandwidth = split_optional_csv(
        ann.gpu_mem_bandwidth_gbps
            .as_ref()
            .map(|sample| sample.csv.as_str()),
    );
    let legacy_field_count = [
        split_optional_csv(ann.gpu_vram.as_deref()).len(),
        split_optional_csv(ann.gpu_reserved_bytes.as_deref()).len(),
        mem_bandwidth.len(),
        split_optional_csv(ann.gpu_compute_tflops_fp32.as_deref()).len(),
        split_optional_csv(ann.gpu_compute_tflops_fp16.as_deref()).len(),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let names =
        crate::system::hardware::expand_gpu_names(ann.gpu_name.as_deref(), legacy_field_count);
    let vram = split_optional_csv(ann.gpu_vram.as_deref());
    let reserved = split_optional_csv(ann.gpu_reserved_bytes.as_deref());
    let fp32 = split_optional_csv(ann.gpu_compute_tflops_fp32.as_deref());
    let fp16 = split_optional_csv(ann.gpu_compute_tflops_fp16.as_deref());
    let count = [
        legacy_field_count,
        names.len(),
        vram.len(),
        reserved.len(),
        mem_bandwidth.len(),
        fp32.len(),
        fp16.len(),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);

    (0..count)
        .map(|index| crate::proto::node::GpuInfo {
            name: names.get(index).cloned(),
            vram_bytes: vram.get(index).cloned().flatten(),
            reserved_bytes: reserved.get(index).cloned().flatten(),
            mem_bandwidth_gbps: mem_bandwidth.get(index).cloned().flatten(),
            compute_tflops_fp32: fp32.get(index).cloned().flatten(),
            compute_tflops_fp16: fp16.get(index).cloned().flatten(),
        })
        .collect()
}

fn local_hardware_info_to_proto(
    ann: &PeerAnnouncement,
) -> Option<crate::proto::node::HardwareInfo> {
    let gpus = local_gpu_info_to_proto(ann);
    let memory = ann.memory.as_ref().map(local_memory_to_proto);
    if ann.hostname.is_none() && ann.is_soc.is_none() && gpus.is_empty() && memory.is_none() {
        None
    } else {
        Some(crate::proto::node::HardwareInfo {
            is_soc: ann.is_soc,
            hostname: ann.hostname.clone(),
            gpus,
            memory,
            gpu_benchmark_unix_secs: ann
                .gpu_mem_bandwidth_gbps
                .as_ref()
                .and_then(|sample| sample.measured_at_unix_secs),
        })
    }
}

fn local_memory_to_proto(memory: &crate::mesh::AdvertisedMemory) -> crate::proto::node::MemoryInfo {
    crate::proto::node::MemoryInfo {
        total_bytes: Some(memory.total_bytes),
        reserved_bytes: Some(memory.reserved_bytes),
        configured_reserve_bytes: Some(memory.configured_reserve_bytes),
        usable_bytes: Some(memory.usable_bytes),
        system_ram_bytes: memory.system_ram_bytes,
        ram_offload_bytes: Some(memory.ram_offload_bytes),
        platform_reserve_bytes: Some(memory.platform_reserve_bytes),
        worker_device_pinned: memory.worker_device_pinned.then_some(true),
    }
}

/// A peer that itemizes its capacity always sends the full partition. A block
/// missing its total or usable share, or whose reserves and usable share do
/// not add up to its total, carries nothing the breakdown can trust and is
/// dropped.
fn proto_memory_to_local(
    memory: &crate::proto::node::MemoryInfo,
) -> Option<crate::mesh::AdvertisedMemory> {
    let total_bytes = memory.total_bytes?;
    let usable_bytes = memory.usable_bytes?;
    let reserved_bytes = memory.reserved_bytes.unwrap_or(0);
    let platform_reserve_bytes = memory.platform_reserve_bytes.unwrap_or(0);
    let configured_reserve_bytes = memory.configured_reserve_bytes.unwrap_or(0);
    let partition = reserved_bytes
        .checked_add(platform_reserve_bytes)?
        .checked_add(configured_reserve_bytes)?
        .checked_add(usable_bytes)?;
    if partition != total_bytes {
        return None;
    }
    Some(crate::mesh::AdvertisedMemory {
        total_bytes,
        reserved_bytes,
        platform_reserve_bytes,
        configured_reserve_bytes,
        usable_bytes,
        system_ram_bytes: memory.system_ram_bytes,
        ram_offload_bytes: memory.ram_offload_bytes.unwrap_or(0),
        worker_device_pinned: memory.worker_device_pinned.unwrap_or(false),
    })
}

struct LegacyGpuFields {
    gpu_name: Option<String>,
    gpu_vram: Option<String>,
    gpu_reserved_bytes: Option<String>,
    gpu_mem_bandwidth_gbps: Option<String>,
    gpu_compute_tflops_fp32: Option<String>,
    gpu_compute_tflops_fp16: Option<String>,
}

/// The GPUs of a machine in one text, as older nodes send them. Each name is
/// made a label of its own: cutting the whole would lose the last ones.
fn printable_gpu_names(summary: &str) -> String {
    summary
        .split(',')
        .map(|name| printable_label(name.trim()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn proto_gpu_info_to_legacy_fields(gpus: &[crate::proto::node::GpuInfo]) -> LegacyGpuFields {
    let names: Vec<String> = gpus
        .iter()
        .filter_map(|gpu| gpu.name.as_deref().map(printable_label))
        .collect();
    let gpu_name = crate::system::hardware::summarize_gpu_name(&names);
    let gpu_vram = join_optional_csv(
        &gpus
            .iter()
            .map(|gpu| gpu.vram_bytes.clone())
            .collect::<Vec<_>>(),
    );
    let gpu_reserved_bytes = join_optional_csv(
        &gpus
            .iter()
            .map(|gpu| gpu.reserved_bytes.clone())
            .collect::<Vec<_>>(),
    );
    let gpu_mem_bandwidth_gbps = join_optional_csv(
        &gpus
            .iter()
            .map(|gpu| gpu.mem_bandwidth_gbps.clone())
            .collect::<Vec<_>>(),
    );
    let gpu_compute_tflops_fp32 = join_optional_csv(
        &gpus
            .iter()
            .map(|gpu| gpu.compute_tflops_fp32.clone())
            .collect::<Vec<_>>(),
    );
    let gpu_compute_tflops_fp16 = join_optional_csv(
        &gpus
            .iter()
            .map(|gpu| gpu.compute_tflops_fp16.clone())
            .collect::<Vec<_>>(),
    );

    LegacyGpuFields {
        gpu_name,
        gpu_vram,
        gpu_reserved_bytes,
        gpu_mem_bandwidth_gbps,
        gpu_compute_tflops_fp32,
        gpu_compute_tflops_fp16,
    }
}

pub(crate) fn sanitize_gossip_announcement_for_wire(ann: &PeerAnnouncement) -> PeerAnnouncement {
    let mut sanitized = ann.clone();
    sanitized.available_models.clear();
    sanitized.available_model_metadata.clear();
    sanitized.available_model_sizes.clear();
    sanitized.advertised_model_throughput = sanitize_model_throughput_hints_for_ann(&sanitized);
    sanitized.cache_affinity = sanitize_cache_affinity_for_ann(&sanitized);
    sanitized
}

pub(crate) fn sanitize_cache_affinity_for_ann(
    ann: &PeerAnnouncement,
) -> Option<mesh_llm_routing::cache_inventory::CacheAffinityAdvertisement> {
    let routable = routable_model_names(ann);
    let mut advertisement = ann.cache_affinity.clone()?;
    if advertisement.ttl_ms == 0
        || advertisement.ttl_ms
            > u32::try_from(mesh_llm_routing::cache_inventory::CACHE_AFFINITY_TTL.as_millis())
                .unwrap_or(u32::MAX)
    {
        return None;
    }
    advertisement.entries.retain(|entry| {
        entry.matched_tokens > 0
            && entry.tier == mesh_llm_routing::cache_inventory::CacheTier::L1
            && routable.contains(&entry.model)
    });
    advertisement
        .entries
        .truncate(mesh_llm_routing::cache_inventory::CACHE_AFFINITY_MAX_ENTRIES);
    Some(advertisement)
}

fn routable_model_names(ann: &PeerAnnouncement) -> HashSet<String> {
    let mut names = HashSet::new();
    for model in ann
        .hosted_models
        .iter()
        .flatten()
        .chain(&ann.serving_models)
    {
        let model = model.trim();
        if !model.is_empty() {
            names.insert(model.to_string());
        }
    }
    for descriptor in &ann.served_model_descriptors {
        let model = descriptor.identity.model_name.trim();
        if !model.is_empty() {
            names.insert(model.to_string());
        }
    }
    names
}

fn sanitize_model_throughput_hints_for_ann(
    ann: &PeerAnnouncement,
) -> Vec<crate::network::metrics::ModelThroughputHint> {
    let routable = routable_model_names(ann);
    if routable.is_empty() {
        return Vec::new();
    }
    crate::network::metrics::sanitize_model_throughput_hints(
        ann.advertised_model_throughput.clone(),
    )
    .into_iter()
    .filter(|hint| routable.contains(&hint.model_name))
    .collect()
}

pub(crate) fn local_role_to_proto(role: &NodeRole) -> (i32, Option<u32>) {
    match role {
        NodeRole::Worker => (crate::proto::node::NodeRole::Worker as i32, None),
        NodeRole::Host { http_port } => (
            crate::proto::node::NodeRole::Host as i32,
            Some(*http_port as u32),
        ),
        NodeRole::Client => (crate::proto::node::NodeRole::Client as i32, None),
    }
}

pub(crate) fn proto_role_to_local(role_int: i32, http_port: Option<u32>) -> NodeRole {
    match crate::proto::node::NodeRole::try_from(role_int).unwrap_or_default() {
        crate::proto::node::NodeRole::Host => NodeRole::Host {
            http_port: http_port.unwrap_or(0) as u16,
        },
        crate::proto::node::NodeRole::Client => NodeRole::Client,
        _ => NodeRole::Worker,
    }
}

fn local_throughput_hint_to_proto(
    hint: &crate::network::metrics::ModelThroughputHint,
) -> crate::proto::node::AdvertisedModelThroughput {
    use crate::network::metrics::ThroughputMeasurementKind as Kind;
    use crate::proto::node::ThroughputMeasurementKind as WireKind;
    let measurement = hint.measurement.as_ref();
    crate::proto::node::AdvertisedModelThroughput {
        model_name: hint.model_name.clone(),
        avg_tokens_per_second_milli: hint.avg_tokens_per_second_milli,
        throughput_samples: hint.throughput_samples,
        observed_at_unix_ms: measurement.map(|measurement| measurement.observed_at_unix_ms),
        window_ms: measurement
            .map(|measurement| u32::try_from(measurement.window_ms).unwrap_or(u32::MAX)),
        kind: measurement.map(|measurement| match measurement.kind {
            Kind::EndToEndAttempt => WireKind::EndToEndAttempt as i32,
            Kind::Unknown => WireKind::Unspecified as i32,
        }),
        prefill_micros_per_token: hint.prefill.map(|prefill| prefill.micros_per_token),
        prefill_observed_at_unix_ms: hint.prefill.map(|prefill| prefill.observed_at_unix_ms),
    }
}

/// The measurement travels as three optional fields; it exists only when the
/// time and the window are both present (an older sender sends neither). A
/// missing or unrecognised kind reads as unknown.
fn proto_throughput_hint_to_local(
    hint: &crate::proto::node::AdvertisedModelThroughput,
) -> crate::network::metrics::ModelThroughputHint {
    use crate::network::metrics::{ThroughputMeasurement, ThroughputMeasurementKind as Kind};
    use crate::proto::node::ThroughputMeasurementKind as WireKind;
    let measurement =
        hint.observed_at_unix_ms
            .zip(hint.window_ms)
            .map(|(observed_at_unix_ms, window_ms)| ThroughputMeasurement {
                observed_at_unix_ms,
                window_ms: u64::from(window_ms),
                kind: match hint.kind.and_then(|kind| WireKind::try_from(kind).ok()) {
                    Some(WireKind::EndToEndAttempt) => Kind::EndToEndAttempt,
                    Some(WireKind::Unspecified) | None => Kind::Unknown,
                },
            });
    crate::network::metrics::ModelThroughputHint {
        model_name: hint.model_name.clone(),
        avg_tokens_per_second_milli: hint.avg_tokens_per_second_milli,
        throughput_samples: hint.throughput_samples,
        measurement,
        // Only a dated, measured rate is kept; an older sender sends neither.
        prefill: hint
            .prefill_micros_per_token
            .zip(hint.prefill_observed_at_unix_ms)
            .filter(|(micros_per_token, _)| *micros_per_token > 0)
            .map(|(micros_per_token, observed_at_unix_ms)| {
                crate::network::metrics::PrefillMeasurement {
                    micros_per_token,
                    observed_at_unix_ms,
                }
            }),
    }
}

fn local_cache_affinity_to_proto(
    advertisement: &mesh_llm_routing::cache_inventory::CacheAffinityAdvertisement,
) -> crate::proto::node::CacheAffinityAdvertisement {
    crate::proto::node::CacheAffinityAdvertisement {
        salt: advertisement.salt.to_vec(),
        epoch: advertisement.epoch,
        generated_at_unix_ms: advertisement.generated_at_unix_ms,
        ttl_ms: advertisement.ttl_ms,
        entries: advertisement
            .entries
            .iter()
            .map(|entry| crate::proto::node::CacheAffinityEntry {
                model_name: entry.model.clone(),
                prefix_digest: entry.prefix_digest.to_vec(),
                matched_tokens: entry.matched_tokens,
                suffix_prefill_tokens: entry.suffix_prefill_tokens,
                tier: match entry.tier {
                    mesh_llm_routing::cache_inventory::CacheTier::L1 => {
                        crate::proto::node::CacheTier::L1 as i32
                    }
                    mesh_llm_routing::cache_inventory::CacheTier::L3 => {
                        crate::proto::node::CacheTier::L3 as i32
                    }
                },
                restore_micros: entry.restore_micros,
                queue_delay_micros: entry.queue_delay_micros,
                prefill_micros_per_token: entry.prefill_micros_per_token,
            })
            .collect(),
    }
}

pub(crate) fn proto_cache_affinity_to_local(
    advertisement: &crate::proto::node::CacheAffinityAdvertisement,
) -> Option<mesh_llm_routing::cache_inventory::CacheAffinityAdvertisement> {
    use mesh_llm_routing::cache_inventory::{
        CACHE_AFFINITY_DIGEST_BYTES, CACHE_AFFINITY_MAX_ENTRIES, CACHE_AFFINITY_SALT_BYTES,
        CACHE_AFFINITY_TTL, CacheAffinityAdvertisement, CacheAffinityEntry, CacheTier,
    };

    let salt: [u8; CACHE_AFFINITY_SALT_BYTES] = advertisement.salt.as_slice().try_into().ok()?;
    let max_ttl_ms = u32::try_from(CACHE_AFFINITY_TTL.as_millis()).unwrap_or(u32::MAX);
    if advertisement.ttl_ms == 0
        || advertisement.ttl_ms > max_ttl_ms
        || advertisement.entries.len() > CACHE_AFFINITY_MAX_ENTRIES
    {
        return None;
    }
    let entries = advertisement
        .entries
        .iter()
        .filter_map(|entry| {
            if entry.model_name.is_empty()
                || entry.model_name.len() > MAX_REMOTE_MODEL_NAME_BYTES
                || entry.matched_tokens == 0
                || crate::proto::node::CacheTier::try_from(entry.tier).ok()?
                    != crate::proto::node::CacheTier::L1
            {
                return None;
            }
            let prefix_digest: [u8; CACHE_AFFINITY_DIGEST_BYTES] =
                entry.prefix_digest.as_slice().try_into().ok()?;
            Some(CacheAffinityEntry {
                model: entry.model_name.clone(),
                prefix_digest,
                matched_tokens: entry.matched_tokens,
                suffix_prefill_tokens: entry.suffix_prefill_tokens,
                tier: CacheTier::L1,
                restore_micros: entry.restore_micros,
                queue_delay_micros: entry.queue_delay_micros,
                prefill_micros_per_token: entry.prefill_micros_per_token,
            })
        })
        .collect();
    let advertisement = CacheAffinityAdvertisement {
        salt,
        epoch: advertisement.epoch,
        generated_at_unix_ms: advertisement.generated_at_unix_ms,
        ttl_ms: advertisement.ttl_ms,
        entries,
    };
    advertisement
        .is_fresh_at(crate::mesh::current_time_unix_ms())
        .then_some(advertisement)
}

/// Encodes a local `PeerAnnouncement` to its wire representation, after
/// sanitizing it for outbound gossip.
pub(crate) fn local_ann_to_proto_ann(
    ann: &PeerAnnouncement,
) -> crate::proto::node::PeerAnnouncement {
    let ann = sanitize_gossip_announcement_for_wire(ann);
    let (role_int, http_port) = local_role_to_proto(&ann.role);
    let serialized_addr = serde_json::to_vec(&ann.addr).unwrap_or_default();
    let demand: Vec<crate::proto::node::ModelDemandEntry> = ann
        .model_demand
        .iter()
        .map(
            |(name, d): (&String, &ModelDemand)| crate::proto::node::ModelDemandEntry {
                model_name: name.clone(),
                last_active: d.last_active,
                request_count: d.request_count,
            },
        )
        .collect();
    let served_model_identities = ann
        .served_model_descriptors
        .iter()
        .map(|descriptor| descriptor_identity_to_proto(&descriptor.identity))
        .collect();
    let served_model_descriptors = ann
        .served_model_descriptors
        .iter()
        .map(|descriptor| crate::proto::node::ServedModelDescriptor {
            identity: Some(descriptor_identity_to_proto(&descriptor.identity)),
            capabilities_known: Some(descriptor.capabilities_known),
            requires: descriptor
                .requires
                .iter()
                .map(|r| crate::proto::node::ChannelRequirement {
                    channel: r.channel.clone(),
                    terms: r.terms.clone(),
                })
                .collect(),
            receipts: descriptor.receipts.then_some(true),
            capabilities: Some(crate::proto::node::ModelCapabilities {
                vision: local_capability_level_to_proto(descriptor.capabilities.vision),
                reasoning: local_capability_level_to_proto(descriptor.capabilities.reasoning),
                tool_use: local_capability_level_to_proto(descriptor.capabilities.tool_use),
                moe: descriptor.capabilities.moe,
                multimodal: descriptor.capabilities.multimodal,
                audio: local_capability_level_to_proto(descriptor.capabilities.audio),
                system_one: local_capability_level_to_proto(descriptor.capabilities.system_one),
            }),
            topology: descriptor.topology.as_ref().map(|topology| {
                crate::proto::node::ModelTopology {
                    moe: topology
                        .moe
                        .as_ref()
                        .map(|moe| crate::proto::node::ModelMoeInfo {
                            expert_count: moe.expert_count,
                            used_expert_count: moe.used_expert_count,
                            min_experts_per_node: moe.min_experts_per_node,
                            source: moe.source.clone(),
                            ranking_source: moe.ranking_source.clone(),
                            ranking_origin: moe.ranking_origin.clone(),
                            ranking: moe.ranking.clone(),
                            ranking_prompt_count: moe.ranking_prompt_count,
                            ranking_tokens: moe.ranking_tokens,
                            ranking_layer_scope: moe.ranking_layer_scope.clone(),
                        }),
                }
            }),
            metadata: descriptor
                .metadata
                .as_ref()
                .map(local_model_metadata_to_proto),
        })
        .collect();
    let served_model_runtime = ann
        .served_model_runtime
        .iter()
        .map(runtime_descriptor_to_proto)
        .collect();
    let hardware = local_hardware_info_to_proto(&ann);
    crate::proto::node::PeerAnnouncement {
        endpoint_id: ann.addr.id.as_bytes().to_vec(),
        role: role_int,
        http_port,
        version: ann.version.clone(),
        gpu_name: ann.gpu_name.clone(),
        hostname: ann.hostname.clone(),
        is_soc: ann.is_soc,
        gpu_vram: ann.gpu_vram.clone(),
        available_models: ann.available_models.clone(),
        serving_models: ann.serving_models.clone(),
        requested_models: ann.requested_models.clone(),
        explicit_model_interests: ann.explicit_model_interests.clone(),
        available_model_metadata: ann.available_model_metadata.clone(),
        experts_summary: ann.experts_summary.clone(),
        rtt_ms: None,
        catalog_models: ann.models.clone(),
        vram_bytes: ann.vram_bytes,
        model_source: ann.model_source.clone(),
        primary_serving: ann.serving_models.first().cloned(),
        mesh_id: ann.mesh_id.clone(),
        mesh_policy_hash: ann.mesh_policy_hash.clone(),
        demand,
        available_model_sizes: ann.available_model_sizes.clone(),
        serialized_addr,
        hosted_models: ann.hosted_models.clone().unwrap_or_default(),
        hosted_models_known: Some(ann.hosted_models.is_some()),
        legacy_lightning_offers: served_descriptors::relay_legacy_model_gates(&ann),
        served_model_identities,
        served_model_descriptors,
        served_model_runtime,
        owner_attestation: ann
            .owner_attestation
            .as_ref()
            .and_then(local_owner_attestation_to_proto),
        genesis_policy: ann
            .genesis_policy
            .as_ref()
            .map(crate::SignedMeshGenesisPolicy::to_proto),
        release_attestation: ann
            .release_attestation
            .as_ref()
            .map(crate::ReleaseBuildAttestation::to_proto),
        direct_admission_proof: ann
            .direct_admission_proof
            .as_ref()
            .map(crate::DirectNodeAdmissionProof::to_proto),
        // Legacy GPU metric fields (29-32) are populated alongside `hardware` so that
        // pre-v0.60.0 peers that do not decode the new `hardware` block can still read
        // bandwidth/tflops/reserved data from the flat fields they already know.
        gpu_mem_bandwidth_gbps: ann
            .gpu_mem_bandwidth_gbps
            .as_ref()
            .map(|sample| sample.csv.clone()),
        gpu_compute_tflops_fp32: ann.gpu_compute_tflops_fp32.clone(),
        gpu_compute_tflops_fp16: ann.gpu_compute_tflops_fp16.clone(),
        gpu_reserved_bytes: ann.gpu_reserved_bytes.clone(),
        hardware,
        first_joined_mesh_ts: ann.first_joined_mesh_ts,
        latency_ms: ann.latency_ms,
        latency_source: ann.latency_source.map(|source| source as i32),
        latency_age_ms: ann.latency_age_ms.map(|v| v as u32),
        latency_observer_id: ann
            .latency_observer_id
            .as_ref()
            .map(|id| id.as_bytes().to_vec()),
        advertised_model_throughput: sanitize_model_throughput_hints_for_ann(&ann)
            .iter()
            .map(local_throughput_hint_to_proto)
            .collect(),
        subprotocols: {
            let mut subprotocols = vec![skippy_stage_subprotocol(&ann)];
            if ann.plugin_origin_signature_supported {
                subprotocols.push(crate::proto::node::MeshSubprotocol {
                    name: mesh_llm_protocol::PLUGIN_MESH_SUBPROTOCOL.into(),
                    major: 1,
                    features: vec![mesh_llm_protocol::PLUGIN_ORIGIN_SIGNATURE_FEATURE.into()],
                });
            }
            if ann.private_routing_supported {
                subprotocols.push(crate::proto::node::MeshSubprotocol {
                    name: mesh_llm_protocol::PRIVATE_ROUTING_SUBPROTOCOL.into(),
                    major: 1,
                    features: Vec::new(),
                });
            }
            subprotocols
        },
        inference_admission_state: ann.inference_admission_state.map(|state| state as i32),
        // Sent only when set, so the bytes of a default node do not change.
        refuses_peer_model_downloads: ann.refuses_peer_model_downloads.then_some(true),
        peer_rtt_ms: ann
            .peer_rtt_ms
            .iter()
            .take(MAX_PEER_RTT_ENTRIES)
            .map(|(id, rtt)| (id.clone(), *rtt))
            .collect(),
        cache_affinity: ann
            .cache_affinity
            .as_ref()
            .map(local_cache_affinity_to_proto),
        claimed_log_head: ann
            .claimed_log_head
            .as_ref()
            .map(local_claimed_log_head_to_proto),
        // Set only on this node's own entry, when the frame is written
        // (`attach_own_plugin_keys`); never relayed.
        plugin_keys: Vec::new(),
        plugin_key_withdrawals: Vec::new(),
    }
}

/// Converts a local `ClaimedLogHead` to its wire form. No validation here:
/// this node is the one asserting the claim, not receiving it.
fn local_claimed_log_head_to_proto(
    head: &crate::mesh::ClaimedLogHead,
) -> crate::proto::node::ClaimedLogHead {
    crate::proto::node::ClaimedLogHead {
        log_id: head.log_id.clone(),
        size: head.size,
        root: head.root.clone(),
        timestamp_unix_ms: head.timestamp_unix_ms,
        claimed_signature: head.claimed_signature.clone(),
        signature_algorithm: head.signature_algorithm.clone(),
    }
}

/// Decodes a remote `ClaimedLogHead`, rejecting (as absent — never a panic,
/// never a partial struct) any field that exceeds the memory-safety bounds
/// below. mesh-llm never verifies `claimed_signature`; this only bounds
/// untrusted remote byte lengths, the same ingest hygiene already applied to
/// `CacheAffinityAdvertisement.salt` and remote model names.
fn proto_claimed_log_head_to_local(
    head: &crate::proto::node::ClaimedLogHead,
) -> Option<crate::mesh::ClaimedLogHead> {
    if head.log_id.len() > MAX_CLAIMED_LOG_ID_BYTES
        || head.root.len() > MAX_CLAIMED_LOG_ROOT_BYTES
        || head.claimed_signature.len() > MAX_CLAIMED_LOG_SIGNATURE_BYTES
        || head.signature_algorithm.len() > MAX_CLAIMED_LOG_SIGNATURE_ALGORITHM_BYTES
    {
        return None;
    }
    Some(crate::mesh::ClaimedLogHead {
        log_id: head.log_id.clone(),
        size: head.size,
        root: head.root.clone(),
        timestamp_unix_ms: head.timestamp_unix_ms,
        claimed_signature: head.claimed_signature.clone(),
        signature_algorithm: head.signature_algorithm.clone(),
    })
}

pub(crate) fn build_gossip_frame(
    anns: &[PeerAnnouncement],
    sender_id: EndpointId,
) -> crate::proto::node::GossipFrame {
    let peers: Vec<crate::proto::node::PeerAnnouncement> =
        anns.iter().map(local_ann_to_proto_ann).collect();
    crate::proto::node::GossipFrame {
        peer_index: None,
        signed_records: Vec::new(),
        signed_cache_affinity: Vec::new(),
        r#gen: NODE_PROTOCOL_GENERATION,
        sender_id: sender_id.as_bytes().to_vec(),
        peers,
    }
}

/// Upper bound on the number of model-name entries accepted from a single
/// remote peer announcement.
///
/// Peer gossip carries `serving_models` / `hosted_models` (and the other
/// model-name lists) straight through `/api/status` into the console, where
/// they are sorted and rendered one DOM element per entry. The wire frame is
/// only bounded by the generic 8 MiB control-frame ceiling, which still allows
/// hundreds of thousands of short names. Capping the list length at the trust
/// boundary stops a hostile peer from freezing another operator's dashboard
/// with an oversized (or rapidly re-advertised) model list (#860). A real node
/// serves at most a handful of models, so this ceiling is far above any
/// legitimate value.
const MAX_REMOTE_MODEL_LIST_LEN: usize = 256;

/// Upper bound on the byte length of a single remotely-advertised model name.
/// Legitimate model references (including HuggingFace repo + revision) are well
/// under this; anything larger is dropped rather than rendered.
const MAX_REMOTE_MODEL_NAME_BYTES: usize = 512;

/// Upper bound on `ClaimedLogHead.log_id`, in bytes. This is a memory-safety
/// limit on untrusted remote bytes, not a format assertion: a log id is not
/// a model name, so it gets its own constant rather than borrowing
/// `MAX_REMOTE_MODEL_NAME_BYTES`, sized to match that existing remote-string
/// cap.
const MAX_CLAIMED_LOG_ID_BYTES: usize = 512;

/// Upper bound on `ClaimedLogHead.root`, in bytes. This is a memory-safety
/// limit on untrusted remote bytes, not a format assertion: mesh-llm treats
/// the root as opaque and never verifies it, so the bound is sized generously
/// enough to admit hash schemes wider than this node's own SHA-256 (e.g.
/// SHA-512) rather than asserting our own scheme's exact length.
const MAX_CLAIMED_LOG_ROOT_BYTES: usize = 64;

/// Upper bound on `ClaimedLogHead.claimed_signature`, in bytes. Sized for
/// this node's own Ed25519 (64 bytes) and classical schemes of similar
/// size, with headroom for encoding overhead — **not** for post-quantum
/// schemes: ML-DSA-65 signatures are 3,309 bytes (NIST FIPS 204 gives the
/// ML-DSA range as 2,420-4,627 bytes), all of which this bound rejects.
/// That is deliberate, not an oversight: `claimed_log_head` rides on
/// `PeerAnnouncement`, which is gossiped to every peer, and this node never
/// verifies `claimed_signature` (see `proto_claimed_log_head_to_local`
/// above) — so a bound wide enough to admit a real PQ signature would put
/// multi-kilobyte unverified blobs on a hot broadcast path. Accepting PQ
/// claims would need a deliberate bound raise with its own rationale, not
/// a default this constant already provides.
const MAX_CLAIMED_LOG_SIGNATURE_BYTES: usize = 128;

/// Upper bound on `ClaimedLogHead.signature_algorithm`, in bytes. Same
/// memory-safety rationale as the other `ClaimedLogHead` bounds: this is an
/// untrusted remote string, not a known-set validator (mesh-llm never
/// verifies the claim, so it has no fixed list of algorithm names to check
/// against). 32 bytes comfortably fits real scheme identifiers (e.g.
/// `"ed25519"`, `"ml-dsa-65"`) while still capping the field.
const MAX_CLAIMED_LOG_SIGNATURE_ALGORITHM_BYTES: usize = 32;

/// Whether a peer's text can name a model here. With a hidden character it
/// cannot: printed, it would act on the terminal, and without the character
/// it would be the name of another model.
fn can_name_a_model(text: &str) -> bool {
    !text.contains(hidden)
}

/// Whether a name in a peer's list of models is kept.
fn keeps_model_name(name: &str) -> bool {
    name.len() <= MAX_REMOTE_MODEL_NAME_BYTES && can_name_a_model(name)
}

/// Sanitize a remotely-supplied list of model names: drop entries that exceed
/// the per-name byte cap or hold a hidden character, and keep at most
/// `MAX_REMOTE_MODEL_LIST_LEN` of them.
fn cap_remote_model_names(names: &[String]) -> Vec<String> {
    names
        .iter()
        .filter(|name| keeps_model_name(name))
        .take(MAX_REMOTE_MODEL_LIST_LEN)
        .cloned()
        .collect()
}

/// Decodes a wire `PeerAnnouncement` into its local representation, applying
/// every remote-bytes sanitization boundary (model names, node names, cache
/// affinity, claimed log head) along the way. Returns `None` if the endpoint
/// id itself is malformed.
pub(crate) fn proto_ann_to_local(
    pa: &crate::proto::node::PeerAnnouncement,
) -> Option<(EndpointAddr, PeerAnnouncement)> {
    use mesh_llm_membership::peer_state::AdvertisedGpuBandwidth;

    let id_arr: [u8; 32] = pa.endpoint_id.as_slice().try_into().ok()?;
    let pk = iroh::PublicKey::from_bytes(&id_arr).ok()?;
    let peer_id = EndpointId::from(pk);
    let addr: EndpointAddr = if !pa.serialized_addr.is_empty() {
        serde_json::from_slice(&pa.serialized_addr).unwrap_or(EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        })
    } else {
        EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        }
    };
    // Gossip keys peers by the address id. An announcement whose address
    // names a different node than its endpoint id is self-contradictory.
    if addr.id != peer_id {
        return None;
    }
    let role = proto_role_to_local(pa.role, pa.http_port);
    let model_demand: HashMap<String, ModelDemand> = pa
        .demand
        .iter()
        .filter(|e| can_name_a_model(&e.model_name))
        .map(|e| {
            (
                e.model_name.clone(),
                ModelDemand {
                    last_active: e.last_active,
                    request_count: e.request_count,
                },
            )
        })
        .collect();
    let hosted_models = pa
        .hosted_models_known
        .unwrap_or(!pa.hosted_models.is_empty())
        .then(|| cap_remote_model_names(&pa.hosted_models));
    let hardware = pa.hardware.as_ref();
    let legacy_gpu_fields = proto_gpu_info_to_legacy_fields(
        hardware
            .map(|hardware| hardware.gpus.as_slice())
            .unwrap_or(&[]),
    );
    let mut ann = PeerAnnouncement {
        addr: addr.clone(),
        role,
        first_joined_mesh_ts: pa.first_joined_mesh_ts,
        models: cap_remote_model_names(&pa.catalog_models),
        vram_bytes: pa.vram_bytes,
        // The source of the first model served. When that one is dropped, the
        // next in the list must not take its place under this source.
        model_source: pa.model_source.clone().filter(|source| {
            can_name_a_model(source)
                && pa
                    .serving_models
                    .first()
                    .is_none_or(|name| keeps_model_name(name))
        }),
        serving_models: cap_remote_model_names(&pa.serving_models),
        hosted_models,
        available_models: Vec::new(),
        requested_models: cap_remote_model_names(&pa.requested_models),
        explicit_model_interests: cap_remote_model_names(&pa.explicit_model_interests),
        version: pa.version.as_deref().map(printable_label),
        model_demand,
        mesh_id: pa.mesh_id.clone(),
        mesh_policy_hash: pa.mesh_policy_hash.clone(),
        gpu_name: legacy_gpu_fields
            .gpu_name
            .or_else(|| pa.gpu_name.as_deref().map(printable_gpu_names)),
        hostname: hardware
            .and_then(|hardware| hardware.hostname.as_deref())
            .or(pa.hostname.as_deref())
            .map(printable_label),
        is_soc: hardware.and_then(|hardware| hardware.is_soc).or(pa.is_soc),
        gpu_vram: legacy_gpu_fields.gpu_vram.or_else(|| pa.gpu_vram.clone()),
        gpu_reserved_bytes: legacy_gpu_fields
            .gpu_reserved_bytes
            .or_else(|| pa.gpu_reserved_bytes.clone()),
        // The block explains the budget it travels with; a usable share
        // larger than that budget contradicts it and is dropped, so it can
        // neither be shown nor rebroadcast.
        memory: hardware
            .and_then(|hardware| hardware.memory.as_ref())
            .and_then(proto_memory_to_local)
            .filter(|memory| memory.usable_bytes <= pa.vram_bytes),
        // A timestamp applies only to the structured GPU list it accompanied.
        gpu_mem_bandwidth_gbps: legacy_gpu_fields
            .gpu_mem_bandwidth_gbps
            .map(|csv| AdvertisedGpuBandwidth {
                csv,
                measured_at_unix_secs: hardware.and_then(|hw| hw.gpu_benchmark_unix_secs),
            })
            .or_else(|| {
                pa.gpu_mem_bandwidth_gbps
                    .clone()
                    .map(|csv| AdvertisedGpuBandwidth {
                        csv,
                        measured_at_unix_secs: None,
                    })
            }),
        gpu_compute_tflops_fp32: legacy_gpu_fields
            .gpu_compute_tflops_fp32
            .or_else(|| pa.gpu_compute_tflops_fp32.clone()),
        gpu_compute_tflops_fp16: legacy_gpu_fields
            .gpu_compute_tflops_fp16
            .or_else(|| pa.gpu_compute_tflops_fp16.clone()),
        available_model_metadata: Vec::new(),
        experts_summary: pa.experts_summary.clone(),
        available_model_sizes: HashMap::new(),
        served_model_runtime: pa
            .served_model_runtime
            .iter()
            .filter(|runtime| can_name_a_model(&runtime.model_name))
            .map(proto_runtime_descriptor_to_local)
            .collect(),
        served_model_descriptors: Vec::new(),
        owner_attestation: pa
            .owner_attestation
            .as_ref()
            .map(proto_owner_attestation_to_local),
        genesis_policy: pa
            .genesis_policy
            .as_ref()
            .and_then(|policy| crate::SignedMeshGenesisPolicy::from_proto(policy).ok()),
        release_attestation: pa
            .release_attestation
            .as_ref()
            .map(proto_release_attestation_to_local),
        direct_admission_proof: pa
            .direct_admission_proof
            .as_ref()
            .and_then(|proof| crate::DirectNodeAdmissionProof::from_proto(proof).ok()),
        artifact_transfer_supported: supports_skippy_artifact_transfer(&pa.subprotocols),
        stage_protocol_generation_supported: supports_skippy_stage_generation(
            &pa.subprotocols,
            skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_GENERATION,
        ),
        stage_protocol_v17_supported: supports_skippy_stage_generation(
            &pa.subprotocols,
            STAGE_GENERATION_V17,
        ),
        stage_status_list_supported: supports_skippy_status_list(&pa.subprotocols),
        local_gguf_content_id_supported: supports_local_gguf_content_id(&pa.subprotocols),
        decode_batch_policy_supported: supports_decode_batch_policy(&pa.subprotocols),
        plugin_origin_signature_supported: pa.subprotocols.iter().any(|subprotocol| {
            subprotocol.name == mesh_llm_protocol::PLUGIN_MESH_SUBPROTOCOL
                && subprotocol.major == 1
                && subprotocol
                    .features
                    .iter()
                    .any(|feature| feature == mesh_llm_protocol::PLUGIN_ORIGIN_SIGNATURE_FEATURE)
        }),
        private_routing_supported: pa.subprotocols.iter().any(|subprotocol| {
            subprotocol.name == mesh_llm_protocol::PRIVATE_ROUTING_SUBPROTOCOL
                && subprotocol.major == 1
        }),
        persistent_lane_marker_supported: supports_skippy_stage_feature(
            &pa.subprotocols,
            skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_PERSISTENT_LANE_MARKER,
        ),
        // Absent on older peers, which accept peer model downloads.
        refuses_peer_model_downloads: pa.refuses_peer_model_downloads.unwrap_or(false),
        peer_rtt_ms: pa
            .peer_rtt_ms
            .iter()
            .take(MAX_PEER_RTT_ENTRIES)
            .map(|(id, rtt)| (id.clone(), *rtt))
            .collect(),
        advertised_model_throughput: pa
            .advertised_model_throughput
            .iter()
            .map(proto_throughput_hint_to_local)
            .collect(),
        latency_ms: pa.latency_ms,
        latency_source: pa
            .latency_source
            .and_then(|source| crate::proto::node::LatencySource::try_from(source).ok()),
        latency_age_ms: pa.latency_age_ms.map(|v| v as u64),
        latency_observer_id: pa.latency_observer_id.as_ref().and_then(|bytes| {
            let arr: [u8; 32] = bytes.as_slice().try_into().ok()?;
            iroh::PublicKey::from_bytes(&arr).ok()
        }),
        inference_admission_state: pa
            .inference_admission_state
            .and_then(|v| crate::proto::node::InferenceAdmissionState::try_from(v).ok()),
        cache_affinity: pa
            .cache_affinity
            .as_ref()
            .and_then(proto_cache_affinity_to_local),
        claimed_log_head: pa
            .claimed_log_head
            .as_ref()
            .and_then(proto_claimed_log_head_to_local),
    };
    served_descriptors::restore_served_descriptors(pa, &mut ann)?;
    ann.advertised_model_throughput = sanitize_model_throughput_hints_for_ann(&ann);
    ann.cache_affinity = sanitize_cache_affinity_for_ann(&ann);
    Some((addr, ann))
}

pub(crate) fn routing_table_to_proto(table: &RoutingTable) -> crate::proto::node::RouteTable {
    let entries = table
        .hosts
        .iter()
        .map(|e| crate::proto::node::RouteEntry {
            endpoint_id: e.endpoint_id.as_bytes().to_vec(),
            model: e.model.clone(),
        })
        .collect();
    crate::proto::node::RouteTable {
        entries,
        mesh_id: table.mesh_id.clone(),
        r#gen: NODE_PROTOCOL_GENERATION,
    }
}

pub(crate) fn mesh_config_to_proto(
    config: &crate::plugin::MeshConfig,
) -> crate::proto::node::NodeConfigSnapshot {
    use crate::plugin::GpuAssignment;
    fn configured_model_ref(declared_ref: &str) -> crate::proto::node::ConfiguredModelRef {
        crate::proto::node::ConfiguredModelRef {
            declared_ref: declared_ref.to_string(),
            source_kind: None,
            revision: None,
        }
    }

    let assignment = match config.gpu.assignment {
        GpuAssignment::Auto => crate::proto::node::GpuAssignment::Auto as i32,
        GpuAssignment::Pinned => crate::proto::node::GpuAssignment::Pinned as i32,
    };
    let models = config
        .models
        .iter()
        .map(|m| crate::proto::node::NodeModelEntry {
            model: m.model.clone(),
            mmproj: m.mmproj.clone(),
            ctx_size: m.ctx_size,
            gpu_id: m.gpu_id.clone(),
            model_ref: Some(configured_model_ref(&m.model)),
            mmproj_ref: m.mmproj.as_deref().map(configured_model_ref),
        })
        .collect();
    let plugins = config
        .plugins
        .iter()
        .map(|p| crate::proto::node::NodePluginEntry {
            name: p.name.clone(),
            enabled: p.enabled,
            command: p.command.clone(),
            args: p.args.clone(),
        })
        .collect();
    let mesh_requirements = {
        let runtime_requirements =
            crate::plugin::mesh_requirements_config_to_runtime(&config.mesh_requirements);
        if runtime_requirements == crate::MeshRequirements::unrestricted() {
            None
        } else {
            Some(runtime_requirements.to_proto())
        }
    };
    crate::proto::node::NodeConfigSnapshot {
        version: config.version.unwrap_or(1),
        gpu: Some(crate::proto::node::NodeGpuConfig { assignment }),
        models,
        plugins,
        config_toml: crate::plugin::config_to_toml(config).ok(),
        mesh_requirements,
        lifecycle_log_parser: Some(config.runtime.lifecycle_log_parser.as_str().to_string()),
    }
}

pub(crate) fn proto_config_to_mesh(
    snapshot: &crate::proto::node::NodeConfigSnapshot,
) -> crate::plugin::MeshConfig {
    if let Ok(Some(parsed)) = full_config_toml_to_mesh(snapshot) {
        return parsed;
    }

    legacy_proto_config_to_mesh(snapshot)
}

pub(crate) fn proto_config_to_mesh_strict(
    snapshot: &crate::proto::node::NodeConfigSnapshot,
) -> Result<crate::plugin::MeshConfig> {
    if let Some(parsed) = full_config_toml_to_mesh(snapshot)? {
        return Ok(parsed);
    }

    Ok(legacy_proto_config_to_mesh(snapshot))
}

fn full_config_toml_to_mesh(
    snapshot: &crate::proto::node::NodeConfigSnapshot,
) -> Result<Option<crate::plugin::MeshConfig>> {
    let Some(config_toml) = snapshot.config_toml.as_deref() else {
        return Ok(None);
    };

    let mut parsed = mesh_llm_config::parse_config_toml(config_toml)
        .context("invalid full config_toml payload")?;
    if parsed.version.is_none() {
        parsed.version = Some(snapshot.version);
    }
    Ok(Some(parsed))
}

fn legacy_proto_config_to_mesh(
    snapshot: &crate::proto::node::NodeConfigSnapshot,
) -> crate::plugin::MeshConfig {
    use crate::plugin::{
        GpuAssignment, GpuConfig, MeshConfig, ModelConfigEntry, PluginConfigEntry,
    };

    fn declared_ref_or_none(
        configured: Option<&crate::proto::node::ConfiguredModelRef>,
    ) -> Option<String> {
        configured.and_then(|configured| {
            let declared_ref = configured.declared_ref.trim();
            if declared_ref.is_empty() {
                None
            } else {
                Some(declared_ref.to_string())
            }
        })
    }

    let assignment = match snapshot.gpu.as_ref().map(|g| g.assignment) {
        Some(v) if v == crate::proto::node::GpuAssignment::Pinned as i32 => GpuAssignment::Pinned,
        _ => GpuAssignment::Auto,
    };
    let models = snapshot
        .models
        .iter()
        .map(|m| ModelConfigEntry {
            model: declared_ref_or_none(m.model_ref.as_ref()).unwrap_or_else(|| m.model.clone()),
            mmproj: declared_ref_or_none(m.mmproj_ref.as_ref()).or_else(|| m.mmproj.clone()),
            ctx_size: m.ctx_size,
            gpu_id: m.gpu_id.clone(),
            parallel: None,
            cache_type_k: None,
            cache_type_v: None,
            batch: None,
            ubatch: None,
            flash_attention: None,
            ..Default::default()
        })
        .collect();
    let plugins = snapshot
        .plugins
        .iter()
        .map(|p| PluginConfigEntry {
            operation_bindings: Vec::new(),
            approve_operations: Vec::new(),
            name: p.name.clone(),
            enabled: p.enabled,
            web_ui_enabled: None,
            web_ui_primary_tab: None,
            allow_peer_blocks: None,
            allow_inference_observation: None,
            allow_receipt_evidence: None,
            exclusive_gpu: None,
            openai_exchange_grant: None,
            command: p.command.clone(),
            args: p.args.clone(),
            models: None,
            settings: Default::default(),
            startup: Default::default(),
        })
        .collect();
    let mesh_requirements = snapshot
        .mesh_requirements
        .as_ref()
        .and_then(|proto| crate::MeshRequirements::from_proto(proto).ok())
        .map(|requirements| crate::plugin::mesh_requirements_config_from_runtime(&requirements))
        .unwrap_or_default();
    let mut config = MeshConfig {
        source_directory: None,
        version: Some(snapshot.version),
        gpu: GpuConfig {
            host_ram_offload: None,
            assignment,
            parallel: None,
        },
        mesh_requirements,
        owner_control: Default::default(),
        private: Default::default(),
        request_tiers: Default::default(),
        telemetry: Default::default(),
        analytics: Default::default(),
        network: Default::default(),
        updates: Default::default(),
        defaults: None,
        runtime: Default::default(),
        models,
        plugins,
        logging: Default::default(),
        receipts: Default::default(),
        downloads: Default::default(),
        extra: Default::default(),
    };
    if let Some(mode) = snapshot
        .lifecycle_log_parser
        .as_deref()
        .and_then(|value| value.parse().ok())
    {
        config.runtime.lifecycle_log_parser = mode;
        config.runtime.lifecycle_log_parser_source = mesh_llm_config::ConfigValueSource::Config;
    }
    config
}

pub(crate) fn canonical_config_hash(snapshot: &crate::proto::node::NodeConfigSnapshot) -> [u8; 32] {
    use prost::Message as _;
    use sha2::{Digest, Sha256};
    let bytes = snapshot.encode_to_vec();
    let hash = Sha256::digest(&bytes);
    hash.into()
}

#[cfg(test)]
pub(crate) fn proto_route_table_to_local(table: &crate::proto::node::RouteTable) -> RoutingTable {
    let hosts = table
        .entries
        .iter()
        .filter_map(|e| {
            let arr: [u8; 32] = e.endpoint_id.as_slice().try_into().ok()?;
            let pk = iroh::PublicKey::from_bytes(&arr).ok()?;
            let endpoint_id = EndpointId::from(pk);
            Some(RouteEntry {
                model: e.model.clone(),
                node_id: endpoint_id.fmt_short().to_string(),
                endpoint_id,
                vram_gb: 0.0,
            })
        })
        .collect();
    RoutingTable {
        hosts,
        mesh_id: table.mesh_id.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::requirements::peer_release_attestation_status;

    /// An older sender's hint has no measurement; a time without a window is
    /// not a measurement either; an unrecognised kind reads as unknown.
    #[test]
    fn throughput_measurement_needs_its_time_and_window_from_the_wire() {
        use crate::network::metrics::ThroughputMeasurementKind as Kind;
        let legacy = crate::proto::node::AdvertisedModelThroughput {
            model_name: "qwen".to_string(),
            avg_tokens_per_second_milli: 42_000,
            throughput_samples: 7,
            ..Default::default()
        };
        assert_eq!(proto_throughput_hint_to_local(&legacy).measurement, None);

        let time_only = crate::proto::node::AdvertisedModelThroughput {
            observed_at_unix_ms: Some(1_800_000_000_000),
            ..legacy.clone()
        };
        assert_eq!(proto_throughput_hint_to_local(&time_only).measurement, None);

        for (kind, expected) in [
            (None, Kind::Unknown),
            (Some(0), Kind::Unknown),
            (Some(1), Kind::EndToEndAttempt),
            (Some(77), Kind::Unknown),
        ] {
            let hint = crate::proto::node::AdvertisedModelThroughput {
                observed_at_unix_ms: Some(1_800_000_000_000),
                window_ms: Some(900_000),
                kind,
                ..legacy.clone()
            };
            let measurement = proto_throughput_hint_to_local(&hint)
                .measurement
                .expect("time and window make a measurement");
            assert_eq!(measurement.kind, expected, "wire kind {kind:?}");
        }
    }

    /// The prefill rate travels as two optional fields; it exists only when
    /// both are present and the rate is measured.
    #[test]
    fn prefill_rate_needs_its_rate_and_time_from_the_wire() {
        use crate::network::metrics::{ModelThroughputHint, PrefillMeasurement};
        let prefill = PrefillMeasurement {
            micros_per_token: 250,
            observed_at_unix_ms: 1_800_000_000_000,
        };
        let local = ModelThroughputHint {
            model_name: "qwen".to_string(),
            avg_tokens_per_second_milli: 42_000,
            throughput_samples: 7,
            measurement: None,
            prefill: Some(prefill),
        };
        let wire = local_throughput_hint_to_proto(&local);
        assert_eq!(wire.prefill_micros_per_token, Some(250));
        assert_eq!(proto_throughput_hint_to_local(&wire).prefill, Some(prefill));

        let rate_only = crate::proto::node::AdvertisedModelThroughput {
            prefill_observed_at_unix_ms: None,
            ..wire.clone()
        };
        assert_eq!(proto_throughput_hint_to_local(&rate_only).prefill, None);
        let unmeasured = crate::proto::node::AdvertisedModelThroughput {
            prefill_micros_per_token: Some(0),
            ..wire
        };
        assert_eq!(proto_throughput_hint_to_local(&unmeasured).prefill, None);
    }

    #[test]
    /// Preserve every supported workload class across protobuf announcement conversion.
    fn workload_class_round_trips_through_additive_proto_metadata() {
        for workload in [
            crate::mesh::ModelWorkloadClass::CausalGeneration,
            crate::mesh::ModelWorkloadClass::Embedding,
            crate::mesh::ModelWorkloadClass::Rerank,
            crate::mesh::ModelWorkloadClass::EncoderDecoder,
            crate::mesh::ModelWorkloadClass::SpeechSynthesis,
            crate::mesh::ModelWorkloadClass::Decision,
            crate::mesh::ModelWorkloadClass::SpeechRecognition,
            crate::mesh::ModelWorkloadClass::DocumentOcr,
            crate::mesh::ModelWorkloadClass::ImageTextSimilarity,
            crate::mesh::ModelWorkloadClass::DepthEstimation,
            crate::mesh::ModelWorkloadClass::ImageClassification,
            crate::mesh::ModelWorkloadClass::Transcription,
            crate::mesh::ModelWorkloadClass::Unknown,
        ] {
            let local = crate::mesh::ServedModelMetadata {
                workload_class: Some(workload),
                architecture: Some("test".to_string()),
                ..Default::default()
            };

            let proto = local_model_metadata_to_proto(&local);
            let restored = proto_model_metadata_to_local(&proto);

            assert_eq!(restored.workload_class, Some(workload));
            assert_eq!(restored.architecture.as_deref(), Some("test"));
        }
    }

    #[test]
    /// Accept legacy unspecified classes while rejecting unknown modern classes.
    fn absent_proto_workload_class_is_legacy_compatible_but_unknown_is_rejected() {
        let absent = crate::proto::node::ServedModelMetadata::default();
        assert_eq!(proto_model_metadata_to_local(&absent).workload_class, None);
        let unspecified = crate::proto::node::ServedModelMetadata {
            workload_class: Some(crate::proto::node::ModelWorkloadClass::Unspecified as i32),
            ..Default::default()
        };
        assert_eq!(
            proto_model_metadata_to_local(&unspecified).workload_class,
            None
        );

        let unknown = crate::proto::node::ServedModelMetadata {
            workload_class: Some(9_999),
            ..Default::default()
        };
        let local = proto_model_metadata_to_local(&unknown);
        assert_eq!(
            local.workload_class,
            Some(crate::mesh::ModelWorkloadClass::Unknown)
        );
        let relayed = local_model_metadata_to_proto(&local);
        assert_eq!(
            proto_model_metadata_to_local(&relayed).workload_class,
            local.workload_class
        );
    }

    #[test]
    /// Prevent unsupported workload descriptors from regaining routes through legacy identities.
    fn unknown_descriptor_workload_class_does_not_fall_back_to_legacy_identity() {
        let identity = crate::proto::node::ServedModelIdentity {
            model_name: "future-workload".to_string(),
            ..Default::default()
        };
        let proto = crate::proto::node::PeerAnnouncement {
            endpoint_id: vec![1; 32],
            served_model_identities: vec![identity.clone()],
            served_model_descriptors: vec![crate::proto::node::ServedModelDescriptor {
                identity: Some(identity),
                metadata: Some(crate::proto::node::ServedModelMetadata {
                    workload_class: Some(9_999),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };

        let (_, announcement) = proto_ann_to_local(&proto).expect("announcement should decode");
        assert_eq!(announcement.served_model_descriptors.len(), 1);
        assert_eq!(
            announcement.served_model_descriptors[0]
                .metadata
                .as_ref()
                .unwrap()
                .workload_class,
            Some(crate::mesh::ModelWorkloadClass::Unknown)
        );
    }

    #[test]
    fn proto_ann_to_local_preserves_malformed_release_attestation_for_later_rejection() {
        let proto = crate::proto::node::PeerAnnouncement {
            endpoint_id: vec![1; 32],
            role: crate::proto::node::NodeRole::Worker as i32,
            release_attestation: Some(crate::proto::node::ReleaseBuildAttestation {
                version: 0,
                node_version: String::new(),
                build_id: String::new(),
                commit: String::new(),
                target_triple: String::new(),
                supported_protocol_generation_min: None,
                supported_protocol_generation_max: None,
                artifact_digest: None,
                signer_key_id: String::new(),
                signature_algorithm: String::new(),
                signature: vec![],
            }),
            ..Default::default()
        };

        let (_addr, ann) = proto_ann_to_local(&proto).expect("announcement should decode");
        let attestation = ann
            .release_attestation
            .as_ref()
            .expect("malformed attestation should still be preserved");

        assert_eq!(
            peer_release_attestation_status(Some(attestation)),
            crate::PeerReleaseAttestationStatus::Invalid
        );
    }

    #[test]
    fn proto_ann_to_local_preserves_missing_release_attestation_as_none() {
        let proto = crate::proto::node::PeerAnnouncement {
            endpoint_id: vec![1; 32],
            role: crate::proto::node::NodeRole::Worker as i32,
            ..Default::default()
        };

        let (_addr, ann) = proto_ann_to_local(&proto).expect("announcement should decode");
        assert!(ann.release_attestation.is_none());
        assert_eq!(
            peer_release_attestation_status(ann.release_attestation.as_ref()),
            crate::PeerReleaseAttestationStatus::Unsigned
        );
    }

    #[test]
    fn proto_ann_to_local_caps_oversized_remote_model_lists() {
        let flood: Vec<String> = (0..10_000).map(|i| format!("model-{i}")).collect();
        let proto = crate::proto::node::PeerAnnouncement {
            endpoint_id: vec![1; 32],
            role: crate::proto::node::NodeRole::Worker as i32,
            serving_models: flood.clone(),
            catalog_models: flood.clone(),
            requested_models: flood.clone(),
            explicit_model_interests: flood.clone(),
            hosted_models: flood.clone(),
            hosted_models_known: Some(true),
            ..Default::default()
        };

        let (_addr, ann) = proto_ann_to_local(&proto).expect("announcement should decode");

        assert_eq!(ann.serving_models.len(), MAX_REMOTE_MODEL_LIST_LEN);
        assert_eq!(ann.models.len(), MAX_REMOTE_MODEL_LIST_LEN);
        assert_eq!(ann.requested_models.len(), MAX_REMOTE_MODEL_LIST_LEN);
        assert_eq!(
            ann.explicit_model_interests.len(),
            MAX_REMOTE_MODEL_LIST_LEN
        );
        assert_eq!(
            ann.hosted_models.as_ref().map(Vec::len),
            Some(MAX_REMOTE_MODEL_LIST_LEN)
        );
    }

    #[test]
    fn proto_ann_to_local_drops_oversized_remote_model_names() {
        let huge_name = "x".repeat(MAX_REMOTE_MODEL_NAME_BYTES + 1);
        let proto = crate::proto::node::PeerAnnouncement {
            endpoint_id: vec![1; 32],
            role: crate::proto::node::NodeRole::Worker as i32,
            serving_models: vec!["ok-model".to_string(), huge_name],
            ..Default::default()
        };

        let (_addr, ann) = proto_ann_to_local(&proto).expect("announcement should decode");

        assert_eq!(ann.serving_models, vec!["ok-model".to_string()]);
    }

    /// A name that would act on the terminal is refused everywhere a peer can
    /// put one, and does not travel on to nodes that would print it.
    #[test]
    fn proto_ann_to_local_drops_model_names_with_hidden_characters() {
        use crate::proto::node;
        use prost::Message;

        let refused = "ok\u{1b}[31m-model".to_string();
        let names = vec!["ok-model".to_string(), refused.clone()];
        let proto = node::PeerAnnouncement {
            endpoint_id: vec![1; 32],
            role: node::NodeRole::Worker as i32,
            catalog_models: names.clone(),
            serving_models: names.clone(),
            requested_models: names.clone(),
            explicit_model_interests: names.clone(),
            hosted_models: names.clone(),
            hosted_models_known: Some(true),
            model_source: Some(refused),
            demand: names
                .iter()
                .map(|name| node::ModelDemandEntry {
                    model_name: name.clone(),
                    ..Default::default()
                })
                .collect(),
            served_model_runtime: names
                .iter()
                .map(|name| node::ModelRuntimeDescriptor {
                    model_name: name.clone(),
                    ..Default::default()
                })
                .collect(),
            served_model_descriptors: names
                .iter()
                .map(|name| node::ServedModelDescriptor {
                    identity: Some(node::ServedModelIdentity {
                        model_name: name.clone(),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect(),
            advertised_model_throughput: names
                .iter()
                .map(|name| node::AdvertisedModelThroughput {
                    model_name: name.clone(),
                    avg_tokens_per_second_milli: 42_000,
                    throughput_samples: 7,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

        let (_addr, ann) = proto_ann_to_local(&proto).expect("announcement should decode");

        let kept = vec!["ok-model".to_string()];
        assert_eq!(ann.models, kept);
        assert_eq!(ann.serving_models, kept);
        assert_eq!(ann.requested_models, kept);
        assert_eq!(ann.explicit_model_interests, kept);
        assert_eq!(ann.hosted_models.as_ref(), Some(&kept));
        assert_eq!(ann.model_source, None);
        assert_eq!(ann.model_demand.into_keys().collect::<Vec<_>>(), kept);
        assert_eq!(ann.served_model_runtime.len(), 1);
        assert_eq!(ann.served_model_descriptors.len(), 1);
        assert_eq!(ann.advertised_model_throughput.len(), 1);

        let (_addr, ann) = proto_ann_to_local(&proto).expect("announcement should decode");
        let relayed = local_ann_to_proto_ann(&ann).encode_to_vec();
        assert!(!relayed.windows(5).any(|bytes| bytes == b"\x1b[31m"));
    }

    /// The source an older peer announces is that of the first model it serves.
    #[test]
    fn proto_ann_to_local_keeps_a_model_source_with_its_own_model() {
        use crate::proto::node;

        let decoded = |first: &str| {
            let (_addr, ann) = proto_ann_to_local(&node::PeerAnnouncement {
                endpoint_id: vec![1; 32],
                role: node::NodeRole::Worker as i32,
                serving_models: vec![first.to_string(), "secondary".to_string()],
                model_source: Some("acme/primary-GGUF:Q4_K_M".to_string()),
                ..Default::default()
            })
            .expect("announcement should decode");
            let sources: Vec<_> = ann
                .served_model_descriptors
                .into_iter()
                .map(|served| (served.identity.model_name, served.identity.repository))
                .collect();
            (ann.model_source, sources)
        };

        let (source, served) = decoded("primary");
        assert_eq!(source.as_deref(), Some("acme/primary-GGUF:Q4_K_M"));
        assert_eq!(
            served,
            [
                ("primary".to_string(), Some("acme/primary-GGUF".to_string())),
                ("secondary".to_string(), None),
            ]
        );
        let too_long = "p".repeat(MAX_REMOTE_MODEL_NAME_BYTES + 1);
        for dropped in ["primary\u{1b}", too_long.as_str()] {
            let (source, served) = decoded(dropped);
            assert_eq!(source, None);
            assert_eq!(served, [("secondary".to_string(), None)]);
        }
    }

    /// Names shown to a person lose their hidden characters. The certificate
    /// that holds the owner's label is signed, so it is kept as it came and
    /// only the shown label changes.
    #[test]
    fn proto_ann_to_local_keeps_node_names_printable_and_certificates_intact() {
        use crate::crypto::{
            OwnerKeypair, TrustPolicy, TrustStore, sign_node_ownership, verify_node_ownership,
        };
        use crate::proto::node;

        let name = "lab\u{1b}[2J\u{202e}".to_string();
        let certificate = sign_node_ownership(
            &OwnerKeypair::generate(),
            &[1; 32],
            2_000,
            Some(name.clone()),
            Some(name.clone()),
        )
        .expect("sign");
        let proto = node::PeerAnnouncement {
            endpoint_id: vec![1; 32],
            role: node::NodeRole::Worker as i32,
            version: Some("0.81.0\u{7}".to_string()),
            hostname: Some("not used".to_string()),
            hardware: Some(node::HardwareInfo {
                hostname: Some(format!("{name}{}", "x".repeat(10_000))),
                gpus: vec![node::GpuInfo {
                    name: Some("RTX\u{9b}31m 4070".to_string()),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            owner_attestation: local_owner_attestation_to_proto(&certificate),
            ..Default::default()
        };

        let (_addr, ann) = proto_ann_to_local(&proto).expect("announcement should decode");

        let hostname = ann.hostname.as_deref().expect("a hostname");
        assert!(hostname.starts_with("lab[2Jxxx"), "{hostname:?}");
        assert_eq!(hostname.chars().count(), 240);
        assert_eq!(ann.version.as_deref(), Some("0.81.0"));
        assert_eq!(ann.gpu_name.as_deref(), Some("RTX31m 4070"));

        assert_eq!(ann.owner_attestation.as_ref(), Some(&certificate));
        let owner = verify_node_ownership(
            ann.owner_attestation.as_ref(),
            &[1; 32],
            &TrustStore::default(),
            TrustPolicy::Off,
            1_000,
        );
        assert!(owner.verified, "{owner:?}");
        let shown = crate::api::status::build_ownership_payload(&owner);
        assert_eq!(shown.node_label.as_deref(), Some("lab[2J"));
        assert_eq!(shown.hostname_hint.as_deref(), Some("lab[2J"));
    }
}
