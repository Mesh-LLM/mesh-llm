//! Interpret model advertisements consistently in serving nodes and native clients.

use mesh::{ServedModelDescriptor, ServedModelIdentity};
use mesh_llm_protocol::proto::node;
use mesh_llm_types::{mesh, models};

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
pub const MAX_REMOTE_MODEL_LIST_LEN: usize = 256;

/// Upper bound on the byte length of a single remotely-advertised model name.
/// Legitimate model references (including HuggingFace repo + revision) are well
/// under this; anything larger is dropped rather than rendered.
pub const MAX_REMOTE_MODEL_NAME_BYTES: usize = 512;

/// Removing a hidden character would turn a peer's model name into a different name.
pub fn can_name_a_model(text: &str) -> bool {
    !text.contains(crate::peer_text::hidden)
}

fn keeps_model_name(name: &str) -> bool {
    name.len() <= MAX_REMOTE_MODEL_NAME_BYTES && can_name_a_model(name)
}

/// Check the original first model before filtering the list. Its source
/// must never be attributed to the next model if the first is dropped.
pub fn remote_model_source(ann: &node::PeerAnnouncement) -> Option<&str> {
    ann.model_source.as_deref().filter(|source| {
        can_name_a_model(source)
            && ann
                .serving_models
                .first()
                .is_none_or(|name| keeps_model_name(name))
    })
}

/// Bound the number and length of names after rejecting hidden characters.
pub fn cap_remote_model_names(names: &[String]) -> Vec<String> {
    names
        .iter()
        .filter(|name| keeps_model_name(name))
        .take(MAX_REMOTE_MODEL_LIST_LEN)
        .cloned()
        .collect()
}

fn proto_source_kind_to_local(kind: i32) -> mesh::ModelSourceKind {
    match node::ModelSourceKind::try_from(kind).unwrap_or(node::ModelSourceKind::Unknown) {
        node::ModelSourceKind::Catalog => mesh::ModelSourceKind::Catalog,
        node::ModelSourceKind::HuggingFace => mesh::ModelSourceKind::HuggingFace,
        node::ModelSourceKind::LocalGguf => mesh::ModelSourceKind::LocalGguf,
        node::ModelSourceKind::DirectUrl => mesh::ModelSourceKind::DirectUrl,
        node::ModelSourceKind::Unknown | node::ModelSourceKind::Unspecified => {
            mesh::ModelSourceKind::Unknown
        }
    }
}

fn proto_capability_level_to_local(level: i32) -> models::CapabilityLevel {
    match node::CapabilityLevel::try_from(level).unwrap_or(node::CapabilityLevel::None) {
        node::CapabilityLevel::Likely => models::CapabilityLevel::Likely,
        node::CapabilityLevel::Supported => models::CapabilityLevel::Supported,
        node::CapabilityLevel::None | node::CapabilityLevel::Unspecified => {
            models::CapabilityLevel::None
        }
    }
}

/// Keep the peer's original public ID until legacy gates have been matched.
fn proto_identity_to_local(identity: &node::ServedModelIdentity) -> Option<ServedModelIdentity> {
    if identity.model_name.is_empty() || !can_name_a_model(&identity.model_name) {
        return None;
    }
    Some(ServedModelIdentity {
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
    })
}

/// Decode serving metadata while distinguishing unknown workload values from absent fields.
pub fn proto_model_metadata_to_local(
    metadata: &node::ServedModelMetadata,
) -> mesh::ServedModelMetadata {
    mesh::ServedModelMetadata {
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
            .map(|specialty| mesh::ModelSpecialty {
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

/// Distinguish legacy-unspecified workload metadata from unknown future values.
fn proto_workload_class_to_local(value: i32) -> Option<mesh::ModelWorkloadClass> {
    use mesh::ModelWorkloadClass as Local;
    use node::ModelWorkloadClass as Proto;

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

pub fn proto_runtime_descriptor_to_local(
    descriptor: &node::ModelRuntimeDescriptor,
) -> mesh::ModelRuntimeDescriptor {
    mesh::ModelRuntimeDescriptor {
        model_name: descriptor.model_name.clone(),
        identity_hash: descriptor.identity_hash.clone(),
        context_length: descriptor.context_length,
        ready: descriptor.ready,
    }
}

/// Retain complete metadata for valid descriptors and discard missing/empty identities.
pub fn proto_descriptor_to_local(
    descriptor: &node::ServedModelDescriptor,
) -> Option<ServedModelDescriptor> {
    let identity = proto_identity_to_local(descriptor.identity.as_ref()?)?;
    let capabilities = descriptor
        .capabilities
        .as_ref()
        .map(|caps| models::ModelCapabilities {
            multimodal: caps.multimodal,
            vision: proto_capability_level_to_local(caps.vision),
            audio: proto_capability_level_to_local(caps.audio),
            reasoning: proto_capability_level_to_local(caps.reasoning),
            tool_use: proto_capability_level_to_local(caps.tool_use),
            moe: caps.moe,
            system_one: proto_capability_level_to_local(caps.system_one),
        })
        .unwrap_or_default();
    Some(ServedModelDescriptor {
        requires: descriptor
            .requires
            .iter()
            .map(|r| mesh_llm_types::mesh::ChannelRequirement {
                channel: r.channel.clone(),
                terms: r.terms.clone(),
            })
            .collect(),
        identity,
        capabilities_known: descriptor
            .capabilities_known
            .unwrap_or(capabilities != models::ModelCapabilities::default()),
        capabilities,
        topology: descriptor
            .topology
            .as_ref()
            .map(|topology| models::ModelTopology {
                moe: topology.moe.as_ref().map(|moe| models::ModelMoeInfo {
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
            }),
        metadata: descriptor
            .metadata
            .as_ref()
            .map(proto_model_metadata_to_local),
        receipts: descriptor.receipts.unwrap_or(false),
    })
}

/// Opaque channel identifying the retired payment gate in legacy advertisements.
pub const LEGACY_LIGHTNING_CHANNEL: &str = "mesh-llm.legacy-lightning";

/// Match gates against the original identities before omitting unsafe public IDs.
pub fn restore_legacy_gates(
    gates: &[Vec<u8>],
    descriptors: &mut Vec<ServedModelDescriptor>,
) -> Option<()> {
    use mesh::ChannelRequirement;
    use mesh::model_names::matches_advertised_identity;
    use node::LegacyModelGate;
    use prost::Message;
    use std::collections::HashSet;
    // Never truncate a gate list: a dropped tail could appear ungated. A valid
    // old message fits in 4 KiB, including its at-most-1024-byte model name.
    if gates.len() > 128 || gates.iter().any(|gate| gate.len() > 4096) {
        return None;
    }
    let mut models = HashSet::new();
    for encoded in gates {
        let gate = LegacyModelGate::decode(encoded.as_slice()).ok()?;
        if gate.model.is_empty() || gate.model.len() > 1024 || !models.insert(gate.model.clone()) {
            return None;
        }
        if let Some((base, profile)) = gate.model.rsplit_once('#') {
            if profile.is_empty() || !can_name_a_model(profile) {
                return None;
            }
            add_gated_profile_descriptors(descriptors, base, profile)?;
        }
        for descriptor in descriptors.iter_mut() {
            if !matches_advertised_identity(&descriptor.identity, &gate.model) {
                continue;
            }
            let requirement = ChannelRequirement {
                channel: LEGACY_LIGHTNING_CHANNEL.into(),
                // Unknown fields must survive: name-only re-encoding would
                // erase the gate for old readers or make them reject the peer.
                terms: encoded.clone(),
            };
            if !descriptor.requires.contains(&requirement) {
                descriptor.requires.push(requirement);
            }
        }
    }
    for descriptor in descriptors {
        leave_out_hidden_public_id(&mut descriptor.identity);
    }
    Some(())
}

/// A partial ID could name a different model, such as its default revision.
/// Keep the descriptor itself so a gated model cannot appear free.
fn leave_out_hidden_public_id(identity: &mut ServedModelIdentity) {
    let mut texts = [
        &mut identity.canonical_ref,
        &mut identity.repository,
        &mut identity.revision,
        &mut identity.artifact,
        &mut identity.local_file_name,
    ];
    if texts
        .iter()
        .any(|text| text.as_deref().is_some_and(|text| !can_name_a_model(text)))
    {
        for text in &mut texts {
            **text = None;
        }
    }
    // The hash links a descriptor to its runtime independently of its public ID.
    identity
        .identity_hash
        .take_if(|hash| !can_name_a_model(hash));
}

/// A requirement belongs to a descriptor. Give a gated profile its own
/// descriptor when an older provider announced metadata only for the base.
fn add_gated_profile_descriptors(
    descriptors: &mut Vec<ServedModelDescriptor>,
    base: &str,
    profile: &str,
) -> Option<()> {
    use mesh::model_names::matches_advertised_identity;
    for index in 0..descriptors.len() {
        let descriptor = &descriptors[index];
        let name = &descriptor.identity.model_name;
        if name.contains('#') || !matches_advertised_identity(&descriptor.identity, base) {
            continue;
        }
        let scoped = format!("{name}#{profile}");
        if descriptors.iter().any(|d| {
            d.identity.model_name == scoped && matches_advertised_identity(&d.identity, base)
        }) {
            continue;
        }
        if descriptors.len() >= MAX_REMOTE_MODEL_LIST_LEN {
            return None;
        }
        let mut descriptor = descriptor.clone();
        descriptor.identity.model_name = scoped;
        descriptors.push(descriptor);
    }
    Some(())
}

/// Convert a legacy identity without inventing capability or workload metadata.
pub fn legacy_descriptor_from_identity(
    identity: &node::ServedModelIdentity,
) -> Option<ServedModelDescriptor> {
    Some(ServedModelDescriptor {
        identity: proto_identity_to_local(identity)?,
        requires: Vec::new(),
        capabilities_known: false,
        capabilities: models::ModelCapabilities::default(),
        topology: None,
        metadata: None,
        receipts: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    #[test]
    fn restores_gates_for_exact_and_short_profiled_public_ids() {
        let descriptor = |name: &str| ServedModelDescriptor {
            identity: mesh::ServedModelIdentity {
                model_name: name.into(),
                source_kind: mesh::ModelSourceKind::HuggingFace,
                repository: Some("org/model".into()),
                artifact: Some("instruct-Q4_K_M.gguf".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        for gate in [
            "org/model:instruct-Q4_K_M.gguf#small",
            "org/model:Q4_K_M#small",
            "runtime#small",
        ] {
            let mut descriptors = vec![
                descriptor("runtime#small"),
                descriptor("runtime#large"),
                descriptor("runtime"),
            ];
            let encoded = node::LegacyModelGate { model: gate.into() }.encode_to_vec();
            restore_legacy_gates(std::slice::from_ref(&encoded), &mut descriptors).unwrap();
            assert_eq!(descriptors.len(), 3, "reuse the advertised profile");
            assert_eq!(descriptors[0].requires.len(), 1, "{gate}");
            assert_eq!(descriptors[0].requires[0].terms, encoded);
            assert!(descriptors[1].requires.is_empty(), "{gate}");
            assert!(descriptors[2].requires.is_empty(), "{gate}");
            let mut implicit = vec![descriptor("runtime")];
            restore_legacy_gates(std::slice::from_ref(&encoded), &mut implicit).unwrap();
            assert_eq!(implicit.len(), 2);
            assert!(implicit[0].requires.is_empty());
            assert_eq!(implicit[1].identity.model_name, "runtime#small");
            assert_eq!(implicit[1].requires, descriptors[0].requires);
        }
    }
}
