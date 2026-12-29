use super::gossip::Observation;
use mesh_llm_membership::model_descriptors::{
    proto_descriptor_to_local, proto_runtime_descriptor_to_local,
};
use mesh_llm_protocol::proto::node::{InferenceAdmissionState, NodeRole, PeerAnnouncement};
use mesh_llm_types::mesh::{ServedModelDescriptor, model_names::advertised_id};
use mesh_llm_types::models::discovery::{
    MeshModel,
    catalog::{ProviderContext, finish_model, insert_observations},
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn snapshot<'a>(
    client_id: &str,
    peers: impl Iterator<Item = &'a std::sync::Arc<Observation>>,
) -> Vec<MeshModel> {
    let mut models = BTreeMap::new();
    for peer in peers.filter(|peer| peer.link.connection.close_reason().is_none()) {
        insert_peer(
            &mut models,
            &peer.announcement,
            &peer.descriptors,
            &peer.link.connection.remote_id().to_string(),
        );
    }
    mesh_llm_types::models::discovery::catalog::insert_automatic_directive(&mut models, client_id);
    models.into_values().map(finish_model).collect()
}

pub(super) fn has_available_model(peer: &Observation) -> bool {
    let mut models = BTreeMap::new();
    insert_peer(&mut models, &peer.announcement, &peer.descriptors, "");
    models
        .values()
        .any(|model| model.providers.iter().any(|p| p.available))
}

pub(super) fn advertised_descriptors(ann: &PeerAnnouncement) -> Option<Vec<ServedModelDescriptor>> {
    use mesh_llm_membership::model_descriptors::{
        can_name_a_model, legacy_descriptor_from_identity, restore_legacy_gates,
    };
    let mut descriptors: Vec<_> = if ann.served_model_descriptors.is_empty() {
        ann.served_model_identities
            .iter()
            .filter_map(legacy_descriptor_from_identity)
            .collect()
    } else {
        // Hidden names have already been removed from both model lists.
        // A missing or empty identity can still hide a requirement for a
        // listed model, so let that fail the whole announcement.
        ann.served_model_descriptors
            .iter()
            .filter(|descriptor| {
                descriptor
                    .identity
                    .as_ref()
                    .is_none_or(|identity| can_name_a_model(&identity.model_name))
            })
            .map(proto_descriptor_to_local)
            .collect::<Option<_>>()?
    };
    if descriptors.is_empty() && ann.served_model_descriptors.is_empty() {
        descriptors = mesh_llm_types::mesh::infer_served_model_descriptors(
            ann.serving_models.first().map_or("", String::as_str),
            &ann.serving_models,
            ann.model_source.as_deref(),
            None,
        );
    }
    restore_legacy_gates(&ann.legacy_lightning_offers, &mut descriptors)?;
    Some(descriptors)
}

fn insert_peer(
    models: &mut BTreeMap<String, MeshModel>,
    ann: &PeerAnnouncement,
    descriptors: &[ServedModelDescriptor],
    id: &str,
) {
    let runtimes: Vec<_> = ann
        .served_model_runtime
        .iter()
        .map(proto_runtime_descriptor_to_local)
        .collect();
    let routable = routable_models(ann);
    let hosting = ann.role() == NodeRole::Host
        && !matches!(
            ann.inference_admission_state(),
            InferenceAdmissionState::RemotePaused | InferenceAdmissionState::AllPaused
        );
    let names: BTreeSet<_> = ann
        .hosted_models
        .iter()
        .chain(&ann.serving_models)
        .chain(descriptors.iter().map(|desc| &desc.identity.model_name))
        .collect();
    for name in names {
        // As on the host, peers cannot claim automatic or private selectors.
        if name.is_empty()
            || matches!(name.as_str(), "mesh" | "auto")
            || name.ends_with("@private")
            || name.ends_with("@incognito")
        {
            continue;
        }
        let available = hosting && routable.contains(name) && !requires_channel(name, descriptors);
        insert_observations(
            models,
            name,
            descriptors,
            &runtimes,
            &ProviderContext {
                provider_id: id,
                local: false,
                available,
                endpoint: None,
            },
            public_name,
            None,
        );
    }
}

/// An addon with no plugin host cannot fulfill a runtime's channel requirements.
fn requires_channel(runtime: &str, descriptors: &[ServedModelDescriptor]) -> bool {
    let base = runtime.rsplit_once('#').map_or(runtime, |(name, _)| name);
    descriptors.iter().any(|descriptor| {
        (descriptor.identity.model_name == runtime || descriptor.identity.model_name == base)
            && !descriptor.requires.is_empty()
    })
}

fn routable_models(ann: &PeerAnnouncement) -> &[String] {
    if ann
        .hosted_models_known
        .unwrap_or(!ann.hosted_models.is_empty())
    {
        &ann.hosted_models
    } else {
        &ann.serving_models
    }
}

fn public_name(name: &str, descriptor: Option<&ServedModelDescriptor>) -> String {
    let (base, profile) = name.rsplit_once('#').unwrap_or((name, ""));
    let id = advertised_id(descriptor).unwrap_or_else(|| base.to_owned());
    if profile.is_empty() {
        id
    } else {
        format!("{id}#{profile}")
    }
}

/// Older providers accept their advertised runtime name even when they cannot
/// resolve the exact public artifact ID. Only translate within this provider.
pub(super) fn wire_id(
    peer: &PeerAnnouncement,
    descriptors: &[ServedModelDescriptor],
    id: &str,
    eligible: impl Fn(&mesh_llm_types::models::discovery::MeshModelProvider) -> bool,
) -> String {
    use mesh_llm_types::mesh::model_names::{is_artifact_id, public_model_id_from_identity};
    let (base, profile) = id.rsplit_once('#').unwrap_or((id, ""));
    // Requests for ordinary runtime names already round trip on every peer.
    if !is_artifact_id(id) {
        return id.to_owned();
    }
    let runtimes: Vec<_> = peer
        .served_model_runtime
        .iter()
        .map(proto_runtime_descriptor_to_local)
        .collect();
    for runtime in routable_models(peer) {
        let (name, runtime_profile) = runtime.rsplit_once('#').unwrap_or((runtime, ""));
        if runtime_profile != profile
            || requires_channel(runtime, descriptors)
            || matches!(name, "auto" | "mesh")
            || name.ends_with("@private")
            || name.ends_with("@incognito")
            || mesh_llm_types::models::discovery::query::validate_id(runtime).is_err()
        {
            continue;
        }
        let mut matching = descriptors
            .iter()
            .map(|d| &d.identity)
            .filter(|identity| identity.model_name == *runtime || identity.model_name == name)
            .map(public_model_id_from_identity);
        if matching.next().flatten().as_deref() != Some(base)
            || !matching.all(|artifact| artifact.as_deref() == Some(base))
        {
            continue;
        }
        // Evaluate this alias before its providers are merged under the public artifact ID.
        let mut alias = BTreeMap::new();
        insert_observations(
            &mut alias,
            runtime,
            descriptors,
            &runtimes,
            &ProviderContext {
                provider_id: "",
                local: false,
                available: true,
                endpoint: None,
            },
            public_name,
            None,
        );
        if alias
            .get(id)
            .is_some_and(|m| m.providers.iter().any(|p| p.available && eligible(p)))
        {
            return runtime.clone();
        }
    }
    id.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_llm_protocol::proto::node::{LegacyModelGate, ModelSourceKind, ServedModelIdentity};
    use prost::Message;

    #[test]
    fn peers_cannot_supply_the_automatic_directive_or_its_alias() {
        let ann = PeerAnnouncement {
            role: NodeRole::Host.into(),
            serving_models: vec!["mesh".into(), "auto".into(), "tiny".into()],
            ..Default::default()
        };
        let descriptors = advertised_descriptors(&ann).unwrap();
        let mut models = BTreeMap::new();
        insert_peer(&mut models, &ann, &descriptors, "peer");
        assert!(models.contains_key("tiny"));
        assert!(!models.contains_key("auto"));
        assert!(!models.contains_key("mesh"));

        mesh_llm_types::models::discovery::catalog::insert_automatic_directive(
            &mut models,
            "client",
        );
        assert_eq!(models["mesh"].providers[0].provider_id, "client");
        assert!(models["mesh"].providers[0].local);
    }

    #[test]
    fn an_artifact_routes_through_its_available_runtime() {
        let artifact = "org/model:model-Q4_K_M.gguf";
        let mut ann = PeerAnnouncement {
            role: NodeRole::Host.into(),
            serving_models: vec!["restricted".into(), "open".into()],
            legacy_lightning_offers: vec![
                LegacyModelGate {
                    model: "restricted".into(),
                }
                .encode_to_vec(),
            ],
            ..Default::default()
        };
        ann.served_model_identities = ann
            .serving_models
            .iter()
            .map(|name| ServedModelIdentity {
                model_name: name.clone(),
                source_kind: ModelSourceKind::HuggingFace.into(),
                repository: Some("org/model".into()),
                artifact: Some("model-Q4_K_M.gguf".into()),
                ..Default::default()
            })
            .collect();
        let descriptors = advertised_descriptors(&ann).unwrap();
        for _ in 0..2 {
            let mut models = BTreeMap::new();
            insert_peer(&mut models, &ann, &descriptors, "peer");
            assert!(models[artifact].providers.iter().any(|p| p.available));
            assert_eq!(
                wire_id(&ann, &descriptors, artifact, |p| {
                    super::super::supports_path(p, "/v1/responses")
                }),
                "open"
            );
            ann.serving_models.reverse();
        }
        ann.serving_models.retain(|name| name == "restricted");
        let mut models = BTreeMap::new();
        insert_peer(&mut models, &ann, &descriptors, "peer");
        assert!(models[artifact].providers.iter().all(|p| !p.available));
        assert_eq!(
            wire_id(&ann, &descriptors, artifact, |p| {
                super::super::supports_path(p, "/v1/responses")
            }),
            artifact
        );
    }

    #[test]
    fn onnx_advertisements_preserve_task_metadata_and_file_only_audio() {
        use super::super::supports_path;
        use mesh_llm_protocol::proto::node as proto;
        use mesh_llm_types::mesh::ModelWorkloadClass;

        for (class, operation, input) in [
            (
                proto::ModelWorkloadClass::ImageClassification,
                "image_classification",
                "image",
            ),
            (
                proto::ModelWorkloadClass::Transcription,
                "transcription",
                "audio",
            ),
        ] {
            let audio = class == proto::ModelWorkloadClass::Transcription;
            let ann = PeerAnnouncement {
                role: NodeRole::Host.into(),
                serving_models: vec!["task".into()],
                served_model_descriptors: vec![proto::ServedModelDescriptor {
                    identity: Some(ServedModelIdentity {
                        model_name: "task".into(),
                        ..Default::default()
                    }),
                    capabilities: audio.then(|| proto::ModelCapabilities {
                        audio: proto::CapabilityLevel::Supported.into(),
                        ..Default::default()
                    }),
                    metadata: Some(proto::ServedModelMetadata {
                        workload_class: Some(class.into()),
                        artifact_format: Some("onnx".into()),
                        operations: vec![operation.into()],
                        input_modalities: vec![input.into()],
                        output_modalities: vec!["text".into()],
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                ..Default::default()
            };
            let descriptors = advertised_descriptors(&ann).unwrap();
            let mut models = BTreeMap::new();
            insert_peer(&mut models, &ann, &descriptors, "peer");
            let model = finish_model(models.remove("task").unwrap());
            let metadata = model.metadata.as_ref().unwrap();
            assert_eq!(metadata.artifact_format.as_deref(), Some("onnx"));
            assert_eq!(metadata.input_modalities, [input]);
            assert_eq!(metadata.output_modalities, ["text"]);
            assert_eq!(metadata.operations, [operation]);
            assert_eq!(model.operations, [operation]);
            let provider = &model.providers[0];
            assert!(!supports_path(provider, "/v1/chat/completions"));
            assert!(!supports_path(provider, "/v1/audio/translations"));
            assert!(!supports_path(provider, "/v1/realtime"));
            assert_eq!(supports_path(provider, "/v1/audio/transcriptions"), audio);
            assert_eq!(
                model.workload_class,
                Some(if audio {
                    ModelWorkloadClass::Transcription
                } else {
                    ModelWorkloadClass::ImageClassification
                })
            );
        }
    }

    #[test]
    fn only_a_ready_alias_for_the_requested_operation_is_used() {
        use mesh_llm_protocol::proto::node::{
            ModelRuntimeDescriptor, ModelWorkloadClass, ServedModelDescriptor, ServedModelMetadata,
        };
        let mut ann = PeerAnnouncement::default();
        for (name, class, ready) in [
            ("warming", ModelWorkloadClass::CausalGeneration, false),
            ("ocr", ModelWorkloadClass::DocumentOcr, true),
            ("chat", ModelWorkloadClass::CausalGeneration, true),
            ("embed", ModelWorkloadClass::Embedding, true),
        ] {
            ann.serving_models.push(name.into());
            ann.served_model_runtime.push(ModelRuntimeDescriptor {
                model_name: name.into(),
                ready,
                ..Default::default()
            });
            ann.served_model_descriptors.push(ServedModelDescriptor {
                identity: Some(ServedModelIdentity {
                    model_name: name.into(),
                    source_kind: ModelSourceKind::HuggingFace.into(),
                    repository: Some("org/model".into()),
                    artifact: Some("model.gguf".into()),
                    ..Default::default()
                }),
                metadata: Some(ServedModelMetadata {
                    workload_class: Some(class.into()),
                    ..Default::default()
                }),
                ..Default::default()
            });
        }
        let descriptors = advertised_descriptors(&ann).unwrap();
        let artifact = "org/model:model.gguf";
        for _ in 0..2 {
            assert_eq!(
                wire_id(&ann, &descriptors, artifact, |p| {
                    super::super::supports_path(p, "/v1/responses?trace=1")
                }),
                "chat"
            );
            assert_eq!(
                wire_id(&ann, &descriptors, artifact, |p| {
                    super::super::supports_path(p, "/v1/embeddings")
                }),
                "embed"
            );
            ann.serving_models.reverse();
        }
    }

    #[test]
    fn gating_one_profile_leaves_the_other_profile_available() {
        let mut ann = PeerAnnouncement {
            role: NodeRole::Host.into(),
            serving_models: vec!["runtime#small".into(), "runtime#large".into()],
            served_model_identities: vec![ServedModelIdentity {
                model_name: "runtime".into(),
                source_kind: ModelSourceKind::HuggingFace.into(),
                repository: Some("org/model".into()),
                artifact: Some("model-Q4_K_M.gguf".into()),
                ..Default::default()
            }],
            ..Default::default()
        };
        for (gate, large_available) in [
            ("org/model:Q4_K_M#small", true),
            ("org/model:model-Q4_K_M.gguf#small", true),
            ("runtime#small", true),
            ("runtime", false),
        ] {
            ann.legacy_lightning_offers =
                vec![LegacyModelGate { model: gate.into() }.encode_to_vec()];
            let mut models = BTreeMap::new();
            let descriptors = advertised_descriptors(&ann).unwrap();
            insert_peer(&mut models, &ann, &descriptors, "peer");
            for (profile, expected) in [("small", false), ("large", large_available)] {
                let id = format!("org/model:model-Q4_K_M.gguf#{profile}");
                assert_eq!(models[&id].providers.len(), 1);
                assert_eq!(models[&id].providers[0].requires.is_some(), !expected);
                assert_eq!(
                    models[&id].providers.iter().any(|p| p.available),
                    expected,
                    "{gate}: {profile}"
                );
            }
        }
    }
}
