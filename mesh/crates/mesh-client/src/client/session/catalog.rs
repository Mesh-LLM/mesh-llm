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
    peers: impl Iterator<Item = &'a Observation>,
) -> Vec<MeshModel> {
    let mut models = BTreeMap::new();
    for peer in peers.filter(|peer| peer.link.connection.close_reason().is_none()) {
        insert_peer(
            &mut models,
            &peer.announcement,
            &peer.link.connection.remote_id().to_string(),
        );
    }
    mesh_llm_types::models::discovery::catalog::insert_automatic_directive(&mut models, client_id);
    models.into_values().map(finish_model).collect()
}

fn insert_peer(models: &mut BTreeMap<String, MeshModel>, ann: &PeerAnnouncement, id: &str) {
    use mesh_llm_membership::model_descriptors::{
        legacy_descriptor_from_identity, restore_legacy_gates,
    };
    let mut descriptors: Vec<_> = if ann.served_model_descriptors.is_empty() {
        ann.served_model_identities
            .iter()
            .filter(|identity| !identity.model_name.is_empty())
            .map(legacy_descriptor_from_identity)
            .collect()
    } else {
        ann.served_model_descriptors
            .iter()
            .filter_map(proto_descriptor_to_local)
            .collect()
    };
    if descriptors.is_empty() && ann.served_model_descriptors.is_empty() {
        descriptors = mesh_llm_types::mesh::infer_served_model_descriptors(
            ann.serving_models.first().map_or("", String::as_str),
            &ann.serving_models,
            ann.model_source.as_deref(),
            None,
        );
    }
    if restore_legacy_gates(&ann.legacy_lightning_offers, &mut descriptors).is_none() {
        return;
    }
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
        if name.is_empty() || name.ends_with("@private") || name.ends_with("@incognito") {
            continue;
        }
        // An addon with no plugin host cannot fulfill a provider's channel requirements.
        let available = hosting
            && routable.contains(name)
            && !descriptors.iter().any(|d| {
                (d.identity.model_name == *name
                    || name
                        .split_once('#')
                        .is_some_and(|(base, _)| base == d.identity.model_name))
                    && !d.requires.is_empty()
            });
        insert_observations(
            models,
            name,
            &descriptors,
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
pub(super) fn wire_id(peer: &PeerAnnouncement, id: &str) -> String {
    use mesh_llm_membership::model_descriptors::proto_identity_to_local;
    use mesh_llm_types::mesh::model_names::public_model_id_from_identity;
    let (base, profile) = id.rsplit_once('#').unwrap_or((id, ""));
    // Requests for ordinary runtime names already round trip on every peer.
    if !base.ends_with(".gguf") {
        return id.to_owned();
    }
    let identities = || {
        peer.served_model_descriptors
            .iter()
            .filter_map(|d| d.identity.as_ref())
            .chain(
                peer.served_model_identities
                    .iter()
                    .filter(|_| peer.served_model_descriptors.is_empty()),
            )
    };
    for runtime in routable_models(peer) {
        let (name, runtime_profile) = runtime.rsplit_once('#').unwrap_or((runtime, ""));
        if runtime_profile != profile
            || matches!(name, "auto" | "mesh")
            || name.ends_with("@private")
            || name.ends_with("@incognito")
            || mesh_llm_types::models::discovery::query::validate_id(runtime).is_err()
        {
            continue;
        }
        let mut matching = identities()
            .filter(|identity| identity.model_name == *runtime || identity.model_name == name)
            .map(|identity| public_model_id_from_identity(&proto_identity_to_local(identity)));
        if matching.next().flatten().as_deref() == Some(base)
            && matching.all(|artifact| artifact.as_deref() == Some(base))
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
            insert_peer(&mut models, &ann, "peer");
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
