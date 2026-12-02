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
    let routable = if ann
        .hosted_models_known
        .unwrap_or(!ann.hosted_models.is_empty())
    {
        &ann.hosted_models
    } else {
        &ann.serving_models
    };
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

fn public_name(name: &str, descriptor: Option<&ServedModelDescriptor>) -> String {
    let (base, profile) = name.rsplit_once('#').unwrap_or((name, ""));
    let id = advertised_id(descriptor).unwrap_or_else(|| base.to_owned());
    if profile.is_empty() {
        id
    } else {
        format!("{id}#{profile}")
    }
}
