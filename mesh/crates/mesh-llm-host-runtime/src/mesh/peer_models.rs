use super::*;
use mesh_llm_types::mesh::model_names::{is_artifact_id, quant_alias, resolve_public_id};

/// Host-owned serving-routing projections over the neutral membership
/// `PeerInfo`.
///
/// Resolving a peer's advertised raw model ids to the mesh's public model ids
/// needs `skippy_model_ref` and the host model catalog, so these stay in the
/// host as free functions over `&PeerInfo` instead of methods on the
/// membership type.
pub(crate) fn runtime_names(peer: &PeerInfo) -> &[String] {
    if peer.hosted_models_known {
        &peer.hosted_models
    } else {
        &peer.serving_models
    }
}

pub(crate) fn routable_models(peer: &PeerInfo) -> Vec<String> {
    let mut models = runtime_names(peer)
        .iter()
        .map(|model| public_model_id_for_routable_model(peer, model))
        .collect::<Vec<_>>();
    models.sort();
    models.dedup();
    models
}

pub(crate) fn routes_model(peer: &PeerInfo, model: &str) -> bool {
    runtime_for_model(peer, model).is_some()
}

fn runtime_for_model<'a>(peer: &'a PeerInfo, model: &str) -> Option<&'a str> {
    let names = runtime_names(peer);
    names
        .iter()
        .find(|name| *name == model)
        .or_else(|| {
            resolve_public_id(
                model,
                names
                    .iter()
                    .map(|name| (name, public_model_id_for_routable_model(peer, name))),
            )
        })
        .map(String::as_str)
}

/// Resolve a short alias across all eligible hosts before choosing replicas.
pub(super) fn hosts_serving<'a>(peers: &[&'a PeerInfo], model: &str) -> Vec<&'a PeerInfo> {
    if !model.contains(':') || is_artifact_id(model) {
        return peers
            .iter()
            .copied()
            .filter(|p| routes_http_model(p, model))
            .collect();
    }
    let mut matches = std::collections::BTreeMap::<String, Vec<&PeerInfo>>::new();
    for &peer in peers.iter().filter(|p| p.accepts_http_inference()) {
        for name in runtime_names(peer) {
            let public = public_model_id_for_routable_model(peer, name);
            let alias = quant_alias(&public);
            let key = if alias.as_deref() == Some(model) || public == model {
                public
            } else if name == model {
                model.to_owned()
            } else {
                continue;
            };
            let hosts = matches.entry(key).or_default();
            if hosts.last().is_none_or(|prev| prev.id != peer.id) {
                hosts.push(peer);
            }
        }
    }
    // All keys here are either the requested ID or a GGUF with that quant.
    // One file can join the short ID, two distinct files cannot.
    let mut hosts = matches.remove(model).unwrap_or_default();
    if matches.len() == 1
        && let Some((_, replicas)) = matches.pop_first()
    {
        let existing: std::collections::BTreeSet<_> = hosts.iter().map(|host| host.id).collect();
        hosts.extend(
            replicas
                .into_iter()
                .filter(|peer| !existing.contains(&peer.id)),
        );
    }
    hosts
}

pub(crate) fn http_routable_models(peer: &PeerInfo) -> Vec<String> {
    if peer.accepts_http_inference() {
        routable_models(peer)
    } else {
        Vec::new()
    }
}

pub(crate) fn routes_http_model(peer: &PeerInfo, model: &str) -> bool {
    peer.accepts_http_inference() && routes_model(peer, model)
}

pub(crate) fn public_model_id_for_routable_model(peer: &PeerInfo, model: &str) -> String {
    advertised_model_for_runtime(peer, model)
        .map(|(id, _)| id)
        .unwrap_or_else(|| canonical_demand_model_ref(model))
}

pub(crate) fn advertised_model_for_runtime<'a>(
    peer: &'a PeerInfo,
    model: &str,
) -> Option<(String, &'a ServedModelDescriptor)> {
    let (base, profile) = model.rsplit_once('#').unwrap_or((model, ""));
    let descriptors = &peer.served_model_descriptors;
    let descriptor = descriptors
        .iter()
        .find(|descriptor| descriptor.identity.model_name == model)
        .or_else(|| descriptors.iter().find(|d| d.identity.model_name == base))?;
    let mut id = public_model_id_from_identity(&descriptor.identity)?;
    if !profile.is_empty() {
        id.push('#');
        id.push_str(profile);
    }
    Some((id, descriptor))
}

pub(crate) fn advertised_context_length(peer: &PeerInfo, model: &str) -> Option<u32> {
    advertised_context_length_for_runtime_model(peer, model)
        .or_else(|| {
            runtime_for_model(peer, model)
                .and_then(|runtime| advertised_context_length_for_runtime_model(peer, runtime))
        })
        .or_else(|| {
            let descriptor = super::model_identity::routable_descriptor_for_name(
                &peer.served_model_descriptors,
                model,
            )?;
            let public_id =
                public_model_id_for_routable_model(peer, &descriptor.identity.model_name);
            peer.served_model_descriptors
                .iter()
                .filter(|d| {
                    public_model_id_for_routable_model(peer, &d.identity.model_name) == public_id
                })
                .find_map(|descriptor| {
                    advertised_context_length_for_runtime_model(
                        peer,
                        &descriptor.identity.model_name,
                    )
                })
        })
}

fn advertised_context_length_for_runtime_model(peer: &PeerInfo, model: &str) -> Option<u32> {
    peer.served_model_runtime
        .iter()
        .find(|runtime| runtime.model_name == model)
        .and_then(ModelRuntimeDescriptor::advertised_context_length)
}
