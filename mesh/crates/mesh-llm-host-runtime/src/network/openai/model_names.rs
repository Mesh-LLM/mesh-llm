//! Public model names shared by listing, descriptor lookup and request resolution.
use crate::mesh;
use mesh_llm_skippy_adapter::local_gguf::is_content_ref;

/// Translate an exact artifact for a peer that only accepts its advertised runtime name.
pub(super) async fn peer_wire_model(
    node: &mesh::Node,
    peer_id: iroh::EndpointId,
    model: &str,
    path: &str,
) -> Option<String> {
    if !mesh_llm_types::mesh::model_names::is_artifact_id(model) {
        return None;
    }
    let peers = node.routable_peers().await;
    let peer = peers.iter().find(|peer| peer.id == peer_id)?;
    let names = mesh::peer_models::runtime_names(peer);
    if names.iter().any(|name| name == model) {
        return None;
    }
    names
        .iter()
        .find(|name| {
            let base = name.split('#').next().unwrap_or(name);
            let described = if peer
                .served_model_descriptors
                .iter()
                .any(|d| d.identity.model_name == **name)
            {
                name.as_str()
            } else {
                base
            };
            !matches!(base, "auto" | "mesh")
                && !base.ends_with("@private")
                && !base.ends_with("@incognito")
                && mesh_llm_types::models::discovery::query::validate_id(name).is_ok()
                && mesh::public_model_id_for_routable_model(peer, name) == model
                && !peer
                    .served_model_runtime
                    .iter()
                    .any(|runtime| runtime.model_name == **name && !runtime.ready)
                && super::workload_routing::model_satisfies_request(
                    described,
                    path,
                    &peer.served_model_descriptors,
                )
        })
        .cloned()
}

pub(crate) fn public_model_id(
    model_name: &str,
    descriptor: Option<&mesh::ServedModelDescriptor>,
    profile: &str,
) -> String {
    // A descriptor with an `artifact` field has enough information to
    // produce a public ID that round-trips to the same model. Without
    // it, the HuggingFace path collapses to just the repo name and
    // silently drops the quant-tag suffix the resolver needs, so the
    // `/v1/models` id stops round-tripping. Only use the
    // descriptor-derived id when it can be lossless; otherwise prefer
    // the on-disk file (authoritative for local models), and finally the
    // internal model_name (which always carries the quant suffix our
    // resolver knows how to route).
    let base_id = mesh_llm_types::mesh::model_names::advertised_id(descriptor)
        .or_else(|| public_model_id_from_local_path(model_name))
        .unwrap_or_else(|| model_name.to_string());

    // Append profile suffix for non-default profiles
    if profile.is_empty() {
        base_id
    } else {
        format!("{}#{}", base_id, profile)
    }
}

fn public_model_id_from_local_path(model_name: &str) -> Option<String> {
    // A ref the runtime registered at startup — a runtime-minted
    // `local-gguf/sha256-<digest>` id, a `--model` alias, a configured alias —
    // is already the public id the request resolver routes on. Since
    // `find_model_path` maps it back to its file, re-deriving a ref from that
    // path would rename the model in `/v1/models` (to a host-specific
    // path-hash form, or an HF ref) and break the round trip.
    // A content name is the same on every node, so it needs no derivation either.
    if crate::models::is_served_model_ref(model_name) || is_content_ref(model_name) {
        return None;
    }
    let path = crate::models::find_model_path(model_name);
    if !path.is_file() {
        return None;
    }
    if path.extension().and_then(|extension| extension.to_str()) != Some("gguf") {
        return None;
    }
    Some(crate::models::model_ref_for_path(&path))
}

#[cfg(test)]
mod tests;
