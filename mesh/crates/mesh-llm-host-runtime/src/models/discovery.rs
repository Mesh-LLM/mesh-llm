//! One mesh-scoped catalog shared by native SDK and HTTP projections.

use crate::mesh::{self, ModelRuntimeDescriptor, ServedModelDescriptor};
use crate::network::openai::model_names::public_model_id;
use anyhow::Result;
pub use mesh_llm_types::mesh::ModelWorkloadClass;
pub use mesh_llm_types::models::discovery::{
    MeshModel, MeshModelAvailability, MeshModelKind, MeshModelPage, MeshModelProvider,
    MeshModelQuery,
};
use std::collections::{BTreeMap, BTreeSet};

mod query;
pub use mesh_llm_types::models::discovery::query::{lookup, query_models};
pub(crate) use query::{http_response, parse_params as parse_query_parameters};

/// Snapshot locks must not block the runtime's command and shutdown polling.
pub(crate) fn respond(
    node: mesh::Node,
    mut resp: tokio::sync::oneshot::Sender<Result<Vec<MeshModel>>>,
) -> tokio::task::JoinHandle<()> {
    let shutdown = crate::sdk::embedded_shutdown::SHUTDOWN
        .try_with(Clone::clone)
        .ok();
    tokio::spawn(async move {
        let discover = async move {
            tokio::select! {
                biased;
                _ = crate::sdk::embedded_shutdown::cancelled() => {}
                _ = resp.closed() => {}
                result = collect(&node) => { let _ = resp.send(result); }
            }
        };
        // Spawned tasks do not inherit the runtime's task-local scope.
        if let Some(shutdown) = shutdown {
            crate::sdk::embedded_shutdown::SHUTDOWN
                .scope(shutdown, discover)
                .await;
        } else {
            discover.await;
        }
    })
}

/// Collect only this node's mesh advertisements. Downloads and other memberships
/// are deliberately not queried. Provider facts remain together throughout.
pub(crate) async fn collect(node: &mesh::Node) -> Result<Vec<MeshModel>> {
    let mut catalog = BTreeMap::new();
    collect_local(node, &mut catalog).await?;
    collect_peers(node, &mut catalog).await;
    collect_virtual(node, &mut catalog).await?;
    insert_automatic_directive(&mut catalog, &node.id().to_string());
    Ok(catalog.into_values().map(finish_model).collect())
}

async fn collect_local(node: &mesh::Node, catalog: &mut BTreeMap<String, MeshModel>) -> Result<()> {
    let descriptors = node.served_model_descriptors().await;
    let runtimes = node.model_runtime_descriptors.lock().await.clone();
    let hosted = node.hosted_models().await;
    let plugin_manager = node.plugin_manager().await;
    let endpoints = match &plugin_manager {
        Some(manager) => manager.inference_endpoints().await?,
        None => Vec::new(),
    };
    let local_available = !node
        .activity_policy_guard
        .advertisement_decision(node.public_mesh)
        .withdraw_model_availability;
    let mut names: BTreeSet<_> = node.serving_models().await.into_iter().collect();
    names.extend(hosted.iter().cloned());
    // Native models loaded on demand stay listed while their instance is
    // loaded (parity with the chat-compatible listing), not merely while the
    // host keeps them in its persistent hosted set.
    let lifecycle_names: BTreeSet<String> = node
        .native_model_lifecycle
        .get()
        .map(|lifecycle| lifecycle.model_names().cloned().collect())
        .unwrap_or_default();
    names.extend(lifecycle_names.iter().cloned());
    names.extend(
        descriptors
            .iter()
            .map(|descriptor| descriptor.identity.model_name.clone()),
    );
    for name in names {
        if endpoints
            .iter()
            .any(|endpoint| endpoint.models.contains(&name))
            && !descriptors
                .iter()
                .any(|descriptor| descriptor.identity.model_name == name)
            && !runtimes.iter().any(|runtime| runtime.model_name == name)
        {
            continue;
        }
        insert_observations(
            catalog,
            &name,
            &descriptors,
            &runtimes,
            &ProviderContext {
                provider_id: &node.id().to_string(),
                local: true,
                available: local_available
                    && (hosted.contains(&name) || lifecycle_names.contains(&name)),
                endpoint: None,
            },
        );
    }
    {
        for endpoint in endpoints {
            // The sizes the endpoint states, as gossip advertises them.
            let parameter_counts_b = match &plugin_manager {
                Some(manager) => {
                    manager
                        .endpoint_parameter_counts_b(&endpoint.plugin_name, &endpoint.endpoint_id)
                        .await
                }
                None => BTreeMap::new(),
            };
            for name in endpoint.models {
                // The descriptor gossip and routing use, so the catalog can't
                // describe an endpoint's models differently.
                let descriptor = crate::plugin::inference_routing::plugin_inference_descriptor(
                    &name,
                    endpoint.protocol.as_deref(),
                    parameter_counts_b.get(&name).copied(),
                );
                insert_observations(
                    catalog,
                    &name,
                    &[descriptor],
                    &[],
                    &ProviderContext {
                        provider_id: &node.id().to_string(),
                        local: true,
                        available: local_available,
                        endpoint: Some((&endpoint.plugin_name, &endpoint.endpoint_id)),
                    },
                );
            }
        }
    }
    Ok(())
}

async fn collect_peers(node: &mesh::Node, catalog: &mut BTreeMap<String, MeshModel>) {
    let (peers, liveness): (Vec<_>, Vec<_>) = {
        let state = node.state.lock().await;
        state
            .peers
            .values()
            .filter(|peer| peer.is_admitted())
            .filter(|peer| {
                // A private listing shows only what the scope's nodes serve.
                mesh::current_private_scope().is_none_or(|scope| scope.admits_peer(peer))
            })
            .map(|peer| (peer.clone(), state.peer_has_observed_liveness(peer)))
            .unzip()
    };
    // Listing follows routing. A model that requires a plugin channel no local
    // plugin declares is never routed to (`routing_table`, `routable_peers`),
    // so its provider is listed as unavailable here: `/v1/models` drops it,
    // while the catalog keeps the advertisement and its `requires` so a
    // consumer can see what the node is missing. Likewise a provider whose
    // signed evidence a verifier has not accepted is listed as unavailable.
    let supported_channels = node.supported_model_channels(&peers).await;
    // A blocked peer is never routed to (`routable_peers`), so it is listed
    // as unavailable too.
    let now_ms = crate::network::peer_blocks::now_ms();
    let mut eligible = peers.clone();
    node.filter_current_peer_evidence(&mut eligible).await;
    let eligible: BTreeSet<_> = eligible.iter().map(|peer| peer.id).collect();
    for (peer, live) in peers.into_iter().zip(liveness) {
        let mut names: BTreeSet<_> = peer.serving_models.iter().cloned().collect();
        names.extend(peer.hosted_models.iter().cloned());
        names.extend(
            peer.served_model_descriptors
                .iter()
                .map(|descriptor| descriptor.identity.model_name.clone()),
        );
        let paused = matches!(
            peer.inference_admission_state,
            Some(
                crate::proto::node::InferenceAdmissionState::RemotePaused
                    | crate::proto::node::InferenceAdmissionState::AllPaused
            )
        );
        // `@private`/`@incognito` are reserved request selectors, and `mesh`/`auto`
        // are reserved automatic directives: a peer cannot advertise them.
        names.retain(|name| {
            !crate::network::openai::routing_scope::has_private_model_suffix(name)
                && !crate::network::openai::automatic::is_directive(name)
        });
        for name in names {
            let available = live
                && !paused
                && eligible.contains(&peer.id)
                && !node.peer_blocks.is_blocked(&peer.id, now_ms)
                && mesh::routes_http_model(&peer, &name)
                && !mesh::model_requires_unsupported_channel(&peer, &name, &supported_channels);
            insert_observations(
                catalog,
                &name,
                &peer.served_model_descriptors,
                &peer.served_model_runtime,
                &ProviderContext {
                    provider_id: &peer.id.to_string(),
                    local: false,
                    available,
                    endpoint: None,
                },
            );
        }
    }
}

async fn collect_virtual(
    node: &mesh::Node,
    catalog: &mut BTreeMap<String, MeshModel>,
) -> Result<()> {
    let Some(manager) = node.plugin_manager().await else {
        return Ok(());
    };
    let has_llm = catalog.values().any(MeshModel::is_available_llm);
    for route in manager.virtual_models().await? {
        let generation = route
            .output_modalities
            .iter()
            .any(|modality| modality == "text");
        let available = generation && (!route.requires_candidates || has_llm);
        let class = generation.then_some(ModelWorkloadClass::CausalGeneration);
        let provider = MeshModelProvider {
            provider_id: node.id().to_string(),
            local: true,
            endpoint_id: None,
            plugin: Some(route.plugin_name.clone()),
            workload_class: class,
            available,
            operations: operations(class),
            capabilities: None,
            metadata: None,
            runtime: None,
            thinking: None,
            requires: None,
        };
        catalog.insert(route.model_id.clone(), MeshModel {
            id: route.model_id.clone(), display_name: route.model_id, kind: MeshModelKind::Virtual,
            workload_class: class, availability: availability(available), operations: provider.operations.clone(),
            metadata: None, providers: vec![provider],
            virtual_model: Some(serde_json::json!({ "plugin": route.plugin_name,
                "input_modalities": route.input_modalities, "output_modalities": route.output_modalities,
                "supports_tools": route.supports_tools, "supports_streaming": route.supports_streaming })),
        });
    }
    Ok(())
}

use mesh_llm_types::models::discovery::catalog::insert_automatic_directive;

fn normalized_id(name: &str, descriptor: Option<&ServedModelDescriptor>) -> String {
    let (base, profile) = name.rsplit_once('#').unwrap_or((name, ""));
    public_model_id(base, descriptor, profile)
}

use mesh_llm_types::models::discovery::catalog::{
    self, ProviderContext, availability, finish_model, operations,
};

fn insert_observations(
    catalog: &mut BTreeMap<String, MeshModel>,
    name: &str,
    descriptors: &[ServedModelDescriptor],
    runtimes: &[ModelRuntimeDescriptor],
    context: &ProviderContext<'_>,
) {
    let thinking = (context.local && context.endpoint.is_none())
        .then(|| crate::inference::skippy::local_thinking(name))
        .flatten();
    catalog::insert_observations(
        catalog,
        name,
        descriptors,
        runtimes,
        context,
        normalized_id,
        thinking,
    );
}

#[cfg(test)]
mod tests;
