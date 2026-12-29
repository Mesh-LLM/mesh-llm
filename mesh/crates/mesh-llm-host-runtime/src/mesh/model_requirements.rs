//! Plugin-owned model gates. Membership retains raw advertisements; only local
//! routing projections remove models the local plugin set cannot consume.
use super::{Node, PeerInfo, ServedModelDescriptor};
use crate::plugin::proto;
use std::collections::HashSet;

pub(crate) type ModelRequirements = std::sync::Arc<
    tokio::sync::Mutex<
        std::collections::HashMap<
            String,
            std::collections::HashMap<String, Vec<mesh_llm_types::mesh::ChannelRequirement>>,
        >,
    >,
>;

impl Node {
    pub(crate) async fn apply_model_requirement(
        &self,
        plugin: &str,
        request: proto::ModelRequirementRequest,
    ) -> Result<proto::ModelRequirementResponse, proto::ErrorResponse> {
        let invalid = |message: &str| proto::ErrorResponse {
            code: -32602,
            message: message.to_string(),
            data_json: String::new(),
        };
        if request.model.trim().is_empty()
            || request.model.len() > 1024
            || request.requires.len() > 8
            || request
                .requires
                .iter()
                .map(|r| r.terms.len())
                .sum::<usize>()
                > 4096
        {
            return Err(invalid("invalid model requirement"));
        }
        let manager = self
            .plugin_manager
            .lock()
            .await
            .clone()
            .ok_or_else(|| invalid("plugin manager unavailable"))?;
        // Validate the entire replacement before mutating anything.
        for channel in &request.requires {
            if channel.terms.len() > 1024
                || !manager
                    .plugin_declares_mesh_channel(plugin, &channel.channel)
                    .await
            {
                return Err(invalid("plugin cannot require an undeclared channel"));
            }
        }
        let mut requirements = self.model_requirements.lock().await;
        let owned = requirements.entry(plugin.to_string()).or_default();
        if request.requires.is_empty() {
            owned.remove(&request.model);
        } else {
            let mut channels = request.requires;
            channels.sort_by(|a, b| a.channel.cmp(&b.channel).then(a.terms.cmp(&b.terms)));
            channels.dedup();
            owned.insert(
                request.model,
                channels
                    .into_iter()
                    .map(|r| mesh_llm_types::mesh::ChannelRequirement {
                        channel: r.channel,
                        terms: r.terms,
                    })
                    .collect(),
            );
        }
        Ok(proto::ModelRequirementResponse {})
    }

    pub(crate) async fn descriptors_with_requirements(
        &self,
        models: &[String],
    ) -> Vec<ServedModelDescriptor> {
        let mut descriptors = self.local_descriptors_with_plugins().await;
        // A served model may not have a descriptor yet (plugin endpoint not
        // enumerated, or a model only known by name).
        for model in models {
            if !descriptors.iter().any(|d| d.identity.model_name == *model) {
                if let Some((base, _)) = model.rsplit_once('#')
                    && let Some(descriptor) =
                        descriptors.iter().find(|d| d.identity.model_name == base)
                {
                    let mut scoped = descriptor.clone();
                    scoped.identity.model_name.clone_from(model);
                    descriptors.push(scoped);
                    continue;
                }
                descriptors.extend(super::infer_remote_served_descriptors(
                    model,
                    std::slice::from_ref(model),
                    None,
                ));
            }
        }
        let requirements = self.model_requirements.lock().await;
        for descriptor in &mut descriptors {
            for owned in requirements.values() {
                for (model, channels) in owned {
                    if !mesh_llm_types::mesh::model_names::matches_advertised_identity(
                        &descriptor.identity,
                        model,
                    ) {
                        continue;
                    }
                    descriptor.requires.extend(channels.iter().cloned());
                }
            }
            descriptor
                .requires
                .sort_by(|a, b| a.channel.cmp(&b.channel).then(a.terms.cmp(&b.terms)));
            descriptor.requires.dedup();
        }
        self.report_unmatched_requirements(&descriptors, &requirements)
            .await;
        descriptors
    }

    async fn report_unmatched_requirements(
        &self,
        descriptors: &[ServedModelDescriptor],
        requirements: &std::collections::HashMap<
            String,
            std::collections::HashMap<String, Vec<mesh_llm_types::mesh::ChannelRequirement>>,
        >,
    ) {
        let mut unmatched = HashSet::new();
        let mut warned = self.unmatched_model_requirements.lock().await;
        for (plugin, owned) in requirements.iter() {
            for model in owned.keys() {
                if !descriptors.iter().any(|d| {
                    mesh_llm_types::mesh::model_names::matches_advertised_identity(
                        &d.identity,
                        model,
                    )
                }) {
                    let key = (plugin.clone(), model.clone());
                    unmatched.insert(key.clone());
                    if warned.insert(key) {
                        tracing::warn!(
                            plugin,
                            model,
                            "Model requirement matched no hosted descriptor"
                        );
                    } else {
                        tracing::debug!(
                            plugin,
                            model,
                            "Model requirement still matches no hosted descriptor"
                        );
                    }
                }
            }
        }
        warned.retain(|key| unmatched.contains(key));
    }

    pub(crate) async fn supported_model_channels(&self, peers: &[PeerInfo]) -> HashSet<String> {
        let manager = self.plugin_manager.lock().await.clone();
        let Some(manager) = manager else {
            return HashSet::new();
        };
        let channels: HashSet<_> = peers
            .iter()
            .flat_map(|p| &p.served_model_descriptors)
            .flat_map(|d| d.requires.iter().map(|r| &r.channel))
            .cloned()
            .collect();
        let mut supported = HashSet::new();
        for channel in channels {
            if manager.any_plugin_declares_mesh_channel(&channel).await {
                supported.insert(channel);
            }
        }
        supported
    }

    pub(crate) async fn filter_model_requirements(&self, peers: &mut [PeerInfo]) {
        let supported = self.supported_model_channels(peers).await;
        for peer in peers {
            filter_peer_models(peer, &supported);
        }
    }

    /// A hard exclusion for automatic selection, independent of transient readiness.
    /// Local execution and an ungated replica remain usable even when another
    /// provider requires a channel this client cannot consume.
    pub(crate) async fn model_unavailable_due_to_channels(&self, model: &str) -> bool {
        let peers = self.peers().await;
        let supported = self.supported_model_channels(&peers).await;
        let mut blocked = false;
        for peer in &peers {
            if model_requires_unsupported_channel(peer, model, &supported) {
                blocked = true;
            } else if super::routes_http_model(peer, model) {
                return false;
            }
        }
        if !blocked {
            return false;
        }
        if self
            .hosted_models()
            .await
            .iter()
            .any(|local| local == model)
            || self
                .serving_models()
                .await
                .iter()
                .any(|local| local == model)
        {
            return false;
        }
        !self
            .local_descriptors_with_plugins()
            .await
            .iter()
            .any(|descriptor| {
                super::model_identity::descriptor_matches_routable_name(descriptor, model)
            })
    }

    pub(crate) async fn model_channels_unavailable(&self, peer: &PeerInfo, model: &str) -> bool {
        let supported = self
            .supported_model_channels(std::slice::from_ref(peer))
            .await;
        model_requires_unsupported_channel(peer, model, &supported)
    }
}

/// Whether `peer` advertises `model` (by served name or public ID) with a
/// required channel outside `supported`, the set a local plugin declares.
pub(crate) fn model_requires_unsupported_channel(
    peer: &PeerInfo,
    model: &str,
    supported: &HashSet<String>,
) -> bool {
    // A profile-suffixed served name (`gated#alternate`) rides its base
    // descriptor (`gated`) the same way `insert_observations` maps it for the
    // catalog, so the channel gate must match the base name too or the
    // suffixed provider escapes it.
    let (base, profile) = model.rsplit_once('#').unwrap_or((model, ""));
    peer.served_model_descriptors.iter().any(|d| {
        let name = match d.identity.model_name.rsplit_once('#') {
            Some((_, own)) if own != profile => return false,
            Some(_) => model,
            None => base,
        };
        super::model_identity::descriptor_matches_routable_name(d, name)
            && d.requires.iter().any(|ch| !supported.contains(&ch.channel))
    })
}

fn filter_peer_models(peer: &mut PeerInfo, supported: &HashSet<String>) {
    let excluded: HashSet<_> = peer
        .served_model_descriptors
        .iter()
        .filter(|d| d.requires.iter().any(|ch| !supported.contains(&ch.channel)))
        .map(|d| d.identity.model_name.clone())
        .collect();
    // This is a disposable routing snapshot, never written back into membership.
    peer.served_model_descriptors
        .retain(|d| !excluded.contains(&d.identity.model_name));
    let allowed = |name: &String| {
        !excluded.contains(name)
            && name
                .rsplit_once('#')
                .is_none_or(|(base, _)| !excluded.contains(base))
    };
    peer.hosted_models.retain(allowed);
    peer.serving_models.retain(allowed);
}
