//! Auto-route model admission helpers.
//!
//! Explicit model routing keeps an availability-preserving fallback when every
//! target is cooling. Auto routing can be stricter before it chooses a model:
//! if another model has a healthy target that can fit the request context, it
//! should use that model instead of spending an agent turn on a target we just
//! proved unhealthy or too small.

pub(crate) mod readiness;

use super::{context_budget::preferred_context_budget, workload_routing};
use crate::inference::election;
use crate::mesh;
use crate::network::affinity::AffinityRouter;
use crate::network::router;

fn has_routable_candidate(candidates: &[election::InferenceTarget]) -> bool {
    candidates
        .iter()
        .any(|target| !matches!(target, election::InferenceTarget::None))
}

async fn target_context_satisfies_request(
    node: &mesh::Node,
    model: &str,
    required_tokens: Option<u32>,
    target: &election::InferenceTarget,
) -> bool {
    let Some(required_tokens) = required_tokens else {
        return !matches!(target, election::InferenceTarget::None);
    };
    let context_length = match target {
        election::InferenceTarget::Local(_) => node.local_model_context_length(model).await,
        election::InferenceTarget::Remote(peer_id) => {
            node.peer_model_context_length(*peer_id, model).await
        }
        election::InferenceTarget::None => return false,
    };
    context_length
        .map(|context| context >= required_tokens)
        .unwrap_or(true)
}

async fn context_compatible_targets(
    node: &mesh::Node,
    model: &str,
    required_tokens: Option<u32>,
    candidates: &[election::InferenceTarget],
) -> Vec<election::InferenceTarget> {
    let mut compatible = Vec::new();
    for candidate in candidates {
        if target_context_satisfies_request(node, model, required_tokens, candidate).await {
            compatible.push(candidate.clone());
        }
    }
    compatible
}

/// Keeps in `candidates` the targets with room for the inline media of `body`,
/// and returns the smaller ones that still fit `required_tokens`, to try last.
/// When no target has that room, `candidates` stays as it is.
pub(super) async fn split_off_media_fallback(
    node: &mesh::Node,
    model: &str,
    body: Option<&serde_json::Value>,
    required_tokens: Option<u32>,
    candidates: &mut Vec<election::InferenceTarget>,
) -> Vec<election::InferenceTarget> {
    let Some(preferred_tokens) = preferred_context_budget(body, required_tokens) else {
        return Vec::new();
    };
    let roomy = context_compatible_targets(node, model, Some(preferred_tokens), candidates).await;
    if roomy.is_empty() {
        return Vec::new();
    }
    let mut fallback = context_compatible_targets(node, model, required_tokens, candidates).await;
    fallback.retain(|target| !roomy.contains(target));
    *candidates = roomy;
    fallback
}

/// Require a workload-compatible target that fits context and passes strict health routing.
pub(crate) async fn model_has_eligible_target(
    node: &mesh::Node,
    model: &str,
    required_tokens: Option<u32>,
    request_path: &str,
    candidates: &[election::InferenceTarget],
    affinity: &AffinityRouter,
) -> bool {
    let candidates =
        workload_routing::eligible_targets(node, model, request_path, candidates).await;
    let context_compatible =
        context_compatible_targets(node, model, required_tokens, &candidates).await;
    if !has_routable_candidate(&context_compatible) {
        return false;
    }
    has_routable_candidate(&affinity.route_strict_eligible_candidates(model, &context_compatible))
}

/// Apply the same workload, context, and health admission to advertised remote hosts.
#[cfg(test)]
pub(crate) async fn model_has_eligible_remote_host(
    node: &mesh::Node,
    model: &str,
    required_tokens: Option<u32>,
    request_path: &str,
    affinity: &AffinityRouter,
) -> bool {
    let targets: Vec<election::InferenceTarget> = node
        .hosts_for_model(model)
        .await
        .into_iter()
        .map(election::InferenceTarget::Remote)
        .collect();
    model_has_eligible_target(
        node,
        model,
        required_tokens,
        request_path,
        &targets,
        affinity,
    )
    .await
}

/// Whether this node itself serves `model`, independent of the target table.
///
/// A freshly started serve node loads its model and records it in
/// `serving_models` / `hosted_models` before the election target table and peer
/// gossip catch up. During that window the model has no routable target and no
/// remote host, so a strict readiness check would exclude the node's own model
/// from auto routing. This keeps it eligible.
pub(crate) async fn model_is_locally_served(node: &mesh::Node, model: &str) -> bool {
    node.hosted_models().await.iter().any(|m| m == model)
        || node.serving_models().await.iter().any(|m| m == model)
}

pub(crate) fn pool_for_ready_models<'a>(
    available: &[router::RoutingCandidate<'a>],
    ready_models: &[&str],
) -> Vec<router::RoutingCandidate<'a>> {
    let ready = available
        .iter()
        .filter(|candidate| ready_models.contains(&candidate.name))
        .cloned()
        .collect::<Vec<_>>();
    if ready.is_empty() {
        available.to_vec()
    } else {
        ready
    }
}

/// Select model names with a ready remote host for this endpoint and context budget.
#[cfg(test)]
pub(crate) async fn ready_remote_models<'a>(
    node: &mesh::Node,
    required_tokens: Option<u32>,
    request_path: &str,
    available: &[router::RoutingCandidate<'a>],
    affinity: &AffinityRouter,
) -> Vec<&'a str> {
    let mut ready_models = Vec::new();
    for candidate in available {
        if model_has_eligible_remote_host(
            node,
            candidate.name,
            required_tokens,
            request_path,
            affinity,
        )
        .await
        {
            ready_models.push(candidate.name);
        }
    }
    ready_models
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_route_pool_prefers_ready_models_when_any_ready() {
        let caps = crate::models::ModelCapabilities::default();
        let available = vec![
            router::RoutingCandidate::unscored("cooling-model", caps),
            router::RoutingCandidate::unscored("ready-model", caps),
        ];

        let pool = pool_for_ready_models(&available, &["ready-model"]);

        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0].name, "ready-model");
    }

    #[tokio::test]
    async fn model_served_by_nobody_is_not_locally_served() {
        let node = mesh::Node::new_for_tests(crate::mesh::NodeRole::Worker)
            .await
            .expect("test node");

        assert!(!model_is_locally_served(&node, "phantom/model:Q4_K_M").await);
    }

    #[tokio::test]
    async fn freshly_loaded_local_model_stays_eligible_before_targets_populate() {
        let node = mesh::Node::new_for_tests(crate::mesh::NodeRole::Worker)
            .await
            .expect("test node");
        // A serve node records its model here before the election target table
        // and peer gossip catch up.
        node.set_hosted_models(vec!["local/fresh-model:Q4_K_M".to_string()])
            .await;

        assert!(model_is_locally_served(&node, "local/fresh-model:Q4_K_M").await);
        assert!(!model_is_locally_served(&node, "some/other-model:Q4_K_M").await);
    }

    #[test]
    fn auto_route_pool_preserves_availability_when_none_ready() {
        let caps = crate::models::ModelCapabilities::default();
        let available = vec![
            router::RoutingCandidate::unscored("cooling-a", caps),
            router::RoutingCandidate::unscored("cooling-b", caps),
        ];

        let pool = pool_for_ready_models(&available, &[]);

        assert_eq!(pool.len(), available.len());
        assert_eq!(pool[0].name, "cooling-a");
        assert_eq!(pool[1].name, "cooling-b");
    }
}
