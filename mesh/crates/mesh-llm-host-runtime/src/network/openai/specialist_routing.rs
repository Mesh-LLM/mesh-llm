//! Domain-specialist pre-routing and privacy-preserving System One `/v1/decisions`
//! client.
//!
//! When the ready candidate pool holds both generalist models and domain-specialised
//! models (for example, medical `MedGemma-2` or Australian/international legal
//! `Saul-Instruct`), [`select_specialist_or_general`] queries an eligible System
//! One `/v1/decisions` endpoint to decide whether the user's prompt clearly
//! belongs to a specialist's domain and scope or should stay on the generalist
//! model.
//!
//! Core automatic routing (`model: "mesh"` and its deprecated `"auto"` alias)
//! always dispatches to one selected model. Multi-model / dual-answer execution
//! lives behind the virtual-model plugin boundary (`Mesh-LLM/moa-plugin`).

use crate::inference::election::{self, InferenceTarget};
use crate::mesh::{self, ModelSpecialty, ServedModelDescriptor};
use crate::network::openai::forwarded_request::prepare_peer_forwarded_request;
use crate::network::openai::ingress::parse_mesh_routing_headers;
use crate::network::openai::request_parse::{BufferedHttpRequest, MAX_BODY_BYTES};
use crate::network::openai::response::{
    BodyReader, ResponseBodyReadLimits, acquire_local_attempt_upstream, probe_http_response,
    probe_http_response_local, try_parse_response_headers,
};
use crate::network::openai::workload_routing;
use crate::network::request_trust::{self, RequestTrust};
use crate::network::router::RoutingCandidate;
use anyhow::{Context, Result, anyhow, bail};
use mesh_llm_events::logging::identifiers::RequestId;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncWriteExt};

const DECISIONS_PATH: &str = "/v1/decisions";
const MAX_PROMPT_CHARS_FOR_DECISION: usize = 6_000;
const DECISION_TIMEOUT: Duration = Duration::from_secs(5);
const DECISION_FAILURE_COOLDOWN: Duration = Duration::from_secs(30);
/// Skippy's causal `/v1/decisions` handler accepts at most 26 choices (`A..Z`).
/// Reserve one slot for `"general"` so specialist routing stays within the
/// contract even on large meshes with many advertised specialties.
const MAX_DECISION_CHOICES: usize = 26;
const MAX_SPECIALIST_DECISION_CHOICES: usize = MAX_DECISION_CHOICES - 1;

/// What pre-routing decided for an automatic request.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpecialistPreRoute {
    /// Selected model for single-model dispatch (`general_model` or `specialist_model`).
    pub(crate) selected_model: String,
    /// Baseline generalist model selected by capability/capacity or conversation affinity.
    pub(crate) general_model: String,
    /// Specific advertised specialty justifying `selected_model` when a specialist was chosen.
    pub(crate) selected_specialty: Option<ModelSpecialty>,
}

#[derive(Clone, Debug)]
struct DecisionEndpoint {
    model: String,
    target: InferenceTarget,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum DecisionCooldownKey {
    Local {
        node_id: iroh::EndpointId,
        port: u16,
    },
    Remote {
        node_id: iroh::EndpointId,
        peer_id: iroh::EndpointId,
    },
}

fn decision_cooldowns() -> &'static Mutex<HashMap<DecisionCooldownKey, Instant>> {
    static COOLDOWNS: OnceLock<Mutex<HashMap<DecisionCooldownKey, Instant>>> = OnceLock::new();
    COOLDOWNS.get_or_init(Mutex::default)
}

fn cooldown_key_for(
    node_id: iroh::EndpointId,
    target: &InferenceTarget,
) -> Option<DecisionCooldownKey> {
    match *target {
        InferenceTarget::Local(port) => Some(DecisionCooldownKey::Local { node_id, port }),
        InferenceTarget::Remote(peer_id) => Some(DecisionCooldownKey::Remote { node_id, peer_id }),
        InferenceTarget::None => None,
    }
}

fn is_decision_target_cooling(node_id: iroh::EndpointId, target: &InferenceTarget) -> bool {
    let Some(key) = cooldown_key_for(node_id, target) else {
        return true;
    };
    let now = Instant::now();
    let mut map = decision_cooldowns()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.retain(|_, until| *until > now);
    map.get(&key).is_some_and(|until| *until > now)
}

#[cfg(test)]
pub(in crate::network::openai) fn is_decision_target_cooling_for_test(
    node_id: iroh::EndpointId,
    target: &InferenceTarget,
) -> bool {
    is_decision_target_cooling(node_id, target)
}

fn record_decision_target_failure(node_id: iroh::EndpointId, target: &InferenceTarget) {
    let Some(key) = cooldown_key_for(node_id, target) else {
        return;
    };
    let until = Instant::now() + DECISION_FAILURE_COOLDOWN;
    decision_cooldowns()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, until);
}

#[derive(Clone, Debug)]
struct SelectedSpecialistSpecialty {
    model: String,
    specialty: ModelSpecialty,
}

fn pending_selected_specialties() -> &'static Mutex<HashMap<u64, SelectedSpecialistSpecialty>> {
    static PENDING: OnceLock<Mutex<HashMap<u64, SelectedSpecialistSpecialty>>> = OnceLock::new();
    PENDING.get_or_init(Mutex::default)
}

/// Bind the selected specialist's advertised specialty to the host-owned
/// `exchange_seq` so overlapping requests with the same caller-supplied
/// `x-request-id` cannot overwrite or clear each other's selection.
pub(crate) fn record_selected_specialty(
    exchange_seq: u64,
    model: &str,
    specialty: Option<ModelSpecialty>,
) {
    let mut map = pending_selected_specialties()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match specialty {
        Some(specialty) => {
            map.insert(
                exchange_seq,
                SelectedSpecialistSpecialty {
                    model: model.to_string(),
                    specialty,
                },
            );
        }
        None => {
            map.remove(&exchange_seq);
        }
    }
}

pub(crate) fn selected_specialty_for_request(
    exchange_seq: u64,
    model: &str,
) -> Option<ModelSpecialty> {
    let map = pending_selected_specialties()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.get(&exchange_seq)
        .filter(|entry| entry.model == model)
        .map(|entry| entry.specialty.clone())
}

pub(crate) fn clear_selected_specialty(exchange_seq: u64) {
    pending_selected_specialties()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&exchange_seq);
}

/// Drop guard that clears any pending selected-specialty entry on normal
/// return, early return, or task abort (e.g. WebSocket close).
pub(crate) struct SelectedSpecialtyGuard(u64);

impl Drop for SelectedSpecialtyGuard {
    fn drop(&mut self) {
        clear_selected_specialty(self.0);
    }
}

pub(crate) fn selected_specialty_guard(exchange_seq: u64) -> SelectedSpecialtyGuard {
    SelectedSpecialtyGuard(exchange_seq)
}

#[derive(Serialize)]
struct DecisionsWireRequest<'a> {
    model: &'a str,
    input: &'a str,
    questions: Vec<ChoiceQuestionWire<'a>>,
}

#[derive(Serialize)]
struct ChoiceQuestionWire<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    name: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<&'a str>,
    choices: Vec<ChoiceOptionWire>,
}

#[derive(Serialize)]
struct ChoiceOptionWire {
    value: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
}

#[derive(Deserialize)]
struct DecisionsWireResponse {
    #[serde(default)]
    answers: Vec<ChoiceAnswerWire>,
}

#[derive(Deserialize)]
struct ChoiceAnswerWire {
    #[serde(default)]
    name: String,
    #[serde(default)]
    choice: Option<String>,
    #[serde(default)]
    probabilities: Vec<ChoiceProbabilityWire>,
}

#[derive(Deserialize)]
struct ChoiceProbabilityWire {
    value: String,
    probability: f64,
}

#[derive(Debug)]
struct ChoiceVerdict {
    choice: String,
    _probabilities: BTreeMap<String, f64>,
}

/// Extract bounded plain-text conversation context from a normalized chat request
/// body so `/v1/decisions` sees the user's question (and recent turns) without
/// raw tool schemas or base64 blobs.
pub(crate) fn extract_decision_prompt(body: &Value) -> Option<String> {
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        return extract_messages_prompt(messages);
    }
    body.get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|trimmed| !trimmed.is_empty())
        .map(|trimmed| truncate_utf8_tail(trimmed, MAX_PROMPT_CHARS_FOR_DECISION))
}

fn extract_messages_prompt(messages: &[Value]) -> Option<String> {
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        if matches!(role, "tool" | "function") || message_has_tool_calls(msg) {
            return None;
        }
    }

    let mut latest_user = None;
    for (idx, msg) in messages.iter().enumerate().rev() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        if role == "user" {
            let text = extract_message_content_text(msg.get("content"))?;
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                latest_user = Some((idx, trimmed.to_string()));
                break;
            }
        }
    }
    let (latest_idx, latest_text) = latest_user?;

    let mut parts = Vec::new();
    for msg in &messages[..latest_idx] {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        if matches!(role, "system" | "developer") {
            let text = extract_message_content_text(msg.get("content"))?;
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                parts.push(format!("System context: {trimmed}"));
            }
        }
    }
    parts.push(format!("Current user turn: {latest_text}"));
    let joined = parts.join("\n\n");
    let joined = joined.trim();
    (!joined.is_empty()).then(|| truncate_utf8_tail(joined, MAX_PROMPT_CHARS_FOR_DECISION))
}

fn message_has_tool_calls(msg: &Value) -> bool {
    msg.get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty())
}

fn extract_message_content_text(content: Option<&Value>) -> Option<String> {
    let content = content?;
    match content {
        Value::Null => Some(String::new()),
        Value::String(s) => Some(s.clone()),
        Value::Array(items) => {
            let mut segments = Vec::new();
            for item in items {
                let kind = item.get("type").and_then(Value::as_str).unwrap_or("text");
                if !matches!(kind, "text" | "input_text" | "output_text") {
                    return None;
                }
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    segments.push(text);
                }
            }
            Some(segments.join("\n"))
        }
        _ => None,
    }
}

fn truncate_utf8_tail(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    text.chars().skip(count - max_chars).collect()
}

fn format_scale_tag(parameter_count_b: Option<f64>) -> String {
    match parameter_count_b.filter(|b| b.is_finite() && *b > 0.0) {
        Some(b) if b >= 10.0 => format!(" (~{b:.0}B)"),
        Some(b) => format!(" (~{b:.1}B)"),
        None => String::new(),
    }
}

/// Format a specialist candidate's advertised specialties and scale into a
/// concise, concrete choice description for `/v1/decisions`.
pub(crate) fn describe_specialist_candidate(
    model_name: &str,
    parameter_count_b: Option<f64>,
    specialties: &[ModelSpecialty],
) -> String {
    let mut parts = Vec::with_capacity(specialties.len());
    for spec in specialties {
        let mut label = format!("{} specialist", spec.domain);
        if let Some(scope) = spec.scope.as_deref().filter(|s| !s.is_empty()) {
            label.push_str(&format!(" (scope: {scope})"));
        }
        if let Some(desc) = spec.description.as_deref().filter(|s| !s.is_empty()) {
            label.push_str(&format!(" — {desc}"));
        }
        parts.push(label);
    }
    let scale = format_scale_tag(parameter_count_b);
    format!("Model '{model_name}'{scale}: {}", parts.join("; "))
}

#[derive(Clone, Copy)]
struct RoutingHeaderFilter<'a> {
    forced_target: Option<iroh::EndpointId>,
    excluded: &'a [iroh::EndpointId],
}

impl RoutingHeaderFilter<'_> {
    fn is_constrained(self) -> bool {
        self.forced_target.is_some() || !self.excluded.is_empty()
    }

    fn allows_host(self, host: iroh::EndpointId) -> bool {
        !self.excluded.contains(&host) && self.forced_target.is_none_or(|pinned| pinned == host)
    }
}

/// Filter candidates by `x-mesh-target` / `x-mesh-exclude` (and optional
/// specialty requirement) so specialist pre-routing never selects a model or
/// specialty that cannot be served under the caller's routing headers.
async fn model_servable_under_routing_headers(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    model: &str,
    path: &str,
    trust: RequestTrust,
    filter: RoutingHeaderFilter<'_>,
    required_specialty: Option<&ModelSpecialty>,
) -> bool {
    if local_placement_servable(
        node,
        targets,
        model,
        path,
        trust,
        filter,
        required_specialty,
    )
    .await
    {
        return true;
    }
    remote_placement_servable(node, model, path, trust, filter, required_specialty).await
}

async fn local_placement_servable(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    model: &str,
    path: &str,
    trust: RequestTrust,
    filter: RoutingHeaderFilter<'_>,
    required_specialty: Option<&ModelSpecialty>,
) -> bool {
    if !filter.allows_host(node.id()) {
        return false;
    }
    let Some(targets) = targets else {
        return false;
    };
    let mut candidates =
        workload_routing::eligible_targets(node, model, path, &targets.candidates(model)).await;
    candidates.retain(|target| match target {
        InferenceTarget::Local(_) => true,
        InferenceTarget::Remote(peer_id) => filter.allows_host(*peer_id),
        InferenceTarget::None => false,
    });
    let permitted = request_trust::permitted(node, trust, model, path, candidates).await;
    let scoped =
        filter_targets_for_specialty(node, model, path, required_specialty, permitted).await;
    !scoped.is_empty()
}

async fn remote_placement_servable(
    node: &mesh::Node,
    model: &str,
    path: &str,
    trust: RequestTrust,
    filter: RoutingHeaderFilter<'_>,
    required_specialty: Option<&ModelSpecialty>,
) -> bool {
    let mut remote_hosts: Vec<iroh::EndpointId> = node
        .hosts_for_model(model)
        .await
        .into_iter()
        .filter(|id| filter.allows_host(*id))
        .collect();
    retain_hosts_in_private_scope(node, model, &mut remote_hosts).await;
    let remote_hosts =
        workload_routing::eligible_remote_hosts(node, model, path, &remote_hosts).await;
    let remote_hosts = request_trust::permitted_hosts(node, trust, model, path, remote_hosts).await;
    let remote_targets = remote_hosts
        .into_iter()
        .map(InferenceTarget::Remote)
        .collect();
    let scoped =
        filter_targets_for_specialty(node, model, path, required_specialty, remote_targets).await;
    !scoped.is_empty()
}

async fn filter_targets_for_specialty(
    node: &mesh::Node,
    model: &str,
    path: &str,
    required_specialty: Option<&ModelSpecialty>,
    candidates: Vec<InferenceTarget>,
) -> Vec<InferenceTarget> {
    let Some(required) = required_specialty else {
        return candidates;
    };
    let local = node.served_model_descriptors().await;
    let state = node.state.lock().await;
    candidates
        .into_iter()
        .filter(|target| {
            let descriptors = match target {
                InferenceTarget::Local(_) => local.as_slice(),
                InferenceTarget::Remote(peer_id) => state
                    .peers
                    .get(peer_id)
                    .map_or(&[][..], |peer| peer.served_model_descriptors.as_slice()),
                InferenceTarget::None => return false,
            };
            workload_routing::descriptor_matches_specialty(
                model,
                path,
                descriptors,
                matches!(target, InferenceTarget::Local(_)),
                required,
            )
        })
        .collect()
}

async fn retain_hosts_in_private_scope(
    node: &mesh::Node,
    model: &str,
    remote_hosts: &mut Vec<iroh::EndpointId>,
) {
    if mesh::current_private_scope().is_none() || remote_hosts.is_empty() {
        return;
    }
    let mut found = election::ModelTargets::default();
    found.targets.insert(
        model.to_string(),
        remote_hosts
            .iter()
            .copied()
            .map(InferenceTarget::Remote)
            .collect(),
    );
    let kept = node
        .targets_in_current_private_scope(found)
        .await
        .candidates(model);
    remote_hosts.retain(|id| kept.contains(&InferenceTarget::Remote(*id)));
}

fn collect_decision_model_names(descriptors: &[ServedModelDescriptor]) -> Vec<String> {
    let mut models = Vec::new();
    for descriptor in descriptors {
        if workload_routing::descriptor_supports_system_one(descriptor)
            && !models
                .iter()
                .any(|existing| existing == &descriptor.identity.model_name)
        {
            models.push(descriptor.identity.model_name.clone());
        }
    }
    models
}

/// Discover an eligible System One `/v1/decisions` endpoint obeying the exact
/// same privacy scope, `peer_blocks`, `x-mesh-target`, `x-mesh-exclude`,
/// cooldown, and `RequestTrust` constraints as the generator models.
async fn find_decision_endpoint(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    descriptors: &[ServedModelDescriptor],
    request: &BufferedHttpRequest,
) -> Option<DecisionEndpoint> {
    let (forced_target, excluded) = parse_mesh_routing_headers(request).ok()?;
    let filter = RoutingHeaderFilter {
        forced_target,
        excluded: &excluded,
    };
    let decision_models = collect_decision_model_names(descriptors);
    if decision_models.is_empty() {
        return None;
    }

    if let Some(local) =
        find_local_decision_endpoint(node, targets, &decision_models, request.trust, filter).await
    {
        return Some(local);
    }

    // Under `RequestTrust::Receipts`, `/v1/decisions` is not a receipt-emitting
    // wire endpoint (`request_trust::covers("/v1/decisions") == false`). Never
    // send prompt text to a remote peer's unreceipted `/v1/decisions` surface.
    if request.trust.requires_receipts() {
        return None;
    }

    find_remote_decision_endpoint(node, &decision_models, request.trust, filter).await
}

async fn find_local_decision_endpoint(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    decision_models: &[String],
    trust: RequestTrust,
    filter: RoutingHeaderFilter<'_>,
) -> Option<DecisionEndpoint> {
    let self_id = node.id();
    let private_scope = mesh::current_private_scope();
    let local_allowed = filter.allows_host(self_id)
        && private_scope
            .as_ref()
            .is_none_or(|scope| node.local_in_private_scope(scope));
    if !local_allowed {
        return None;
    }
    let targets = targets?;
    let scoped_targets = if private_scope.is_some() {
        node.targets_in_current_private_scope(targets.clone()).await
    } else {
        targets.clone()
    };
    let receipts_required = trust.requires_receipts();

    for model in decision_models {
        if node.model_unavailable_due_to_channels(model).await {
            continue;
        }
        if receipts_required && !request_trust::permits_local_runtime(node, trust, model) {
            continue;
        }
        let eligible = workload_routing::eligible_targets(
            node,
            model,
            DECISIONS_PATH,
            &scoped_targets.candidates(model),
        )
        .await;
        for target in eligible {
            if matches!(target, InferenceTarget::Local(_))
                && !is_decision_target_cooling(self_id, &target)
            {
                return Some(DecisionEndpoint {
                    model: model.clone(),
                    target,
                });
            }
        }
    }
    None
}

async fn find_remote_decision_endpoint(
    node: &mesh::Node,
    decision_models: &[String],
    trust: RequestTrust,
    filter: RoutingHeaderFilter<'_>,
) -> Option<DecisionEndpoint> {
    let self_id = node.id();
    for model in decision_models {
        if node.model_unavailable_due_to_channels(model).await {
            continue;
        }
        let mut remote_hosts: Vec<iroh::EndpointId> = node
            .hosts_for_model(model)
            .await
            .into_iter()
            .filter(|id| filter.allows_host(*id))
            .collect();
        retain_hosts_in_private_scope(node, model, &mut remote_hosts).await;
        if remote_hosts.is_empty() {
            continue;
        }
        let remote_hosts =
            workload_routing::eligible_remote_hosts(node, model, DECISIONS_PATH, &remote_hosts)
                .await;
        let remote_hosts =
            request_trust::permitted_hosts(node, trust, model, DECISIONS_PATH, remote_hosts).await;
        for peer_id in remote_hosts {
            let target = InferenceTarget::Remote(peer_id);
            if !is_decision_target_cooling(self_id, &target) {
                return Some(DecisionEndpoint {
                    model: model.clone(),
                    target,
                });
            }
        }
    }
    None
}

/// Execute one `/v1/decisions` choice query against `endpoint`.
async fn query_decision_choice(
    node: &mesh::Node,
    endpoint: &DecisionEndpoint,
    input: &str,
    question_name: &'static str,
    instructions: &str,
    choices: Vec<ChoiceOptionWire>,
) -> Result<ChoiceVerdict> {
    let payload = DecisionsWireRequest {
        model: &endpoint.model,
        input,
        questions: vec![ChoiceQuestionWire {
            kind: "choice",
            name: question_name,
            instructions: Some(instructions),
            choices,
        }],
    };
    let body_bytes = serde_json::to_vec(&payload).context("serialize /v1/decisions body")?;
    let mut raw_request = format!(
        "POST {DECISIONS_PATH} HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         x-request-id: {}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        RequestId::new().as_uuid(),
        body_bytes.len(),
    )
    .into_bytes();
    raw_request.extend_from_slice(&body_bytes);

    let outcome = tokio::time::timeout(
        DECISION_TIMEOUT,
        send_raw_decision_http(node, endpoint, &raw_request),
    )
    .await;

    let (status_code, response_bytes) = match outcome {
        Ok(Ok(resp)) => resp,
        Ok(Err(err)) => {
            record_decision_target_failure(node.id(), &endpoint.target);
            return Err(err);
        }
        Err(_) => {
            record_decision_target_failure(node.id(), &endpoint.target);
            bail!("/v1/decisions timed out");
        }
    };

    if !(200..300).contains(&status_code) {
        if status_code >= 500 {
            record_decision_target_failure(node.id(), &endpoint.target);
        }
        bail!("/v1/decisions returned HTTP {status_code}");
    }
    let parsed: DecisionsWireResponse = match serde_json::from_slice(&response_bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            record_decision_target_failure(node.id(), &endpoint.target);
            return Err(err).context("parse /v1/decisions JSON response");
        }
    };
    let Some(answer) = parsed
        .answers
        .into_iter()
        .find(|ans| ans.name == question_name)
    else {
        record_decision_target_failure(node.id(), &endpoint.target);
        bail!("/v1/decisions missing answer '{question_name}'");
    };
    let Some(choice) = answer.choice else {
        record_decision_target_failure(node.id(), &endpoint.target);
        bail!("/v1/decisions answer missing 'choice'");
    };
    let probabilities = answer
        .probabilities
        .into_iter()
        .map(|entry| (entry.value, entry.probability))
        .collect();
    Ok(ChoiceVerdict {
        choice,
        _probabilities: probabilities,
    })
}

async fn send_raw_decision_http(
    node: &mesh::Node,
    endpoint: &DecisionEndpoint,
    raw_request: &[u8],
) -> Result<(u16, Vec<u8>)> {
    match endpoint.target {
        InferenceTarget::Local(port) => {
            send_local_decision_http(node, port, &endpoint.model, raw_request).await
        }
        InferenceTarget::Remote(peer_id) => {
            send_remote_decision_http(node, peer_id, raw_request).await
        }
        InferenceTarget::None => bail!("no target for decision endpoint"),
    }
}

async fn send_local_decision_http(
    node: &mesh::Node,
    port: u16,
    model: &str,
    raw_request: &[u8],
) -> Result<(u16, Vec<u8>)> {
    let private_scope = mesh::current_private_scope();
    let private = private_scope.is_some();
    let marked;
    let request_bytes = match private_scope {
        Some(scope) => {
            if !node.local_in_private_scope(&scope) {
                bail!("local node is outside current private scope");
            }
            marked = crate::network::openai::routing_scope::mark_private_for_local_server(
                raw_request,
                &scope,
            );
            &marked[..]
        }
        None => raw_request,
    };
    let classified = mesh::request_tier::mark_class_for_local_server(request_bytes, private);
    let request_bytes = classified.as_deref().unwrap_or(request_bytes);

    let mut upstream = acquire_local_attempt_upstream(node, port, Some(model))
        .await
        .map_err(|()| anyhow!("local decision runtime on port {port} unavailable"))?;
    let _inflight = node.begin_inflight_request();
    let _ = upstream.stream.set_nodelay(true);
    upstream
        .stream
        .write_all(request_bytes)
        .await
        .context("write /v1/decisions to local runtime")?;
    let probe = probe_http_response_local(&mut upstream.stream).await?;
    read_probed_http_body(&mut upstream.stream, probe).await
}

async fn send_remote_decision_http(
    node: &mesh::Node,
    peer_id: iroh::EndpointId,
    raw_request: &[u8],
) -> Result<(u16, Vec<u8>)> {
    let forwarded = prepare_peer_forwarded_request(raw_request, None)?;
    let (mut quic_send, mut quic_recv) = node
        .open_inference_http_tunnel(peer_id)
        .await
        .with_context(|| format!("open decision tunnel to {}", peer_id.fmt_short()))?;
    quic_send
        .write_all(&forwarded)
        .await
        .context("write /v1/decisions to remote peer")?;
    let _ = quic_send.finish();
    let probe = probe_http_response(&mut quic_recv).await?;
    read_probed_http_body(&mut quic_recv, probe).await
}

async fn read_probed_http_body<R: AsyncRead + Unpin>(
    reader: &mut R,
    probe: crate::network::openai::response::ResponseProbe,
) -> Result<(u16, Vec<u8>)> {
    let parsed = try_parse_response_headers(&probe.buffered)?
        .ok_or_else(|| anyhow!("incomplete HTTP response headers"))?;
    let initial_body = probe.buffered[parsed.header_end..].to_vec();
    let mut body_reader =
        BodyReader::new(reader, initial_body, parsed.chunked, parsed.content_length);
    let mut body = Vec::new();
    let limits = ResponseBodyReadLimits {
        max_body_bytes: MAX_BODY_BYTES,
        idle_timeout: DECISION_TIMEOUT,
    };
    while let Some(chunk) = tokio::time::timeout(limits.idle_timeout, body_reader.next())
        .await
        .context("response body read timed out")??
    {
        if body.len().saturating_add(chunk.len()) > limits.max_body_bytes {
            bail!("response body exceeds {} bytes", limits.max_body_bytes);
        }
        body.extend_from_slice(&chunk);
    }
    Ok((parsed.status_code, body))
}

const ROUTE_INSTRUCTIONS: &str = "\
Select which model should answer the user's request.\n\
Choose 'general' UNLESS the request clearly falls inside a specialist's stated strengths AND \
does not hit any exclusion or scale limitation noted in that specialist's description.\n\
Rules:\n\
- Keep 'general' for software engineering, coding, debugging APIs (even when the payload involves medical codes or legal data), general chat, or creative writing.\n\
- Keep 'general' for multi-step statutory application, consumer-law hypotheticals, or complex multi-provision legal analysis whenever the legal specialist is a smaller case-law recall model or notes a generalist preference for statutory application.\n\
- Route to a medical/clinical specialist for clinical notes, patient cases, dosage/infusion rate calculations, medical diagnosis, pharmacology, pathology, or biomedical QA.\n\
- Route to a legal specialist for closed-book court holdings, case-law citations, precedent recall, or legal doctrine within its stated jurisdiction.\n\
- Respect model scale and stated exclusions: never route to a smaller specialist on a task type its description recommends keeping on a larger generalist.\n\
- When uncertain or when the domain is outside every specialist's scope, choose 'general'.";

struct ServableSpecialistOption<'a> {
    name: &'a str,
    parameter_count_b: Option<f64>,
    specialties: Vec<ModelSpecialty>,
}

/// Filter `candidates` to those servable under `x-mesh-target` / `x-mesh-exclude`
/// headers when the request carries routing constraints. Falls back to the full
/// slice if headers are absent, invalid, or match nothing.
pub(crate) async fn filter_candidates_for_routing_headers<'a>(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    request: &BufferedHttpRequest,
    candidates: &[RoutingCandidate<'a>],
) -> Vec<RoutingCandidate<'a>> {
    let Ok((forced_target, excluded)) = parse_mesh_routing_headers(request) else {
        return candidates.to_vec();
    };
    let filter = RoutingHeaderFilter {
        forced_target,
        excluded: &excluded,
    };
    if !filter.is_constrained() {
        return candidates.to_vec();
    }
    let mut filtered = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if model_servable_under_routing_headers(
            node,
            targets,
            cand.name,
            &request.client_path,
            request.trust,
            filter,
            None,
        )
        .await
        {
            let mut narrowed = cand.clone();
            if !narrowed.specialties.is_empty() {
                let mut eligible_specs = Vec::with_capacity(narrowed.specialties.len());
                for spec in &narrowed.specialties {
                    if model_servable_under_routing_headers(
                        node,
                        targets,
                        cand.name,
                        &request.client_path,
                        request.trust,
                        filter,
                        Some(spec),
                    )
                    .await
                    {
                        eligible_specs.push(spec.clone());
                    }
                }
                narrowed.specialties = eligible_specs;
            }
            filtered.push(narrowed);
        }
    }
    if filtered.is_empty() {
        candidates.to_vec()
    } else {
        filtered
    }
}

async fn resolve_servable_baseline(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    request: &BufferedHttpRequest,
    available: &[RoutingCandidate<'_>],
    general_model: &str,
    filter: RoutingHeaderFilter<'_>,
) -> String {
    if !filter.is_constrained()
        || model_servable_under_routing_headers(
            node,
            targets,
            general_model,
            &request.client_path,
            request.trust,
            filter,
            None,
        )
        .await
    {
        return general_model.to_string();
    }

    for cand in available.iter().filter(|cand| !cand.is_specialist()) {
        if model_servable_under_routing_headers(
            node,
            targets,
            cand.name,
            &request.client_path,
            request.trust,
            filter,
            None,
        )
        .await
        {
            return cand.name.to_string();
        }
    }

    // When routing headers exclude every generalist, fall back to a servable specialist
    // rather than failing on an excluded generalist.
    for cand in available.iter().filter(|cand| cand.is_specialist()) {
        if model_servable_under_routing_headers(
            node,
            targets,
            cand.name,
            &request.client_path,
            request.trust,
            filter,
            None,
        )
        .await
        {
            return cand.name.to_string();
        }
    }

    general_model.to_string()
}

async fn collect_servable_specialists<'a>(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    request: &BufferedHttpRequest,
    available: &'a [RoutingCandidate<'a>],
    effective_general: &str,
    filter: RoutingHeaderFilter<'_>,
) -> Vec<ServableSpecialistOption<'a>> {
    let mut specialists: Vec<ServableSpecialistOption<'a>> = Vec::new();
    for cand in available.iter().filter(|cand| cand.is_specialist()) {
        if cand.name == effective_general
            || specialists
                .iter()
                .any(|existing| existing.name == cand.name)
        {
            continue;
        }
        let mut servable_specs = Vec::with_capacity(cand.specialties.len());
        for spec in &cand.specialties {
            let servable = model_servable_under_routing_headers(
                node,
                targets,
                cand.name,
                &request.client_path,
                request.trust,
                filter,
                Some(spec),
            )
            .await;
            if servable {
                servable_specs.push(spec.clone());
            }
        }
        if !servable_specs.is_empty() {
            specialists.push(ServableSpecialistOption {
                name: cand.name,
                parameter_count_b: cand.parameter_count_b,
                specialties: servable_specs,
            });
        }
    }
    specialists
}

fn build_routing_choices(
    available: &[RoutingCandidate<'_>],
    effective_general: &str,
    specialists: &[ServableSpecialistOption<'_>],
) -> Vec<(ChoiceOptionWire, Option<(String, ModelSpecialty)>)> {
    let general_scale = format_scale_tag(
        available
            .iter()
            .find(|cand| cand.name == effective_general)
            .and_then(|cand| cand.parameter_count_b),
    );
    let mut entries = Vec::new();
    entries.push((
        ChoiceOptionWire {
            value: "general".to_string(),
            description: Some(format!(
                "General-purpose model '{effective_general}'{general_scale}: software engineering, coding, debugging APIs, multi-step statutory application and consumer-law hypotheticals, general reasoning, and any task outside or excluded by a specialist"
            )),
        },
        None,
    ));

    let mut idx = 0usize;
    'outer: for spec_model in specialists {
        for specialty in &spec_model.specialties {
            if idx >= MAX_SPECIALIST_DECISION_CHOICES {
                tracing::debug!(
                    limit = MAX_SPECIALIST_DECISION_CHOICES,
                    "specialist routing: capping decision choices to fit /v1/decisions 26-choice limit"
                );
                break 'outer;
            }
            let value = format!("spec_{idx}");
            idx += 1;
            let description = describe_specialist_candidate(
                spec_model.name,
                spec_model.parameter_count_b,
                std::slice::from_ref(specialty),
            );
            entries.push((
                ChoiceOptionWire {
                    value,
                    description: Some(description),
                },
                Some((spec_model.name.to_string(), specialty.clone())),
            ));
        }
    }
    entries
}

fn keep_general_route(model: String) -> SpecialistPreRoute {
    SpecialistPreRoute {
        selected_model: model.clone(),
        general_model: model,
        selected_specialty: None,
    }
}

/// Decide whether an automatic request should stay on `general_model` or route
/// to one of the ready domain specialists in `available`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn select_specialist_or_general(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    request: &BufferedHttpRequest,
    descriptors: &[ServedModelDescriptor],
    available: &[RoutingCandidate<'_>],
    general_model: &str,
    needs_tools: bool,
    has_media: bool,
) -> SpecialistPreRoute {
    if needs_tools || has_media || !super::automatic::is_chat_shaped_path(&request.path) {
        return keep_general_route(general_model.to_string());
    }
    let Ok((forced_target, excluded)) = parse_mesh_routing_headers(request) else {
        return keep_general_route(general_model.to_string());
    };
    let filter = RoutingHeaderFilter {
        forced_target,
        excluded: &excluded,
    };

    let effective_general =
        resolve_servable_baseline(node, targets, request, available, general_model, filter).await;
    let specialists = collect_servable_specialists(
        node,
        targets,
        request,
        available,
        &effective_general,
        filter,
    )
    .await;
    if specialists.is_empty() {
        return keep_general_route(effective_general);
    }

    let Some(prompt_input) = request.body_json.as_ref().and_then(extract_decision_prompt) else {
        return keep_general_route(effective_general);
    };
    let Some(decision_endpoint) = find_decision_endpoint(node, targets, descriptors, request).await
    else {
        return keep_general_route(effective_general);
    };

    evaluate_specialist_decision(
        node,
        &decision_endpoint,
        &prompt_input,
        available,
        effective_general,
        &specialists,
    )
    .await
}

async fn evaluate_specialist_decision(
    node: &mesh::Node,
    decision_endpoint: &DecisionEndpoint,
    prompt_input: &str,
    available: &[RoutingCandidate<'_>],
    effective_general: String,
    specialists: &[ServableSpecialistOption<'_>],
) -> SpecialistPreRoute {
    let indexed_choices = build_routing_choices(available, &effective_general, specialists);
    let wire_choices = indexed_choices
        .iter()
        .map(|(wire, _)| ChoiceOptionWire {
            value: wire.value.clone(),
            description: wire.description.clone(),
        })
        .collect();

    match query_decision_choice(
        node,
        decision_endpoint,
        prompt_input,
        "route",
        ROUTE_INSTRUCTIONS,
        wire_choices,
    )
    .await
    {
        Ok(verdict) => apply_specialist_verdict(
            &decision_endpoint.model,
            &verdict.choice,
            indexed_choices,
            effective_general,
        ),
        Err(err) => {
            tracing::debug!("specialist routing: /v1/decisions failed, keeping generalist: {err}");
            keep_general_route(effective_general)
        }
    }
}

fn apply_specialist_verdict(
    decision_model: &str,
    chosen_value: &str,
    indexed_choices: Vec<(ChoiceOptionWire, Option<(String, ModelSpecialty)>)>,
    effective_general: String,
) -> SpecialistPreRoute {
    let matched = indexed_choices
        .into_iter()
        .find(|(wire, _)| wire.value == chosen_value)
        .and_then(|(_, target)| target);
    if let Some((chosen_name, chosen_specialty)) = matched {
        tracing::info!(
            decision_model,
            specialist = %chosen_name,
            domain = %chosen_specialty.domain,
            scope = ?chosen_specialty.scope,
            general = %effective_general,
            "specialist routing: /v1/decisions selected domain specialist"
        );
        return SpecialistPreRoute {
            selected_model: chosen_name,
            general_model: effective_general,
            selected_specialty: Some(chosen_specialty),
        };
    }
    tracing::debug!(
        decision_model,
        general = %effective_general,
        "specialist routing: /v1/decisions kept generalist"
    );
    keep_general_route(effective_general)
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn describe_specialist_candidate_formats_scale_domain_scope_and_description() {
        let specs = vec![ModelSpecialty {
            domain: "legal".into(),
            scope: Some("au".into()),
            description: Some("Closed-book Australian case-law recall".into()),
        }];
        let desc = describe_specialist_candidate("saul-instruct-v1", Some(7.24), &specs);
        assert_eq!(
            desc,
            "Model 'saul-instruct-v1' (~7.2B): legal specialist (scope: au) — Closed-book Australian case-law recall"
        );

        let desc_large = describe_specialist_candidate(
            "medgemma-2-26b",
            Some(25.2),
            &[ModelSpecialty {
                domain: "medical".into(),
                scope: Some("clinical".into()),
                description: None,
            }],
        );
        assert_eq!(
            desc_large,
            "Model 'medgemma-2-26b' (~25B): medical specialist (scope: clinical)"
        );
    }

    #[test]
    fn extract_decision_prompt_skips_tool_turns_and_captures_latest_user_turn() {
        let chat = json!({
            "messages": [
                {"role": "system", "content": "Be accurate."},
                {"role": "user", "content": "Calculate urine output in mL/kg/hr."},
                {"role": "assistant", "content": "0.5 mL/kg/hr"},
                {"role": "user", "content": "Now write a Rust unit test for that parser."}
            ]
        });
        assert_eq!(
            extract_decision_prompt(&chat).as_deref(),
            Some(
                "System context: Be accurate.\n\nCurrent user turn: Now write a Rust unit test for that parser."
            )
        );

        let with_tool = json!({
            "messages": [
                {"role": "user", "content": "Run tool"},
                {"role": "tool", "content": "result"}
            ]
        });
        assert!(extract_decision_prompt(&with_tool).is_none());
    }

    #[tokio::test]
    async fn failed_decision_target_enters_cooldown() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .expect("node");
        let target = InferenceTarget::Local(65_530);
        assert!(!is_decision_target_cooling(node.id(), &target));
        record_decision_target_failure(node.id(), &target);
        assert!(is_decision_target_cooling(node.id(), &target));
        node.endpoint.close().await;
    }

    #[test]
    fn build_routing_choices_caps_at_skippy_26_choice_limit() {
        let available = vec![RoutingCandidate {
            name: "general-32b",
            caps: crate::models::ModelCapabilities::default(),
            replicas: 1,
            capacity: 1.0,
            parameter_count_b: Some(32.0),
            specialties: Vec::new(),
        }];

        let make_specialists = |count: usize| -> Vec<ServableSpecialistOption<'static>> {
            vec![ServableSpecialistOption {
                name: "multi-spec",
                parameter_count_b: Some(7.0),
                specialties: (0..count)
                    .map(|idx| ModelSpecialty {
                        domain: format!("domain_{idx}"),
                        scope: Some("test".into()),
                        description: None,
                    })
                    .collect(),
            }]
        };

        // 25 specialties + 1 general = 26 choices (exact Skippy limit).
        let specs_25 = make_specialists(25);
        let choices_25 = build_routing_choices(&available, "general-32b", &specs_25);
        assert_eq!(choices_25.len(), MAX_DECISION_CHOICES);
        assert_eq!(choices_25[0].0.value, "general");
        assert_eq!(choices_25[25].0.value, "spec_24");

        // 26 specialties would exceed 26 with general; capped at 25 specialists + general = 26.
        let specs_26 = make_specialists(26);
        let choices_26 = build_routing_choices(&available, "general-32b", &specs_26);
        assert_eq!(choices_26.len(), MAX_DECISION_CHOICES);
        assert_eq!(choices_26[0].0.value, "general");
        assert_eq!(choices_26[25].0.value, "spec_24");
    }
}
