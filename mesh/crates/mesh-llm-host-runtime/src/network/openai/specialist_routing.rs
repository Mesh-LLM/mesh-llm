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
//! Parallel dual-answer generation and order-reversed `(A, B)` / `(B, A)` judging
//! for `model: "mesh"` live in [`super::dual_answer_arbitration`], sharing the
//! same privacy, trust, and routing-header invariants implemented here.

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
use std::collections::BTreeMap;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWriteExt};

const DECISIONS_PATH: &str = "/v1/decisions";
const MAX_PROMPT_CHARS_FOR_DECISION: usize = 6_000;
pub(super) const MAX_ANSWER_CHARS_FOR_JUDGE: usize = 8_000;
const DECISION_TIMEOUT: Duration = Duration::from_secs(30);

/// Minimum specialist choice probability in `model: "mesh"` mode to trigger
/// parallel specialist execution alongside the generalist even when `"general"`
/// narrowly led the pre-routing choice.
const DUAL_ANSWER_SPECIALIST_PROBABILITY_FLOOR: f64 = 0.20;

/// What pre-routing decided for an automatic request.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpecialistPreRoute {
    /// Selected model for single-model dispatch (`general_model` or `specialist_model`).
    pub(crate) selected_model: String,
    /// Baseline generalist model selected by capability/capacity.
    pub(crate) general_model: String,
    /// Relevant domain specialist, when `model: "mesh"` should consider dual-answer
    /// execution (either chosen outright or above [`DUAL_ANSWER_SPECIALIST_PROBABILITY_FLOOR`]).
    pub(crate) dual_candidate_specialist: Option<String>,
}

#[derive(Clone, Debug)]
pub(super) struct DecisionEndpoint {
    pub(super) model: String,
    pub(super) target: InferenceTarget,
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
pub(super) struct ChoiceOptionWire {
    pub(super) value: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) description: Option<String>,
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
pub(super) struct ChoiceVerdict {
    pub(super) choice: String,
    pub(super) probabilities: BTreeMap<String, f64>,
}

/// Extract bounded plain-text conversation context from a normalized chat request
/// body so `/v1/decisions` sees the user's question (and recent turns) without
/// raw tool schemas or base64 blobs.
pub(crate) fn extract_decision_prompt(body: &Value) -> Option<String> {
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            if matches!(role, "tool" | "function") {
                return None;
            }
            if msg
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| !calls.is_empty())
            {
                return None;
            }
            let text = extract_message_content_text(msg.get("content"))?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            if role == "system" || role == "developer" {
                parts.push(format!("System context: {trimmed}"));
            } else if role == "assistant" {
                parts.push(format!("Assistant: {trimmed}"));
            } else {
                parts.push(format!("User: {trimmed}"));
            }
        }
        let joined = parts.join("\n\n");
        let joined = joined.trim();
        if joined.is_empty() {
            return None;
        }
        return Some(truncate_utf8_tail(joined, MAX_PROMPT_CHARS_FOR_DECISION));
    }

    if let Some(prompt) = body.get("prompt").and_then(Value::as_str) {
        let trimmed = prompt.trim();
        if !trimmed.is_empty() {
            return Some(truncate_utf8_tail(trimmed, MAX_PROMPT_CHARS_FOR_DECISION));
        }
    }
    None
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
    let skip = count - max_chars;
    text.chars().skip(skip).collect()
}

pub(super) fn truncate_utf8_head(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    text.chars().take(max_chars).collect()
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

/// Filter candidates by `x-mesh-target` / `x-mesh-exclude` so specialist
/// pre-routing and dual-answer execution never select a model that cannot be
/// served under the caller's routing header constraints.
async fn model_servable_under_routing_headers(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    model: &str,
    path: &str,
    trust: RequestTrust,
    forced_target: Option<iroh::EndpointId>,
    excluded: &[iroh::EndpointId],
) -> bool {
    let self_id = node.id();
    let local_allowed =
        !excluded.contains(&self_id) && forced_target.is_none_or(|pinned| pinned == self_id);

    if local_allowed && let Some(targets) = targets {
        let mut local =
            workload_routing::eligible_targets(node, model, path, &targets.candidates(model)).await;
        local.retain(|t| match t {
            InferenceTarget::Local(_) => true,
            InferenceTarget::Remote(peer_id) => {
                !excluded.contains(peer_id) && forced_target.is_none_or(|pinned| pinned == *peer_id)
            }
            InferenceTarget::None => false,
        });
        let local = request_trust::permitted(node, trust, model, path, local).await;
        if !local.is_empty() {
            return true;
        }
    }

    let mut remote_hosts: Vec<iroh::EndpointId> = node
        .hosts_for_model(model)
        .await
        .into_iter()
        .filter(|id| !excluded.contains(id))
        .filter(|id| forced_target.is_none_or(|pinned| pinned == *id))
        .collect();
    if mesh::current_private_scope().is_some() && !remote_hosts.is_empty() {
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
    let remote_hosts =
        workload_routing::eligible_remote_hosts(node, model, path, &remote_hosts).await;
    let remote_hosts = request_trust::permitted_hosts(node, trust, model, path, remote_hosts).await;
    !remote_hosts.is_empty()
}

/// Discover an eligible System One `/v1/decisions` endpoint obeying the exact
/// same privacy scope, `peer_blocks`, `x-mesh-target`, `x-mesh-exclude`, and
/// `RequestTrust` constraints as both generator models.
pub(super) async fn find_decision_endpoint(
    node: &mesh::Node,
    targets: Option<&election::ModelTargets>,
    descriptors: &[ServedModelDescriptor],
    request: &BufferedHttpRequest,
) -> Option<DecisionEndpoint> {
    let (forced_target, excluded) = parse_mesh_routing_headers(request).ok()?;
    let self_id = node.id();
    let private_scope = mesh::current_private_scope();

    // Under `RequestTrust::Receipts`, `/v1/decisions` is not a receipt-emitting
    // wire endpoint (`request_trust::covers("/v1/decisions") == false`). Never
    // send prompt or answer text to a remote peer's unreceipted `/v1/decisions`
    // surface when receipts are required; only a trusted local runtime allowed
    // by `permits_local_runtime` may run locally, otherwise skip decision calls.
    let receipts_required = request.trust.requires_receipts();

    let mut decision_models: Vec<String> = Vec::new();
    for descriptor in descriptors {
        if workload_routing::descriptor_supports_system_one(descriptor)
            && !decision_models
                .iter()
                .any(|existing| existing == &descriptor.identity.model_name)
        {
            decision_models.push(descriptor.identity.model_name.clone());
        }
    }
    if decision_models.is_empty() {
        return None;
    }

    // Prefer local System One targets first (lowest latency, stays on-box).
    let local_allowed = !excluded.contains(&self_id)
        && forced_target.is_none_or(|pinned| pinned == self_id)
        && private_scope
            .as_ref()
            .is_none_or(|scope| node.local_in_private_scope(scope));
    if local_allowed && let Some(targets) = targets {
        let scoped_targets = if private_scope.is_some() {
            node.targets_in_current_private_scope(targets.clone()).await
        } else {
            targets.clone()
        };
        for model in &decision_models {
            if node.model_unavailable_due_to_channels(model).await {
                continue;
            }
            if receipts_required
                && !request_trust::permits_local_runtime(node, request.trust, model)
            {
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
                if matches!(target, InferenceTarget::Local(_)) {
                    return Some(DecisionEndpoint {
                        model: model.clone(),
                        target,
                    });
                }
            }
        }
    }

    if receipts_required {
        return None;
    }

    // Remote System One peers within private scope, peer_blocks, and routing headers.
    for model in &decision_models {
        if node.model_unavailable_due_to_channels(model).await {
            continue;
        }
        let mut remote_hosts: Vec<iroh::EndpointId> = node
            .hosts_for_model(model)
            .await
            .into_iter()
            .filter(|id| !excluded.contains(id))
            .filter(|id| forced_target.is_none_or(|pinned| pinned == *id))
            .collect();
        if remote_hosts.is_empty() {
            continue;
        }
        if private_scope.is_some() {
            let mut found = election::ModelTargets::default();
            found.targets.insert(
                model.clone(),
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
        let remote_hosts =
            workload_routing::eligible_remote_hosts(node, model, DECISIONS_PATH, &remote_hosts)
                .await;
        let remote_hosts = request_trust::permitted_hosts(
            node,
            request.trust,
            model,
            DECISIONS_PATH,
            remote_hosts,
        )
        .await;
        if let Some(peer_id) = remote_hosts.into_iter().next() {
            return Some(DecisionEndpoint {
                model: model.clone(),
                target: InferenceTarget::Remote(peer_id),
            });
        }
    }

    None
}

/// Execute one `/v1/decisions` choice query against `endpoint`.
pub(super) async fn query_decision_choice(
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

    let (status_code, response_bytes) = tokio::time::timeout(
        DECISION_TIMEOUT,
        send_raw_decision_http(node, endpoint, &raw_request),
    )
    .await
    .context("/v1/decisions timed out")??;

    if !(200..300).contains(&status_code) {
        bail!("/v1/decisions returned HTTP {status_code}");
    }
    let parsed: DecisionsWireResponse =
        serde_json::from_slice(&response_bytes).context("parse /v1/decisions JSON response")?;
    let answer = parsed
        .answers
        .into_iter()
        .find(|ans| ans.name == question_name)
        .ok_or_else(|| anyhow!("/v1/decisions missing answer '{question_name}'"))?;
    let choice = answer
        .choice
        .ok_or_else(|| anyhow!("/v1/decisions answer missing 'choice'"))?;
    let probabilities = answer
        .probabilities
        .into_iter()
        .map(|entry| (entry.value, entry.probability))
        .collect();
    Ok(ChoiceVerdict {
        choice,
        probabilities,
    })
}

async fn send_raw_decision_http(
    node: &mesh::Node,
    endpoint: &DecisionEndpoint,
    raw_request: &[u8],
) -> Result<(u16, Vec<u8>)> {
    match endpoint.target {
        InferenceTarget::Local(port) => {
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
            let classified =
                mesh::request_tier::mark_class_for_local_server(request_bytes, private);
            let request_bytes = classified.as_deref().unwrap_or(request_bytes);

            let mut upstream = acquire_local_attempt_upstream(node, port, Some(&endpoint.model))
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
        InferenceTarget::Remote(peer_id) => {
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
        InferenceTarget::None => bail!("no target for decision endpoint"),
    }
}

pub(super) async fn read_probed_http_body<R: AsyncRead + Unpin>(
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
        idle_timeout: Duration::from_secs(30),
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
    let fallback = || SpecialistPreRoute {
        selected_model: general_model.to_string(),
        general_model: general_model.to_string(),
        dual_candidate_specialist: None,
    };

    if needs_tools || has_media {
        return fallback();
    }
    if !super::automatic::is_chat_shaped_path(&request.path) {
        return fallback();
    }
    let (forced_target, excluded) = match parse_mesh_routing_headers(request) {
        Ok(parsed) => parsed,
        Err(_) => return fallback(),
    };

    // Ensure the baseline generalist is actually servable under any routing headers.
    let mut effective_general = general_model.to_string();
    if (forced_target.is_some() || !excluded.is_empty())
        && !model_servable_under_routing_headers(
            node,
            targets,
            &effective_general,
            &request.client_path,
            request.trust,
            forced_target,
            &excluded,
        )
        .await
    {
        let mut replacement = None;
        for cand in available.iter().filter(|cand| !cand.is_specialist()) {
            if model_servable_under_routing_headers(
                node,
                targets,
                cand.name,
                &request.client_path,
                request.trust,
                forced_target,
                &excluded,
            )
            .await
            {
                replacement = Some(cand.name.to_string());
                break;
            }
        }
        if let Some(rep) = replacement {
            effective_general = rep;
        }
    }

    // Collect distinct ready specialists that can serve under the request's headers.
    let mut specialists: Vec<&RoutingCandidate<'_>> = Vec::new();
    for cand in available.iter().filter(|cand| cand.is_specialist()) {
        if cand.name == effective_general
            || specialists
                .iter()
                .any(|existing| existing.name == cand.name)
        {
            continue;
        }
        if (forced_target.is_some() || !excluded.is_empty())
            && !model_servable_under_routing_headers(
                node,
                targets,
                cand.name,
                &request.client_path,
                request.trust,
                forced_target,
                &excluded,
            )
            .await
        {
            continue;
        }
        specialists.push(cand);
    }
    if specialists.is_empty() {
        return SpecialistPreRoute {
            selected_model: effective_general.clone(),
            general_model: effective_general,
            dual_candidate_specialist: None,
        };
    }

    let Some(body) = request.body_json.as_ref() else {
        return SpecialistPreRoute {
            selected_model: effective_general.clone(),
            general_model: effective_general,
            dual_candidate_specialist: None,
        };
    };
    let Some(prompt_input) = extract_decision_prompt(body) else {
        return SpecialistPreRoute {
            selected_model: effective_general.clone(),
            general_model: effective_general,
            dual_candidate_specialist: None,
        };
    };
    let Some(decision_endpoint) = find_decision_endpoint(node, targets, descriptors, request).await
    else {
        return SpecialistPreRoute {
            selected_model: effective_general.clone(),
            general_model: effective_general,
            dual_candidate_specialist: None,
        };
    };

    let general_scale = format_scale_tag(
        available
            .iter()
            .find(|cand| cand.name == effective_general)
            .and_then(|cand| cand.parameter_count_b),
    );
    let mut choices = Vec::with_capacity(1 + specialists.len());
    choices.push(ChoiceOptionWire {
        value: "general".to_string(),
        description: Some(format!(
            "General-purpose model '{effective_general}'{general_scale}: software engineering, coding, debugging APIs, multi-step statutory application and consumer-law hypotheticals, general reasoning, and any task outside or excluded by a specialist"
        )),
    });
    for (idx, spec) in specialists.iter().enumerate() {
        choices.push(ChoiceOptionWire {
            value: format!("spec_{idx}"),
            description: Some(describe_specialist_candidate(
                spec.name,
                spec.parameter_count_b,
                &spec.specialties,
            )),
        });
    }

    let verdict = match query_decision_choice(
        node,
        &decision_endpoint,
        &prompt_input,
        "route",
        ROUTE_INSTRUCTIONS,
        choices,
    )
    .await
    {
        Ok(verdict) => verdict,
        Err(err) => {
            tracing::debug!("specialist routing: /v1/decisions failed, keeping generalist: {err}");
            return SpecialistPreRoute {
                selected_model: effective_general.clone(),
                general_model: effective_general,
                dual_candidate_specialist: None,
            };
        }
    };

    // Identify the highest-probability specialist for optional `model: "mesh"` dual-answer mode.
    let best_specialist = specialists
        .iter()
        .enumerate()
        .map(|(idx, spec)| {
            let key = format!("spec_{idx}");
            let prob = verdict.probabilities.get(&key).copied().unwrap_or(0.0);
            (idx, spec.name, prob)
        })
        .max_by(|a, b| a.2.total_cmp(&b.2));

    if let Some(rest) = verdict.choice.strip_prefix("spec_")
        && let Ok(idx) = rest.parse::<usize>()
        && let Some(chosen) = specialists.get(idx)
    {
        let chosen_name = chosen.name.to_string();
        tracing::info!(
            decision_model = %decision_endpoint.model,
            specialist = %chosen_name,
            general = %effective_general,
            "specialist routing: /v1/decisions selected domain specialist"
        );
        return SpecialistPreRoute {
            selected_model: chosen_name.clone(),
            general_model: effective_general,
            dual_candidate_specialist: Some(chosen_name),
        };
    }

    let dual_candidate_specialist = best_specialist.and_then(|(_, name, prob)| {
        (prob >= DUAL_ANSWER_SPECIALIST_PROBABILITY_FLOOR).then(|| name.to_string())
    });

    tracing::debug!(
        decision_model = %decision_endpoint.model,
        general = %effective_general,
        dual_specialist = ?dual_candidate_specialist,
        "specialist routing: /v1/decisions kept generalist"
    );
    SpecialistPreRoute {
        selected_model: effective_general.clone(),
        general_model: effective_general,
        dual_candidate_specialist,
    }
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
    fn extract_decision_prompt_skips_tool_turns_and_captures_chat_text() {
        let chat = json!({
            "messages": [
                {"role": "system", "content": "Be accurate."},
                {"role": "user", "content": "Calculate urine output in mL/kg/hr."}
            ]
        });
        assert_eq!(
            extract_decision_prompt(&chat).as_deref(),
            Some("System context: Be accurate.\n\nUser: Calculate urine output in mL/kg/hr.")
        );

        let with_tool = json!({
            "messages": [
                {"role": "user", "content": "Run tool"},
                {"role": "tool", "content": "result"}
            ]
        });
        assert!(extract_decision_prompt(&with_tool).is_none());
    }
}
