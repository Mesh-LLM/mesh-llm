//! Generation-3 lifecycle service contract. Transport remains InvokeService.
use crate::{ManifestEntry, proto};
use anyhow::{Result, bail};
pub use mesh_llm_plugin_config::openai_exchange::{
    OpenAiExchangeFailurePolicy, OpenAiExchangeGrant,
};
use serde::{Deserialize, Serialize};

pub const OPENAI_EXCHANGE_CONTRACT_VERSION: u32 = 1;
pub const OPENAI_EXCHANGE_CAPABILITY: &str = "openai_exchange.v1";

/// Construct a metadata-only observer declaration. Body and admission require opt-in.
pub fn openai_exchange_hook(handler: impl Into<String>) -> proto::OpenAiExchangeHookManifest {
    proto::OpenAiExchangeHookManifest {
        contract_version: OPENAI_EXCHANGE_CONTRACT_VERSION,
        handler: handler.into(),
        endpoints: vec![
            "chat_completions".into(),
            "completions".into(),
            "responses".into(),
        ],
        phases: vec![
            "request_received".into(),
            "backend_selected".into(),
            "exchange_finished".into(),
        ],
        metadata: true,
        deadline_ms: 250,
        max_body_bytes: 1024 * 1024,
        max_queue_bytes: 4 * 1024 * 1024,
        max_in_flight: 32,
        ..Default::default()
    }
}

impl From<proto::OpenAiExchangeHookManifest> for ManifestEntry {
    fn from(value: proto::OpenAiExchangeHookManifest) -> Self {
        Self::OpenAiExchangeHook(value)
    }
}

/// Grants are clipped to declarations; required declarations must be fully authorized.
/// Unsupported required versions fail startup rather than silently losing admission.
pub fn negotiate_openai_exchange(
    declaration: Option<&proto::OpenAiExchangeHookManifest>,
    grant: Option<&OpenAiExchangeGrant>,
) -> Result<Option<OpenAiExchangeGrant>> {
    let Some(request) = declaration else {
        return Ok(None);
    };
    if request.contract_version != OPENAI_EXCHANGE_CONTRACT_VERSION {
        if request.required {
            bail!(
                "unsupported required OpenAI lifecycle contract {}",
                request.contract_version
            );
        }
        return Ok(None);
    }
    validate_openai_exchange_manifest(request)?;
    let Some(grant) = grant else {
        if request.required {
            bail!("required OpenAI lifecycle contract has no operator grant");
        }
        return Ok(None);
    };
    grant.validate().map_err(anyhow::Error::msg)?;
    let mut effective = grant.clone();
    effective
        .endpoints
        .retain(|v| request.endpoints.contains(v));
    effective.phases.retain(|v| request.phases.contains(v));
    effective
        .headers
        .retain(|v| request.headers.iter().any(|h| h.eq_ignore_ascii_case(v)));
    effective
        .signing_scopes
        .retain(|v| request.signing_scopes.contains(v));
    effective.request_body &= request.request_body;
    effective.effective_request_body &= request.effective_request_body;
    effective.response_body &= request.response_body;
    effective.admission &= request.admission;
    effective.metadata &= request.metadata;
    effective.read_identity_bundle &= request.read_identity_bundle;
    effective.delegate_signing_key &= request.delegate_signing_key;
    effective.deadline_ms = grant.deadline_ms.min(request.deadline_ms);
    effective.max_body_bytes = grant.max_body_bytes.min(request.max_body_bytes);
    effective.max_queue_bytes = grant.max_queue_bytes.min(request.max_queue_bytes);
    effective.max_in_flight = grant.max_in_flight.min(request.max_in_flight);
    effective.max_delegation_ttl_secs = grant
        .max_delegation_ttl_secs
        .min(request.max_delegation_ttl_secs);
    if request.required && !fully_granted(request, &effective) {
        bail!("required OpenAI lifecycle permissions are not granted");
    }
    if effective.endpoints.is_empty() || effective.phases.is_empty() {
        return Ok(None);
    }
    Ok(Some(effective))
}

fn fully_granted(r: &proto::OpenAiExchangeHookManifest, g: &OpenAiExchangeGrant) -> bool {
    r.endpoints.iter().all(|v| g.endpoints.contains(v))
        && r.phases.iter().all(|v| g.phases.contains(v))
        && r.headers
            .iter()
            .all(|v| g.headers.iter().any(|h| h.eq_ignore_ascii_case(v)))
        && r.signing_scopes
            .iter()
            .all(|v| g.signing_scopes.contains(v))
        && (!r.request_body || g.request_body)
        && (!r.effective_request_body || g.effective_request_body)
        && (!r.response_body || g.response_body)
        && (!r.admission || g.admission)
        && (!r.metadata || g.metadata)
        && (!r.read_identity_bundle || g.read_identity_bundle)
        && (!r.delegate_signing_key || g.delegate_signing_key)
}

pub fn validate_openai_exchange_manifest(r: &proto::OpenAiExchangeHookManifest) -> Result<()> {
    if r.handler.is_empty() || r.handler.len() > 128 {
        bail!("lifecycle handler must be a nonempty service name of at most 128 bytes");
    }
    let permissions = OpenAiExchangeGrant {
        endpoints: r.endpoints.clone(),
        phases: r.phases.clone(),
        request_body: r.request_body,
        effective_request_body: r.effective_request_body,
        response_body: r.response_body,
        headers: r.headers.clone(),
        admission: r.admission,
        metadata: r.metadata,
        read_identity_bundle: r.read_identity_bundle,
        delegate_signing_key: r.delegate_signing_key,
        signing_scopes: r.signing_scopes.clone(),
        max_delegation_ttl_secs: r.max_delegation_ttl_secs,
        deadline_ms: r.deadline_ms,
        max_body_bytes: r.max_body_bytes,
        max_queue_bytes: r.max_queue_bytes,
        max_in_flight: r.max_in_flight,
        failure_policy: OpenAiExchangeFailurePolicy::BestEffort,
    };
    permissions.validate().map_err(anyhow::Error::msg)
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiAdmissionDecision {
    #[default]
    Abstain,
    Allow,
    Deny,
}

/// A response is read-only. No request or response replacement fields exist.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OpenAiExchangeDecision {
    pub decision: OpenAiAdmissionDecision,
    /// HTTP status the host answers a `deny` with. Only `402` (the caller can
    /// satisfy this plugin's gate — pay, present credit — and retry) and `403`
    /// (never) are accepted; absent means `403`. Rejected on any other
    /// decision. `response_headers` carry the gate's terms either way; the
    /// host never reads them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default)]
    pub annotations: Vec<(String, String)>,
    #[serde(default)]
    pub response_headers: Vec<(String, String)>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_grant_defaults_to_best_effort_and_preserves_required_policy() {
        let mut wire = serde_json::json!({
            "endpoints": ["responses"], "phases": ["exchange_finished"],
            "deadline_ms": 100, "max_body_bytes": 4096,
            "max_queue_bytes": 8192, "max_in_flight": 2
        });
        let grant: OpenAiExchangeGrant = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(
            grant.failure_policy,
            OpenAiExchangeFailurePolicy::BestEffort
        );
        assert!(grant.validate().is_ok());

        wire["failure_policy"] = serde_json::json!("required");
        let grant: OpenAiExchangeGrant = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(grant.failure_policy, OpenAiExchangeFailurePolicy::Required);
        assert_eq!(
            serde_json::to_value(grant).unwrap()["failure_policy"],
            "required"
        );
        wire["read_credentials"] = serde_json::json!(true);
        assert!(serde_json::from_value::<OpenAiExchangeGrant>(wire).is_err());
    }

    fn grant() -> OpenAiExchangeGrant {
        let r = openai_exchange_hook("observe");
        OpenAiExchangeGrant {
            endpoints: r.endpoints,
            phases: r.phases,
            deadline_ms: 100,
            max_body_bytes: 4096,
            max_queue_bytes: 8192,
            max_in_flight: 2,
            metadata: true,
            ..Default::default()
        }
    }
    #[test]
    fn ordinary_installation_grants_nothing() {
        assert!(
            negotiate_openai_exchange(Some(&openai_exchange_hook("observe")), None)
                .unwrap()
                .is_none()
        );
        assert!(
            negotiate_openai_exchange(None, Some(&grant()))
                .unwrap()
                .is_none()
        );
    }
    #[test]
    fn required_admission_requires_operator_permission() {
        let mut r = openai_exchange_hook("observe");
        r.required = true;
        r.admission = true;
        assert!(negotiate_openai_exchange(Some(&r), Some(&grant())).is_err());
        let mut g = grant();
        g.admission = true;
        assert!(
            negotiate_openai_exchange(Some(&r), Some(&g))
                .unwrap()
                .unwrap()
                .admission
        );
    }
    #[test]
    fn optional_permissions_are_intersected_and_bounded() {
        let mut r = openai_exchange_hook("observe");
        r.request_body = true;
        let g = negotiate_openai_exchange(Some(&r), Some(&grant()))
            .unwrap()
            .unwrap();
        assert!(!g.request_body);
        assert_eq!(g.deadline_ms, 100);
        assert_eq!(g.max_body_bytes, 4096);
    }
    #[test]
    fn unsupported_required_contract_fails_clearly() {
        let mut r = openai_exchange_hook("observe");
        r.contract_version = 99;
        assert!(
            negotiate_openai_exchange(Some(&r), Some(&grant()))
                .unwrap()
                .is_none()
        );
        r.required = true;
        assert!(negotiate_openai_exchange(Some(&r), Some(&grant())).is_err());
    }
    #[test]
    fn observer_cannot_return_replacement_bytes() {
        assert!(
            serde_json::from_str::<OpenAiExchangeDecision>(
                r#"{"decision":"allow","body":"changed"}"#
            )
            .is_err()
        );
    }
}

pub type OpenAiExchangeFuture<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = crate::PluginResult<OpenAiExchangeDecision>> + Send + 'a>,
>;
pub type OpenAiExchangeHandler = std::sync::Arc<
    dyn for<'a, 'ctx> Fn(
            String,
            serde_json::Value,
            &'a mut crate::PluginContext<'ctx>,
        ) -> OpenAiExchangeFuture<'a>
        + Send
        + Sync,
>;

/// The host's receipt audit status for an authenticated remote inference attempt.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptAuditStatus {
    Pending,
    Passed,
    Failed,
    /// The receipt is the peer's and bound to this request, and the host's
    /// draw did not pick the turn for an audit. The peer cannot predict or
    /// influence the draw.
    NotDrawn,
    /// The receipt is the peer's, bound to this request and names the model
    /// asked for; the draw picked the turn, and the host could not complete
    /// its audit for a reason that is not in the receipt.
    NotAudited,
    #[serde(other)]
    Unverified,
}

/// Evidence publication is independent from inference success. Wire commitments
/// cover HTTP entity bytes, including emitted SSE framing, before final emission.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct OpenAiExchangeEvent {
    pub exchange_id: String,
    /// The client-facing request id, kept separate from the node-internal
    /// `exchange_id`. Absent from hosts that do not send it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// On `exchange_finished`: the `exchange_id` of the dispatch that served,
    /// which differs from `exchange_id` after a model re-pick. The host sends
    /// `null` when no dispatch served the exchange (it neither completed nor
    /// began a 2xx response); this view reads that as `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_exchange_id: Option<String>,
    /// On `exchange_finished`: the `attempt` of the `backend_selected` dispatch
    /// that served (`null`/`None` when none did).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_attempt: Option<u64>,
    /// On `exchange_finished`: the `target_peer_id` of the dispatch that served
    /// (`None` for a local or URL backend, or when none served).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_target_peer_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
    pub phase: String,
    pub endpoint: String,
    pub observation_point: String,
    pub method: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub headers: std::collections::BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<serde_json::Value>,
    /// Legacy control-envelope bytes. Current hosts send exact bytes only on side streams.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_wire_digest: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_request_wire_digest: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_wire_commitment: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_outcome: Option<String>,
    /// `pending` on a selected attempt requiring an audit, followed by the
    /// local verdict on `exchange_finished`. Only `passed` confirms an audit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_audit: Option<ReceiptAuditStatus>,
    /// Host-minted id shared only by this selected attempt and its verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_audit_attempt_id: Option<String>,
    /// Lowercase hex SHA-256 of the signed receipt JSON bytes as received from
    /// the peer, when a receipt was carried on the judged attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_digest: Option<String>,
    /// Wire version stated by the receipt the host judged (e.g. `7`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_version: Option<u32>,
    /// On `failed`, lowercase hex SHA-256 of the evidence JSON file kept beside
    /// `peer_blocks_receipts.json`, when the host kept evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_evidence_digest: Option<String>,
    /// On `not_audited` and `unverified`, the host's code for why there was
    /// no audit, one per "No audit" reason in `docs/RECEIPTS.md`. Absent when
    /// no verdict named one. A string, so a newer host can add codes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_no_audit_reason: Option<String>,
    /// On `failed`, what this node did to the peer: `strike`, `blocked` or
    /// `not_blocked`. This node's own local action, not a judgement of the
    /// peer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_peer_action: Option<String>,
    /// With `blocked`, when this node's block ends, in Unix milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_block_until_ms: Option<u64>,
    /// Authenticated remote endpoint for the selected inference attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_peer_id: Option<String>,
    /// Opaque channel names declared for the selected remote model. Absent
    /// when the host cannot unambiguously resolve the routed descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_model_channels: Option<Vec<String>>,
    /// Admission provenance remains available when client delivery fails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admission_denied: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_admission_failure: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_complete: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observer_evidence_complete: Option<bool>,
    /// Legacy field retained for source compatibility; v1 hosts use the booleans above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_completeness: Option<String>,
}

impl OpenAiExchangeEvent {
    /// Parse the host payload while leaving raw JSON callbacks available to authors.
    /// Unknown additive fields are ignored; missing optional evidence stays unknown.
    pub fn parse(value: &serde_json::Value) -> serde_json::Result<Self> {
        serde_json::from_value(value.clone())
    }
}

#[cfg(test)]
mod event_tests {
    use super::{OpenAiExchangeEvent, ReceiptAuditStatus};
    use serde_json::json;

    #[test]
    fn receipt_audit_is_additive_and_unknown_status_is_never_a_pass() {
        let mut payload = json!({"exchange_id":"x", "phase":"exchange_finished",
            "endpoint":"chat_completions", "observation_point":"client_egress",
            "method":"POST", "path":"/v1/chat/completions"});
        assert_eq!(
            OpenAiExchangeEvent::parse(&payload).unwrap().receipt_audit,
            None
        );
        for (status, expected) in [
            ("pending", ReceiptAuditStatus::Pending),
            ("passed", ReceiptAuditStatus::Passed),
            ("failed", ReceiptAuditStatus::Failed),
            ("not_drawn", ReceiptAuditStatus::NotDrawn),
            ("not_audited", ReceiptAuditStatus::NotAudited),
            ("unverified", ReceiptAuditStatus::Unverified),
            ("future_status", ReceiptAuditStatus::Unverified),
        ] {
            payload["receipt_audit"] = json!(status);
            assert_eq!(
                OpenAiExchangeEvent::parse(&payload).unwrap().receipt_audit,
                Some(expected)
            );
        }
        payload["receipt_audit"] = json!("failed");
        payload["receipt_digest"] = json!("aa".repeat(32));
        payload["receipt_version"] = json!(7);
        payload["receipt_evidence_digest"] = json!("bb".repeat(32));
        let parsed = OpenAiExchangeEvent::parse(&payload).unwrap();
        assert_eq!(
            parsed.receipt_digest.as_deref(),
            Some("aa".repeat(32).as_str())
        );
        assert_eq!(parsed.receipt_version, Some(7));
        assert_eq!(
            parsed.receipt_evidence_digest.as_deref(),
            Some("bb".repeat(32).as_str())
        );
    }

    #[test]
    fn parses_host_phases_and_terminal_evidence_without_losing_false() {
        for phase in ["request_received", "backend_selected", "exchange_finished"] {
            let mut payload = json!({"exchange_id":"exchange", "request_id":"request", "observation_id":"local-observation",
                "phase":phase, "endpoint":"chat_completions", "observation_point":"gateway_ingress",
                "method":"POST", "path":"/v1/chat/completions", "headers":{},
                "request_wire_digest":{"sha256":"original","byte_count":10}});
            if phase == "backend_selected" {
                payload["effective_request_wire_digest"] =
                    json!({"sha256":"prepared","byte_count":12});
            }
            if phase == "exchange_finished" {
                payload["evidence_complete"] = json!(false);
                payload["observer_evidence_complete"] = json!(true);
                payload["execution_outcome"] = json!("completed");
                payload["response_wire_commitment"] = json!({"sha256":"response","byte_count":20,
                    "incomplete":null,"side_stream_complete":true});
            }
            let event = OpenAiExchangeEvent::parse(&payload).unwrap();
            assert_eq!(event.observation_id.as_deref(), Some("local-observation"));
            assert_eq!(event.request_id.as_deref(), Some("request"));
            assert!(event.served_exchange_id.is_none());
            assert!(event.served_attempt.is_none());
            assert_eq!(
                event.evidence_complete,
                (phase == "exchange_finished").then_some(false)
            );
            assert_eq!(
                event.observer_evidence_complete,
                (phase == "exchange_finished").then_some(true)
            );
            assert!(event.evidence_completeness.is_none());
            assert_eq!(
                event.effective_request_wire_digest.is_some(),
                phase == "backend_selected"
            );
        }
    }

    #[test]
    fn the_receipt_audit_detail_is_optional_on_the_typed_event() {
        let old = serde_json::json!({
            "phase": "exchange_finished", "exchange_id": "e",
            "endpoint": "chat_completions", "method": "POST", "path": "/v1/chat/completions", "observation_point": "client_egress",
        });
        let event: OpenAiExchangeEvent = serde_json::from_value(old).unwrap();
        assert_eq!(event.receipt_no_audit_reason, None);
        assert_eq!(event.receipt_peer_action, None);
        assert_eq!(event.receipt_block_until_ms, None);
        let written = serde_json::to_value(&event).unwrap();
        for field in [
            "receipt_no_audit_reason",
            "receipt_peer_action",
            "receipt_block_until_ms",
        ] {
            assert!(written.get(field).is_none(), "{field}: {written}");
        }
        let new = serde_json::json!({
            "phase": "exchange_finished", "exchange_id": "e",
            "endpoint": "chat_completions", "method": "POST", "path": "/v1/chat/completions", "observation_point": "client_egress",
            "receipt_no_audit_reason": "workers_busy",
            "receipt_peer_action": "blocked",
            "receipt_block_until_ms": 7,
        });
        let event: OpenAiExchangeEvent = serde_json::from_value(new).unwrap();
        assert_eq!(
            event.receipt_no_audit_reason.as_deref(),
            Some("workers_busy")
        );
        assert_eq!(event.receipt_peer_action.as_deref(), Some("blocked"));
        assert_eq!(event.receipt_block_until_ms, Some(7));
    }
}
