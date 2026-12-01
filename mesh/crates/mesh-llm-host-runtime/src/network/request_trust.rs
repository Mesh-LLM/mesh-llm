//! The request trust policy (`mesh/docs/design/TRUST_TIERS.md`): the tiers a
//! candidate must qualify for to serve a request. This node knows two:
//! `any`, today's routing, and `receipts`, a runtime that issues inference
//! receipts for the model (`mesh/docs/design/RECEIPTS.md`).
//!
//! The node default is `[receipts] require`; a request narrows it with
//! `x-mesh-trust: receipts`. The policy of a request is decided once, where
//! local ingress reads it off its socket ([`decide`]), and kept with the
//! request as its [`RequestTrust`]. A request nothing decided for is served
//! by nothing.
//!
//! Under `receipts` a candidate is on an allow-list checked where it is
//! about to be used ([`permits`]): this node's own runtime when all of it
//! runs here and issues receipts, or a peer whose advertisement says, right
//! then, that it serves the model on this endpoint with receipts. A peer
//! counts only while this node audits its turns, since an unchecked receipt
//! proves nothing: with `[receipts] offline` no peer qualifies, and none
//! does for a model name this node cannot tie to a Hugging Face file (a
//! `local-gguf/sha256-…` id, an alias), which no audit of the turn could
//! check the receipt against. Receipts cover chat completions, so the
//! policy refuses every other inference endpoint ([`covers`]). A request no
//! candidate may serve fails closed with `trust_policy_unsatisfied`.

use std::collections::HashMap;

use iroh::EndpointId;
use mesh_llm_config::ReceiptsConfig;

use crate::inference::election::InferenceTarget;
use crate::mesh;
use crate::network::openai::request_parse::header_values_from_raw;
use crate::network::openai::workload_routing::descriptor_serves_request;

/// The request header that narrows the node's trust policy.
pub(crate) const MESH_TRUST_HEADER: &str = "x-mesh-trust";
/// The error code of a request no candidate can serve under its policy.
pub(crate) const UNSATISFIED_CODE: &str = "trust_policy_unsatisfied";
/// The endpoint receipts cover.
const CHAT_PATH: &str = "/v1/chat/completions";
/// Where a client opens the receipt of a turn it audits. They reach only a
/// runtime that issues receipts, so the policy lets them through.
pub(crate) const RECEIPT_PATHS: [&str; 2] = ["/v1/receipts/open", "/v1/receipts/rows"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Any,
    Receipts,
}

impl Tier {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "any" => Ok(Self::Any),
            "receipts" => Ok(Self::Receipts),
            "trusted" | "measured" | "tee" => {
                Err(format!("trust tier '{name}' is not available on this node"))
            }
            _ => Err(format!("unknown trust tier '{name}'")),
        }
    }
}

/// The tiers `x-mesh-trust` names, `None` without the header. Each value is
/// a comma-separated list; an empty or unknown entry rejects the request.
fn parse_tiers(values: &[String]) -> Result<Option<Vec<Tier>>, String> {
    if values.is_empty() {
        return Ok(None);
    }
    let mut tiers = Vec::new();
    for part in values.iter().flat_map(|value| value.split(',')) {
        let name = part.trim().to_ascii_lowercase();
        if name.is_empty() {
            return Err(format!("{MESH_TRUST_HEADER} contains an empty entry"));
        }
        tiers.push(Tier::parse(&name)?);
    }
    Ok(Some(tiers))
}

/// Whether a request must be served with receipts: the node default unless
/// the header narrows it. A header that names no tier the node allows is an
/// error, never a weaker policy.
fn receipts_required(header: Option<&[Tier]>, node_requires: bool) -> Result<bool, String> {
    let Some(tiers) = header else {
        return Ok(node_requires);
    };
    let allowed = |tier: &&Tier| !node_requires || **tier == Tier::Receipts;
    let allowed: Vec<_> = tiers.iter().filter(allowed).collect();
    if allowed.is_empty() {
        return Err(format!(
            "{MESH_TRUST_HEADER} names no tier this node allows: it requires receipts"
        ));
    }
    Ok(!allowed.contains(&&Tier::Any))
}

/// The trust policy one request runs under.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RequestTrust {
    /// No ingress has decided the policy. Nothing serves such a request: a
    /// path that reads requests without deciding fails closed.
    #[default]
    Undecided,
    /// Any candidate may serve the request. `audit`: this node audits the
    /// receipted turns its peers serve for it.
    Any { audit: bool },
    /// Only a runtime that issues receipts may serve the request. `audit`
    /// is off when the node never audits (`[receipts] offline`), and then
    /// no peer qualifies.
    Receipts { audit: bool },
}

impl RequestTrust {
    /// No policy and no audit: a request a peer assigned to this node,
    /// which is executed here and never routed, so its policy was the
    /// sender's to apply.
    pub(crate) const UNRESTRICTED: Self = Self::Any { audit: false };

    /// Whether only a runtime that issues receipts may serve the request.
    pub(crate) fn requires_receipts(self) -> bool {
        !matches!(self, Self::Any { .. })
    }

    /// Whether this node audits the receipted turns its peers serve for
    /// the request.
    pub(crate) fn audits_peers(self) -> bool {
        matches!(
            self,
            Self::Any { audit: true } | Self::Receipts { audit: true }
        )
    }

    /// Why nothing may serve a request for `model` under this policy.
    pub(crate) fn unsatisfied(self, model: &str) -> Unsatisfied {
        Unsatisfied::NoCandidate(match self {
            Self::Undecided => {
                "the request reached routing without a trust policy decision, so nothing may serve it"
                    .to_owned()
            }
            Self::Receipts { audit: false } => format!(
                "this node does not serve model '{model}' with receipts, and no peer can satisfy the request's trust policy: this node audits no peer's receipts, so none can be checked: receipt audits are turned off ([receipts] offline = true), or no native runtime is loaded to run them (a client loads it at startup when [receipts] audit or require is set)"
            ),
            Self::Receipts { audit: true }
                if !crate::network::receipt_audit::ties_model_name(model) =>
            {
                format!(
                    "no candidate serves model '{model}' with receipts this node can audit, which the request's trust policy requires: this node cannot tie that name to a file of a Hugging Face repository, so it could not audit a peer's receipts for it; name the model as owner/repo:quant or owner/repo@commit/file.gguf"
                )
            }
            Self::Any { .. } | Self::Receipts { audit: true } => format!(
                "no candidate serves model '{model}' with receipts, which the request's trust policy requires"
            ),
        })
    }

    /// Why a route that cannot prove the `receipts` tier (`what`: a plugin
    /// endpoint, a virtual model, a pipeline) refuses the request.
    pub(crate) fn unprovable(what: &str) -> Unsatisfied {
        Unsatisfied::NoCandidate(format!(
            "the request's trust policy requires receipts, which {what} cannot provide"
        ))
    }
}

/// Why a request cannot run under its policy.
#[derive(Debug)]
pub(crate) enum Unsatisfied {
    /// The header is malformed or names nothing the node allows: 400.
    Invalid(String),
    /// No candidate qualifies: 409 with [`UNSATISFIED_CODE`].
    NoCandidate(String),
}

const RECEIPT_CLIENT_KEY_HEADER: &str = "x-receipt-client-key";

/// Validates any client-supplied `x-receipt-client-key` header and enforces
/// that local clients cannot bypass host receipt auditing when the operator
/// requires receipts (`[receipts] require = true`).
fn validate_client_receipt_key(receipts: &ReceiptsConfig, raw: &[u8]) -> Result<(), String> {
    let values = header_values_from_raw(raw, RECEIPT_CLIENT_KEY_HEADER)
        .map_err(|error| error.describe(RECEIPT_CLIENT_KEY_HEADER))?;
    if values.is_empty() {
        return Ok(());
    }
    if values.len() > 1 {
        return Err(format!("{RECEIPT_CLIENT_KEY_HEADER} must not be repeated"));
    }
    let key = values[0].trim();
    if key.len() != 64 || !key.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!(
            "{RECEIPT_CLIENT_KEY_HEADER} must be a 64-character hex VRF public key"
        ));
    }
    if receipts.require {
        return Err(format!(
            "{RECEIPT_CLIENT_KEY_HEADER} is not allowed when [receipts] require = true"
        ));
    }
    Ok(())
}

/// The policy of the request `raw` under the node's `[receipts]` settings.
/// A head that cannot be read is an error, never "no header".
fn decide_with(receipts: &ReceiptsConfig, raw: &[u8]) -> Result<RequestTrust, String> {
    validate_client_receipt_key(receipts, raw)?;
    let values = header_values_from_raw(raw, MESH_TRUST_HEADER)
        .map_err(|error| error.describe(MESH_TRUST_HEADER))?;
    let required = receipts_required(parse_tiers(&values)?.as_deref(), receipts.require)?;
    Ok(if required {
        RequestTrust::Receipts {
            audit: !receipts.offline,
        }
    } else {
        RequestTrust::Any {
            audit: receipts.audit && !receipts.offline,
        }
    })
}

/// Decides the policy of the request `raw` a local client sent: one read of
/// the node's settings and one parse of the head, for the whole request.
///
/// A node that cannot run an audit now (no native runtime loaded: a
/// `client` started without `[receipts] audit` or `require`) audits no
/// peer, so under `receipts` no peer qualifies and the request fails
/// closed, rather than reaching a peer whose turn would go unaudited.
pub(crate) async fn decide(node: &mesh::Node, raw: &[u8]) -> Result<RequestTrust, Unsatisfied> {
    let receipts = node.config_state.lock().await.config().receipts.clone();
    let trust = decide_with(&receipts, raw).map_err(Unsatisfied::Invalid)?;
    Ok(with_auditor(trust, node.receipt_audits.auditor_ready()))
}

/// `trust` on a node whose auditor is `ready` or not.
fn with_auditor(trust: RequestTrust, ready: bool) -> RequestTrust {
    match trust {
        RequestTrust::Receipts { audit: true } if !ready => RequestTrust::Receipts { audit: false },
        trust => trust,
    }
}

/// Whether the `receipts` tier covers the endpoint at `path`.
pub(crate) fn covers(path: &str) -> bool {
    let path = path.split('?').next().unwrap_or(path);
    path == CHAT_PATH || RECEIPT_PATHS.contains(&path)
}

/// Why a request under the `receipts` tier is refused on an endpoint the
/// tier does not cover.
pub(crate) fn uncovered() -> Unsatisfied {
    Unsatisfied::NoCandidate(format!("the receipts trust policy covers {CHAT_PATH} only"))
}

/// Whether `peer` advertises, as its gossip stands now, that it serves
/// `model` on the endpoint at `path` with receipts. One descriptor has to
/// say all of it: a peer that issues receipts for an embedding model does
/// not qualify for chat under the same name.
fn peer_serves_with_receipts(peer: &mesh::PeerInfo, model: &str, path: &str) -> bool {
    peer.served_model_descriptors
        .iter()
        .any(|descriptor| descriptor.receipts && descriptor_serves_request(descriptor, model, path))
}

/// Whether `host` advertises, as its gossip stands now, that it serves
/// `model` for chat completions with receipts. The audit reads it before a
/// request is sent, so a peer cannot take its word back with the answer.
pub(crate) async fn peer_advertises_receipts(
    node: &mesh::Node,
    host: &EndpointId,
    model: &str,
) -> bool {
    let state = node.state.lock().await;
    state
        .peers
        .get(host)
        .is_some_and(|peer| peer_serves_with_receipts(peer, model, CHAT_PATH))
}

/// Whether `target` may serve under `trust` as the peers' advertisements
/// stand now. A peer that `unaudited` names is one whose turn this node
/// could not audit, and does not qualify: it advertises receipts this
/// node could not audit, for a reason in a receipt, within the last day
/// (`receipt_audit::Audits::demoted`), or the request names its model by
/// a name this node cannot tie to a Hugging Face file
/// (`receipt_audit::ties_model_name`).
fn permits_now(
    trust: RequestTrust,
    local_issues_receipts: bool,
    peers: &HashMap<EndpointId, mesh::PeerInfo>,
    unaudited: &dyn Fn(&EndpointId) -> bool,
    model: &str,
    path: &str,
    target: &InferenceTarget,
) -> bool {
    match (trust, target) {
        (RequestTrust::Any { .. }, _) => true,
        (RequestTrust::Undecided, _) | (_, InferenceTarget::None) => false,
        (RequestTrust::Receipts { .. }, InferenceTarget::Local(_)) => local_issues_receipts,
        (RequestTrust::Receipts { audit }, InferenceTarget::Remote(peer)) => {
            audit
                && !unaudited(peer)
                && peers
                    .get(peer)
                    .is_some_and(|peer| peer_serves_with_receipts(peer, model, path))
        }
    }
}

/// The candidates of `candidates` that may serve a request for `model` on
/// `path` under `trust`, as their advertisements stand now. Every pool a
/// request is routed from goes through this, the fallbacks included.
pub(crate) async fn permitted(
    node: &mesh::Node,
    trust: RequestTrust,
    model: &str,
    path: &str,
    candidates: Vec<InferenceTarget>,
) -> Vec<InferenceTarget> {
    if !trust.requires_receipts() {
        return candidates;
    }
    let local = node.issues_receipts(model);
    let state = node.state.lock().await;
    let now = crate::network::peer_blocks::now_ms();
    let ties = crate::network::receipt_audit::ties_model_name(model);
    let unaudited = |peer: &EndpointId| !ties || node.receipt_audits.demoted(peer, now);
    candidates
        .into_iter()
        .filter(|target| permits_now(trust, local, &state.peers, &unaudited, model, path, target))
        .collect()
}

/// Whether `target` may serve a request for `model` on `path` under
/// `trust`, as its advertisement stands now. Asked again before every
/// attempt, so a retry or a failover never reaches a candidate that stopped
/// qualifying, or one a pool picked up after the policy was first applied.
pub(crate) async fn permits(
    node: &mesh::Node,
    trust: RequestTrust,
    model: &str,
    path: &str,
    target: &InferenceTarget,
) -> bool {
    if !trust.requires_receipts() {
        return true;
    }
    let local = node.issues_receipts(model);
    let state = node.state.lock().await;
    let now = crate::network::peer_blocks::now_ms();
    let ties = crate::network::receipt_audit::ties_model_name(model);
    let unaudited = |peer: &EndpointId| !ties || node.receipt_audits.demoted(peer, now);
    permits_now(trust, local, &state.peers, &unaudited, model, path, target)
}

/// Whether this node's own runtime for `model` may serve a request under
/// `trust`, whichever port it listens on: asked of a model that is still
/// starting here and has no candidate to ask about yet.
pub(crate) fn permits_local_runtime(node: &mesh::Node, trust: RequestTrust, model: &str) -> bool {
    !trust.requires_receipts() || node.issues_receipts(model)
}

/// The peers of `hosts` that may serve a request for `model` on `path`
/// under `trust`.
pub(crate) async fn permitted_hosts(
    node: &mesh::Node,
    trust: RequestTrust,
    model: &str,
    path: &str,
    hosts: Vec<EndpointId>,
) -> Vec<EndpointId> {
    let candidates = hosts.into_iter().map(InferenceTarget::Remote).collect();
    permitted(node, trust, model, path, candidates)
        .await
        .into_iter()
        .filter_map(|target| match target {
            InferenceTarget::Remote(peer) => Some(peer),
            InferenceTarget::Local(_) | InferenceTarget::None => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(raw: &[&str]) -> Vec<String> {
        raw.iter().map(|value| value.to_string()).collect()
    }

    fn policy(header: &[&str], node_requires: bool) -> Result<bool, String> {
        receipts_required(parse_tiers(&values(header))?.as_deref(), node_requires)
    }

    fn chat(header: &str) -> Vec<u8> {
        format!("POST /v1/chat/completions HTTP/1.1\r\n{header}Content-Length: 2\r\n\r\n{{}}")
            .into_bytes()
    }

    #[test]
    fn the_header_narrows_the_node_default() {
        assert_eq!(policy(&[], false), Ok(false));
        assert_eq!(policy(&[], true), Ok(true));
        assert_eq!(policy(&["receipts"], false), Ok(true));
        assert_eq!(policy(&["any"], false), Ok(false));
        assert_eq!(policy(&["Receipts, any"], false), Ok(false));
        assert_eq!(policy(&["receipts"], true), Ok(true));
        assert_eq!(policy(&["any", "receipts"], true), Ok(true));
    }

    #[test]
    fn a_header_cannot_weaken_the_node_default() {
        assert!(policy(&["any"], true).is_err());
    }

    #[test]
    fn unknown_empty_and_unavailable_tiers_are_errors() {
        assert!(policy(&["fast"], false).is_err());
        assert!(policy(&["receipts,"], false).is_err());
        let unavailable = policy(&["trusted"], false).unwrap_err();
        assert!(unavailable.contains("not available"), "{unavailable}");
    }

    #[test]
    fn the_policy_is_read_from_the_request_and_the_node_settings() {
        let off = ReceiptsConfig::default();
        let named = chat("X-Mesh-Trust: receipts\r\n");
        assert_eq!(
            decide_with(&off, &named),
            Ok(RequestTrust::Receipts { audit: true })
        );
        assert_eq!(
            decide_with(&off, &chat("")),
            Ok(RequestTrust::Any { audit: false })
        );
        let auditing = ReceiptsConfig {
            audit: true,
            ..Default::default()
        };
        assert_eq!(
            decide_with(&auditing, &chat("")),
            Ok(RequestTrust::Any { audit: true })
        );
        let requiring = ReceiptsConfig {
            require: true,
            ..Default::default()
        };
        assert_eq!(
            decide_with(&requiring, &chat("")),
            Ok(RequestTrust::Receipts { audit: true })
        );
        assert!(decide_with(&requiring, &chat("x-mesh-trust: any\r\n")).is_err());
    }

    #[test]
    fn an_offline_node_never_audits_whatever_asks_it_to() {
        let offline = ReceiptsConfig {
            audit: true,
            offline: true,
            ..Default::default()
        };
        assert_eq!(
            decide_with(&offline, &chat("")),
            Ok(RequestTrust::Any { audit: false })
        );
        let named = decide_with(&offline, &chat("x-mesh-trust: receipts\r\n")).unwrap();
        assert_eq!(named, RequestTrust::Receipts { audit: false });
        assert!(!named.audits_peers());
        let Unsatisfied::NoCandidate(why) = named.unsatisfied("m") else {
            panic!("an unsatisfied policy is a 409");
        };
        assert!(why.contains("offline"), "{why}");
    }

    #[test]
    fn a_head_that_cannot_be_read_is_no_policy_decision() {
        let requiring = ReceiptsConfig {
            require: true,
            ..Default::default()
        };
        for settings in [&ReceiptsConfig::default(), &requiring] {
            // not "no header, so the node default": an error, which is a 400
            assert!(decide_with(settings, b"not a request\r\n\r\n").is_err());
            let cut_off = b"POST /v1/chat/completions HTTP/1.1\r\nx-mesh-trust: receipts\r\n";
            assert!(decide_with(settings, cut_off).is_err());
        }
    }

    #[test]
    fn an_undecided_request_requires_what_nothing_provides() {
        let undecided = RequestTrust::default();
        assert!(undecided.requires_receipts());
        assert!(!undecided.audits_peers());
        let peers = HashMap::new();
        for target in [InferenceTarget::Local(1), InferenceTarget::None] {
            assert!(!permits_now(
                undecided,
                true,
                &peers,
                &|_| false,
                "m",
                CHAT_PATH,
                &target
            ));
        }
        assert!(!RequestTrust::UNRESTRICTED.requires_receipts());
    }

    #[test]
    fn the_policy_covers_chat_and_the_receipt_routes() {
        assert!(covers("/v1/chat/completions"));
        assert!(covers("/v1/chat/completions?x=1"));
        assert!(covers("/v1/receipts/open"));
        assert!(covers("/v1/receipts/rows"));
        for path in ["/v1/embeddings", "/v1/realtime", "/v1/completions"] {
            assert!(!covers(path), "{path}");
        }
    }

    #[test]
    fn client_supplied_receipt_key_is_validated_and_blocked_when_require_is_true() {
        let valid_key = "ab".repeat(32);
        let req = |headers: &str| {
            format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{headers}\r\n").into_bytes()
        };
        let default_cfg = ReceiptsConfig::default();
        let requiring = ReceiptsConfig {
            require: true,
            ..Default::default()
        };
        // Valid 64-hex key allowed when node default does not require receipts.
        assert!(
            decide_with(
                &default_cfg,
                &req(&format!("x-receipt-client-key: {valid_key}\r\n"))
            )
            .is_ok()
        );
        // Empty, short, non-hex, or duplicate key is rejected with an error (400).
        for bad in [
            "x-receipt-client-key: \r\n",
            "x-receipt-client-key: deadbeef\r\n",
            "x-receipt-client-key: zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz\r\n",
        ] {
            assert!(decide_with(&default_cfg, &req(bad)).is_err(), "{bad}");
        }
        assert!(
            decide_with(
                &default_cfg,
                &req(&format!(
                    "x-receipt-client-key: {valid_key}\r\nx-receipt-client-key: {valid_key}\r\n"
                ))
            )
            .is_err()
        );
        // Under `[receipts] require = true`, client-supplied receipt keys are forbidden.
        assert!(
            decide_with(
                &requiring,
                &req(&format!("x-receipt-client-key: {valid_key}\r\n"))
            )
            .is_err()
        );
    }
}
