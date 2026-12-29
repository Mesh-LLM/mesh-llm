//! Mesh membership via iroh QUIC connections.
//!
//! Mesh control traffic uses QUIC ALPN `mesh-llm/1` and multiplexes bi-streams
//! by first byte. The legacy direct-path repair stream remains accepted for
//! mixed-version compatibility. Skippy activation transport remains on the
//! latency-sensitive `skippy-stage/2` ALPN.

pub use mesh_llm_types::mesh::{
    ModelDemand, ModelRuntimeDescriptor, ModelSourceKind, ModelSpecialty, ModelWorkloadClass,
    ServedModelDescriptor, ServedModelIdentity, ServedModelMetadata,
    infer_available_model_descriptors, infer_local_served_model_descriptor,
    infer_served_model_descriptors,
};

use anyhow::{Context, Result};
use base64::Engine;
use iroh::endpoint::Connection;
use iroh::{Endpoint, EndpointAddr, EndpointId, SecretKey, TransportAddr};
use mesh_llm_events::OutputEvent;
use prost::Message;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use tokio::sync::{Mutex, watch};

use self::requirements::{
    DirectPeerProofStatus, MeshRequirementDecision, MeshRequirementPolicySummary,
    MeshRequirementRejectReason, MeshRequirementRejectionEvent, MeshRequirementRejectionSource,
    evaluate_direct_peer_admission, peer_release_attestation_status,
};
use crate::crypto::{
    DEFAULT_NODE_CERT_LIFETIME_SECS, DEFAULT_NODE_CERT_RENEW_WINDOW_SECS, OwnershipSummary,
    SignedNodeOwnership, TrustPolicy, TrustStore, certificate_needs_renewal, save_node_ownership,
    sign_node_ownership, verify_node_ownership,
};
use crate::protocol::*;

#[cfg(test)]
use self::artifact_transfer_io::read_artifact_transfer_chunk;

const PRETTY_LOCAL_REQUEST_WINDOW_SECS: u64 = 24 * 60 * 60;
const EPHEMERAL_QUIC_PORT: u16 = 0;
const SIGNED_BOOTSTRAP_TOKEN_LIFETIME_MS: u64 = 24 * 60 * 60 * 1000;
const RECENT_MESH_REJECTION_LIMIT: usize = 16;

pub(crate) fn emit_mesh_info(message: String) {
    let _ = mesh_llm_events::emit_event(OutputEvent::Info {
        message,
        context: None,
    });
}

pub(crate) fn emit_mesh_warning(message: String) {
    let _ = mesh_llm_events::emit_event(OutputEvent::Warning {
        message,
        context: None,
    });
}

pub(crate) fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub(crate) fn current_time_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(crate) fn elapsed_ms_u64(duration: std::time::Duration) -> u64 {
    duration.as_millis().min(u128::from(u64::MAX)) as u64
}

mod advertisement;
mod announcements;
mod artifact_transfer_io;
mod capacity;
mod config_reload;
mod connections;
mod connectivity;
mod direct_path;
mod direct_rescue;
mod gossip;
pub(crate) mod heartbeat;
mod host_role_claims;
mod local_inventory;
pub(crate) mod model_identity;
mod model_requirements;
pub(crate) mod native_inference;
mod node;
mod node_identity;
mod node_requirements;
mod operational_logging;
pub(crate) mod peer_evidence;
pub(crate) mod peer_models;
mod peer_state;
mod plugin_config;
mod plugin_events;
pub(crate) mod plugin_keys;
mod plugin_mesh;
mod plugin_streams;
pub(crate) mod pre_admission;
pub(crate) mod private_nodes;
mod private_scope;
pub(crate) mod request_tier;
pub mod requirements;
pub(crate) mod runtime_config;
mod signed_records;
mod stage_artifacts;
mod stage_proto;
pub(crate) mod stage_sessions;
mod stage_transport;
mod stage_transport_bridge;
pub(crate) mod state_owner;
mod stun;
mod trust_reload;
mod weights_digest;

use connections::*;
pub(crate) use connections::{InviteTokenMaterial, parse_invite_token};
pub(crate) use host_role_claims::{HostRoleClaim, HostRoleClaims};
use mesh_llm_membership::connection_reservation::*;
use mesh_llm_membership::state::MembershipState;
use model_identity::*;
pub(crate) use private_scope::{PrivateScope, current_private_scope, with_private_scope};
// Main's openai::model_names calls this through the mesh:: path; keep the
// pub(crate) surface stable across the model_identity move.
#[cfg(test)]
pub(crate) use model_identity::public_model_id_from_identity;
pub(crate) use model_requirements::model_requires_unsupported_channel;
use node_identity::*;
#[cfg(test)]
pub(crate) use operational_logging::capture_mesh_operational_audits;
use operational_logging::{
    MeshHandlerFailureBoundary, MeshOperationalEvent, MeshPeerRemovalReason,
    MeshPolicyRejectionReason, MeshQuicInboundOutcome, mesh_peer_operational_context,
    record_mesh_operational_event, record_mesh_operational_event_with_context,
};
pub(crate) use operational_logging::{
    RuntimeControlOperation, RuntimeControlRefusalReason, record_runtime_control_operation,
};
use peer_state::*;
#[cfg(test)]
use plugin_mesh::*;
#[expect(
    unused_imports,
    reason = "sibling mesh modules import this parent prelude with `super::*`"
)]
use stage_artifacts::*;
use stage_transport::*;
use stun::*;

pub(crate) use advertisement::AdvertisedCandidate;
pub use announcements::backfill_legacy_descriptors;
pub use capacity::AdvertisedMemory;
pub use connections::{QuicBindSelection, RelayConfig, RelayPolicy};
#[expect(
    unused_imports,
    reason = "public compatibility re-export for existing mesh identity callers"
)]
pub use mesh_llm_membership::{
    clear_public_identity, default_node_key_path, generate_mesh_id, load_last_mesh_id,
    load_node_key_from_path, mark_was_public, save_last_mesh_id, save_node_key_to_path,
    was_previously_public,
};
#[expect(
    unused_imports,
    reason = "test-only home resolver used by environment-isolated identity tests"
)]
pub(crate) use mesh_llm_membership::{identity_home_dir, identity_state_dir};
#[expect(
    unused_imports,
    reason = "shared discovery address classification moved to mesh-llm-membership"
)]
pub(crate) use mesh_llm_membership::{is_global_ipv4_candidate, is_public_ipv4_candidate};
pub(crate) use node::{InferenceAttemptReport, NodeStartupSpec, ScopedNodeIdentity};
#[expect(
    unused_imports,
    reason = "public compatibility re-export for existing mesh node callers"
)]
pub use node::{
    LocalRequestMetricsSnapshot, Node, RouteEntry, RoutingTable, detect_local_fit_bytes,
};
pub(crate) use node::{
    MembershipEntry, MembershipNodeConfig, PeerDownReport, StartupResolution,
    membership_token_endpoint, peer_down_endpoint_id,
};
use peer_models::advertised_context_length;
pub(crate) use peer_models::{
    http_routable_models, public_model_id_for_routable_model, routable_models, routes_http_model,
    routes_model,
};
pub(crate) use peer_state::{
    ClaimedLogHead, DEAD_PEER_TTL, PEER_STALE_SECS, endpoint_id_hex, new_plugin_message_id,
    peer_has_observed_liveness, resolve_peer_leaving,
};
#[expect(
    unused_imports,
    reason = "public compatibility re-export for existing mesh state callers"
)]
pub use peer_state::{
    DisplayLatency, DisplayLatencySource, MeshCatalogEntry, ModelPlacements, NodeRole,
    OwnerRuntimeConfig, PeerAnnouncement, PeerInfo, PropagatedLatencyObservation,
};
pub(crate) use plugin_mesh::PluginFrameTelemetry;
pub(crate) use stage_transport::{
    ConnectionCaptureEvent, HttpCaptureEvent, MeshBiStream, PeerLifecycleCaptureEvent,
    SelectedPathObservation, StageTopologyState,
};
#[expect(
    unused_imports,
    reason = "public compatibility re-export for existing split-stage routing callers"
)]
pub use stage_transport::{InflightRequestGuard, SplitStagePathSnapshot};
pub use stage_transport::{
    StageAssignment, StageEndpoint, StageRuntimeStatus, StageTopologyInstance, TunnelChannels,
};
pub(crate) use stage_transport_bridge::{StageTransportBridge, StageTransportBridgeLabel};
pub use trust_reload::TrustStoreSource;
pub(crate) use weights_digest::{file_fingerprint, weights_digest_for_file};

#[cfg(test)]
use mesh_llm_membership::announcements::{apply_transitive_ann, peer_meaningfully_changed};
pub(crate) use mesh_llm_membership::peer_health::resolve_peer_down;
use mesh_llm_membership::peer_health::{PeerDownReportDisposition, peer_down_report_disposition};
pub(crate) use stage_proto::stage_status_from_load;
use stage_proto::*;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod public_identity_tests;
