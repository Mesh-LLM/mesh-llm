use crate::crypto::OwnershipStatus;
use crate::logging::OperationalAuditContext;

pub(super) const OPERATIONAL_AUDIT_INFO: &str = "info";
pub(super) const OPERATIONAL_AUDIT_WARNING: &str = "warning";

/// Static outcomes that are safe to publish through the local operational log.
///
/// Variants and codes follow the reviewed mesh audit vocabulary. `QuicInboundAccepted`
/// covers authenticated mesh and Skippy-stage QUIC connections; its `protocol_gen`
/// summary is the generation of the negotiated protocol family. There is no
/// `quic_alpn_accepted` code because no explicit mesh-ALPN validation branch exists.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MeshOperationalEvent {
    QuicHandlerFailed(MeshHandlerFailureClass),
    QuicInboundAccepted(MeshQuicInboundOutcome),
    GossipPolicyRejected(MeshPolicyRejectionReason),
    GossipDirectPeerPromoted,
    GossipIncompatibleVersionRejected,
    GossipPeerRemoved(MeshPeerRemovalReason),
    AutoJoinSucceeded,
    AutoJoinFailed,
    RuntimeControlOperation(RuntimeControlOperation),
}

/// One privileged host operation a plugin requested through
/// `runtime_control.v1`, recorded so administration is attributable to the
/// plugin connection that made it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RuntimeControlOperation {
    Accepted,
    Refused(RuntimeControlRefusalReason),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RuntimeControlRefusalReason {
    BadRequest,
    RevisionConflict,
    InvalidConfiguration,
    ServerError,
    Unavailable,
    CapabilityNotDeclared,
    InvalidRequest,
}

impl RuntimeControlRefusalReason {
    pub(super) const fn reason_code(self) -> &'static str {
        match self {
            Self::BadRequest => "bad_request",
            Self::RevisionConflict => "revision_conflict",
            Self::InvalidConfiguration => "invalid_configuration",
            Self::ServerError => "server_error",
            Self::Unavailable => "unavailable",
            Self::CapabilityNotDeclared => "capability_not_declared",
            Self::InvalidRequest => "invalid_request",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MeshPeerRemovalReason {
    StaleDirectAndTransitive,
    HeartbeatUnreachable,
    PeerDownProbeFailed,
    ClosedConnectionNoAddress,
    ReconnectFailed,
    RecoveredGossipFailed,
    CleanShutdown,
    TunnelOpenFailed,
}

impl MeshPeerRemovalReason {
    /// A removal that comes from our own dial, handshake or probe to the peer
    /// failing. A live connection the peer opened meanwhile supersedes it, so
    /// such a removal keeps the peer.
    pub(crate) const fn yields_to_live_connection(self) -> bool {
        matches!(
            self,
            Self::ReconnectFailed | Self::RecoveredGossipFailed | Self::PeerDownProbeFailed
        )
    }

    pub(crate) const fn reason_code(self) -> &'static str {
        match self {
            Self::StaleDirectAndTransitive => "stale_direct_and_transitive",
            Self::HeartbeatUnreachable => "heartbeat_unreachable",
            Self::PeerDownProbeFailed => "peer_down_probe_failed",
            Self::ClosedConnectionNoAddress => "closed_connection_no_address",
            Self::ReconnectFailed => "reconnect_failed",
            Self::RecoveredGossipFailed => "recovered_gossip_failed",
            Self::CleanShutdown => "clean_shutdown",
            Self::TunnelOpenFailed => "tunnel_open_failed",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MeshQuicInboundOutcome {
    Accepted,
    Readmitted,
}

impl MeshQuicInboundOutcome {
    const fn outcome(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Readmitted => "readmitted",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MeshHandlerFailureClass {
    Internal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MeshPolicyRejectionReason {
    AttestationRequired,
    AttestationExpired,
    AttestationInvalid,
    AttestationNodeMismatch,
    Revoked,
    AttestationRevoked,
    NodeRevoked,
    AttestationProtocolUnsupported,
    Untrusted,
}

impl MeshPolicyRejectionReason {
    pub(crate) const fn from_ownership_status(status: &OwnershipStatus) -> Option<Self> {
        match status {
            OwnershipStatus::Verified => None,
            OwnershipStatus::Unsigned => Some(Self::AttestationRequired),
            OwnershipStatus::Expired => Some(Self::AttestationExpired),
            OwnershipStatus::InvalidSignature => Some(Self::AttestationInvalid),
            OwnershipStatus::MismatchedNodeId => Some(Self::AttestationNodeMismatch),
            OwnershipStatus::RevokedOwner => Some(Self::Revoked),
            OwnershipStatus::RevokedCert => Some(Self::AttestationRevoked),
            OwnershipStatus::RevokedNodeId => Some(Self::NodeRevoked),
            OwnershipStatus::UnsupportedProtocol => Some(Self::AttestationProtocolUnsupported),
            OwnershipStatus::UntrustedOwner => Some(Self::Untrusted),
        }
    }

    pub(super) const fn reason_code(self) -> &'static str {
        match self {
            Self::AttestationRequired => "owner_attestation_required",
            Self::AttestationExpired => "owner_attestation_expired",
            Self::AttestationInvalid => "owner_attestation_invalid",
            Self::AttestationNodeMismatch => "owner_attestation_node_mismatch",
            Self::Revoked => "owner_revoked",
            Self::AttestationRevoked => "owner_attestation_revoked",
            Self::NodeRevoked => "owner_node_revoked",
            Self::AttestationProtocolUnsupported => "owner_attestation_protocol_unsupported",
            Self::Untrusted => "owner_untrusted",
        }
    }
}

impl MeshHandlerFailureClass {
    pub(super) const fn reason_code(self) -> &'static str {
        match self {
            Self::Internal => "internal",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MeshHandlerFailureBoundary {
    AcceptSetup,
    AlpnRead,
    Handshake,
}

impl MeshHandlerFailureBoundary {
    pub(crate) const fn failure_class(self) -> MeshHandlerFailureClass {
        match self {
            Self::AcceptSetup | Self::AlpnRead | Self::Handshake => {
                MeshHandlerFailureClass::Internal
            }
        }
    }
}

impl MeshOperationalEvent {
    pub(super) const fn level(self) -> &'static str {
        match self {
            Self::QuicInboundAccepted(_)
            | Self::GossipDirectPeerPromoted
            | Self::GossipPeerRemoved(_)
            | Self::AutoJoinSucceeded
            | Self::RuntimeControlOperation(RuntimeControlOperation::Accepted) => {
                OPERATIONAL_AUDIT_INFO
            }
            Self::QuicHandlerFailed(_)
            | Self::GossipPolicyRejected(_)
            | Self::GossipIncompatibleVersionRejected
            | Self::AutoJoinFailed
            | Self::RuntimeControlOperation(RuntimeControlOperation::Refused(_)) => {
                OPERATIONAL_AUDIT_WARNING
            }
        }
    }

    pub(super) const fn code(self) -> &'static str {
        match self {
            Self::QuicHandlerFailed(_) => "mesh_quic_handler_failed",
            Self::QuicInboundAccepted(_) => "mesh_quic_inbound_accepted",
            Self::GossipPolicyRejected(_) => "gossip_policy_rejected",
            Self::GossipDirectPeerPromoted => "gossip_direct_peer_promoted",
            Self::GossipIncompatibleVersionRejected => "gossip_incompatible_version_rejected",
            Self::GossipPeerRemoved(_) => "gossip_peer_removed",
            Self::AutoJoinSucceeded => "mesh_auto_join_succeeded",
            Self::AutoJoinFailed => "mesh_auto_join_failed",
            Self::RuntimeControlOperation(_) => "runtime_control_operation",
        }
    }

    pub(super) const fn outcome(self) -> &'static str {
        match self {
            Self::QuicInboundAccepted(outcome) => outcome.outcome(),
            Self::GossipDirectPeerPromoted => "promoted",
            Self::GossipPeerRemoved(_) => "removed",
            Self::AutoJoinSucceeded => "succeeded",
            Self::QuicHandlerFailed(_) | Self::AutoJoinFailed => "failed",
            Self::GossipPolicyRejected(_) | Self::GossipIncompatibleVersionRejected => "rejected",
            Self::RuntimeControlOperation(RuntimeControlOperation::Accepted) => "accepted",
            Self::RuntimeControlOperation(RuntimeControlOperation::Refused(_)) => "refused",
        }
    }

    pub(super) const fn reason_code(self) -> Option<&'static str> {
        match self {
            Self::QuicHandlerFailed(class) => Some(class.reason_code()),
            Self::GossipPolicyRejected(reason) => Some(reason.reason_code()),
            Self::GossipIncompatibleVersionRejected => Some("protocol_version_unsupported"),
            Self::GossipPeerRemoved(reason) => Some(reason.reason_code()),
            Self::AutoJoinFailed => Some("candidate_failed"),
            Self::RuntimeControlOperation(RuntimeControlOperation::Refused(reason)) => {
                Some(reason.reason_code())
            }
            Self::QuicInboundAccepted(_)
            | Self::GossipDirectPeerPromoted
            | Self::AutoJoinSucceeded
            | Self::RuntimeControlOperation(RuntimeControlOperation::Accepted) => None,
        }
    }

    pub(super) const fn decorate_context(
        self,
        mut context: OperationalAuditContext,
    ) -> OperationalAuditContext {
        context = context.outcome(self.outcome());
        match self.reason_code() {
            Some(reason) => context.reason_code(reason),
            None => context,
        }
    }
}
