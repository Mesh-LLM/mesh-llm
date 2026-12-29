//! Operator logging privacy policy and redaction infrastructure.
//! Centralizes all credential/token/header/query/body/stack sanitization before any log event is serialized or persisted.

// Several logging hooks are exercised only by tests or on other platforms.
#![allow(dead_code)]

mod bus;
mod cleanup;
pub mod foundation;
#[cfg(any(target_os = "macos", all(test, unix)))]
pub(crate) mod launchd_log_bound;
mod lifecycle;
mod limits;
mod management_lifecycle;
mod metrics;
mod openai_lifecycle;
mod operator_audit;
mod output_projection;
mod persistence;
pub mod policy;
mod raw_mesh_lifecycle;
mod registry;
mod request_metadata;
mod runtime_state;
mod sequences;
mod service;
mod service_errors;
#[cfg(test)]
mod service_tests;
mod webhook_delivery;
mod webhook_scheduler;
mod writer;

pub(crate) use bus::ReplayUpdate;
pub use bus::{AuditReplayRecord, ReplayBus, ReplayCursor, ReplayRecord, ReplayWindow};

pub use lifecycle::{LifecycleGuard, TerminalOutcome};
pub use limits::LoggingDynamicLimits;
pub(crate) use management_lifecycle::ManagementRequestLifecycle;
pub(crate) use metrics::{LoggingCleanupOutcome, LoggingMetric, LoggingMetricsSink};
pub(crate) use openai_lifecycle::{
    MAX_TRACKED_REQUESTS, OpenAiLifecycleAttachment, OpenAiRouteAttempt, OpenAiRouteObserver,
    OpenAiStreamArtifactCapture,
};
pub use persistence::LogStoreSink;
pub(crate) use raw_mesh_lifecycle::{
    ProxyAttemptFinish, RawMeshLifecycleOwners, RawMeshProxyAttempt, RawMeshRemoteAttributionLease,
    RawMeshRemoteSuppressionLease, RawMeshRequestLifecycle,
};
pub use registry::{ActiveRequestSnapshot, RequestSummaryEntry};
pub(crate) use registry::{RequestSummaryEventSnapshots, RequestSummarySnapshot};
pub(crate) use request_metadata::{CallerPathType, RequestSummaryMetadata};
#[cfg(test)]
pub use runtime_state::ArtifactCaptureRequest;
pub(crate) use runtime_state::LoggingQueryFacade;
pub(crate) use runtime_state::{LoggingMetadataState, LoggingRuntimeStatus};
pub use runtime_state::{LoggingRuntimeApplyError, LoggingRuntimeState};

pub(crate) use service::ArtifactUnavailableReason;
pub use service::{
    LoggingService, OperationalAuditContext, OperationalAuditPathType, OperationalAuditRecord,
    OperationalAuditSeverity, OperationalAuditSubjectKind, ServiceConfig, SystemClock,
};
pub(crate) use webhook_delivery::{
    RandomWebhookJitter, ReqwestWebhookTransport, SystemWebhookWorkerClock, WebhookDeliveryWorker,
    WebhookWorkerOutcome,
};
pub(crate) use webhook_scheduler::WebhookDeliveryScheduler;

#[cfg(test)]
pub(crate) use {
    bus::BusEntry,
    foundation::LoggingFoundation,
    metrics::{
        LoggingArtifactCaptureStatus, LoggingTerminalOutcome, LoggingWebhookAttemptState,
        LoggingWebhookDeliveryOutcome,
    },
    openai_lifecycle::OpenAiArtifactCapture,
    registry::RegistryConfig,
    service::{ArtifactCaptureEntry, ArtifactPersistenceStatus, Clock, PersistSink},
    webhook_delivery::{
        WebhookJitter, WebhookTransport, WebhookTransportError, WebhookWorkerClock,
    },
    writer::FailOpenWriter,
};
