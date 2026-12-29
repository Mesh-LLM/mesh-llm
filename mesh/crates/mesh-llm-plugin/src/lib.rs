//! Shared runtime and protocol helpers for mesh-llm plugins.
//!
//! Plugins declare services in their manifest and implement typed service
//! handlers. MCP and HTTP are host-side projections over those services.

mod context;
mod dsl;
mod error;
mod helpers;
pub mod inference_observation;
mod internal_rpc;
mod io;
mod manifest;
pub mod model_source;
pub mod models;
pub mod openai_exchange;
pub mod operation_approval;
pub mod operation_binding;
pub mod peer_evidence;
pub mod plugin_status;
pub mod request_transform;
mod runtime;
mod simple_plugin;
pub mod stage_session;
mod virtual_model;

pub use async_trait::async_trait;
pub use context::PluginContext;
pub use dsl::DeclarativePluginBuilder;
pub use error::{PluginError, PluginResult, PluginRpcResult, STARTUP_DISABLED_ERROR_CODE};
pub use helpers::{
    BulkTransferSequence, CompletionFuture, CompletionRouter, JsonOperationFuture, OperationFuture,
    OperationRequest, OperationRouter, PromptFuture, PromptRouter, ResourceFuture, ResourceRouter,
    SubscriptionSet, TaskCancelFuture, TaskGetFuture, TaskRecord, TaskRouter, TaskStore,
    TaskUpdateFuture, VirtualModelRouter, accept_bulk_transfer_message, bulk_transfer_message,
    bulk_transfer_sequence, channel_message, complete_result, empty_object_schema,
    get_prompt_result, get_task_result, json_bytes, json_channel_message,
    json_reply_channel_message, json_response, json_schema_for, json_schema_operation, json_string,
    list_prompts, list_resource_templates, list_resources, list_tools, operation_error,
    operation_with_schema, parse_get_prompt_request, parse_optional_json,
    parse_read_resource_request, parse_rpc_params, plugin_server_info, plugin_server_info_full,
    prompt, prompt_argument, read_resource_result, resource_template, structured_tool_result, task,
    text_resource,
};
pub use io::{
    LocalListener, LocalStream, bind_side_stream, connect_from_env, connect_side_stream,
    read_envelope, send_bulk_transfer_message, send_channel_message, write_envelope,
};
pub mod http {
    pub use crate::dsl::http::{delete, get, patch, post, put};
}
pub mod inference {
    pub use crate::dsl::inference::{openai_http, provider};
}
pub mod mesh {
    pub use crate::manifest::local_channel;
    pub use crate::manifest::mesh_channel as channel;
}
pub mod events {
    pub use crate::manifest::{
        mesh_event_local_accepting as local_accepting, mesh_event_local_standby as local_standby,
        mesh_event_mesh_id_updated as mesh_id_updated, mesh_event_peer_down as peer_down,
        mesh_event_peer_up as peer_up, mesh_event_peer_updated as peer_updated,
    };
}
pub use manifest::{
    CompletionBuilder, EndpointBuilder, HttpBindingBuilder, ManifestEntry, OperationBuilder,
    PluginConfigObjectPropertyBuilder, PluginConfigSchemaBuilder, PluginConfigSettingBuilder,
    PluginManifestBuilder, PluginWebUiBuilder, PluginWebUiBundleBuilder,
    PluginWebUiConfigSectionBuilder, PluginWebUiContributionBuilder, PluginWebUiPageBuilder,
    PromptBuilder, ResourceBuilder, ResourceTemplateBuilder, VirtualModelBuilder,
    WEB_UI_CONTRIBUTION_SLOTS, capability, completion, config_array, config_boolean, config_enum,
    config_float, config_integer, config_object, config_object_property, config_path,
    config_schema, config_setting, config_string, config_url, constraint_allowed_values,
    constraint_non_empty, constraint_positive, constraint_range, constraint_requires, http_binding,
    http_delete, http_get, http_patch, http_post, http_put, local_channel, mcp_http_endpoint,
    mcp_stdio_endpoint, mcp_tcp_endpoint, mcp_unix_socket_endpoint, mesh_channel,
    mesh_event_local_accepting, mesh_event_local_standby, mesh_event_mesh_id_updated,
    mesh_event_peer_down, mesh_event_peer_up, mesh_event_peer_updated, mesh_event_subscription,
    openai_http_inference_endpoint, operation, operation_binding, package_manifest_json,
    plugin_manifest, prompt_service, resource, resource_template_service, virtual_model, web_ui,
    web_ui_bundle, web_ui_config_section, web_ui_contribution, web_ui_page,
};
pub use virtual_model::{
    HostDecisionRequest, HostDecisionResponse, HostInferenceRequest, HostInferenceResponse,
    VirtualModelCandidate, VirtualModelInvocation, VirtualModelResponse, VirtualModelSpecialty,
};
pub mod mcp {
    pub use crate::dsl::mcp::{
        completion, external_http, external_stdio, external_tcp, external_unix_socket, prompt,
        resource, resource_template, tool,
    };
}
pub use runtime::{
    InternalRpcPlugin, InternalRpcPluginBuilder, MeshVisibility, Plugin, PluginInitializeRequest,
    PluginMetadata, PluginRuntime, PluginStartupPolicy, SimplePlugin,
};

#[allow(dead_code)]
pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/meshllm.plugin.v1.rs"));
}

// RMCP 3 implements the SEP-2663 task lifecycle (`tasks/get`, `tasks/update`, and
// `tasks/cancel`) instead of the legacy draft task methods exposed by protocol 2.
// Keep strict host/plugin negotiation honest rather than letting an older plugin
// initialize successfully and fail only when a task method is invoked.
pub const PROTOCOL_VERSION: u32 = 3;

/// Optional host features, as listed in `InitializeRequest.host_capabilities`.
/// Additive protobuf messages alone do not tell a plugin whether its host
/// handles them; these do.
pub mod host_capabilities {
    /// Invocation-scoped RPC callbacks carry the host-assigned parent call ID.
    pub const INVOCATION_CALLBACKS: &str = "invocation_callbacks.v1";
    /// The host accepts model channel requirements.
    pub const MODEL_REQUIREMENTS: &str = "model_requirements.v1";
    /// The host supports permissioned OpenAI exchange lifecycle services.
    pub const OPENAI_EXCHANGE: &str = crate::openai_exchange::OPENAI_EXCHANGE_CAPABILITY;
    /// The host accepts `PeerBlockRequest`.
    pub const PEER_BLOCKS: &str = "peer_blocks.v1";
    /// The host requires the operator's approvals on bound operations and
    /// accepts [`crate::operation_approval::METHOD`].
    pub const OPERATION_APPROVAL: &str = crate::operation_approval::CAPABILITY;
    /// The host accepts `ReceiptEvidenceRequest`.
    pub const RECEIPT_EVIDENCE: &str = "receipt_evidence.v1";
    /// The host accepts `PluginKeyRequest` and announces the key it binds.
    pub const PLUGIN_KEYS: &str = "plugin_keys.v1";
    /// The host accepts `PublishPluginStatusRequest` and shows the snapshot in
    /// `GET /api/status` (see [`crate::plugin_status`]).
    pub const PLUGIN_STATUS: &str = "plugin_status.v1";
    /// The host accepts `SubscribeInferenceObservationRequest` and sends the
    /// local inference observation feed (see [`crate::inference_observation`]).
    pub const LOCAL_INFERENCE_OBSERVATION: &str = "local_inference_observation.v1";
    /// The host serves the `GET /.well-known/<name>` binding of a plugin that
    /// declares this capability at the node's origin too.
    pub const WELL_KNOWN: &str = "well_known.v1";
    /// The host delivers a plugin's messages on a channel it declares
    /// `local` to the other local plugins declaring that channel, and to no
    /// peer (see [`crate::manifest::local_channel`]).
    pub const LOCAL_CHANNELS: &str = "local_channels.v1";
    /// The host calls request transforms on inference requests at ingress
    /// (see [`crate::request_transform`]).
    pub const REQUEST_TRANSFORM: &str = crate::request_transform::REQUEST_TRANSFORM_CAPABILITY;
    /// The host can call operator-selected stage session handlers.
    pub const STAGE_SESSION: &str = crate::stage_session::CAPABILITY;
    /// The host invokes `model_source.v1` plugins for model acquisition,
    /// search availability annotation, and receipt audits (see [`crate::model_source`]).
    pub const MODEL_SOURCE: &str = crate::model_source::MODEL_SOURCE_CAPABILITY;
    /// The host populates `VirtualModelCandidate::specialties` and
    /// `supports_system_one` and serves `inference/decisions` on the plugin
    /// inference RPC bridge (see [`crate::PluginContext::decide`]).
    pub const VIRTUAL_MODEL_DECISIONS: &str = "virtual_model_decisions.v1";
    /// The host answers `RuntimeControlRequest`: privileged host operations
    /// (configuration, model inventory and lifecycle, disk prompt cache) on
    /// behalf of a plugin the operator installed. One capability covers the
    /// family of verbs; a plugin declares it in its manifest capabilities so
    /// an older host refuses it at startup instead of answering an error on
    /// the first call. The host decides which operations of the family it
    /// serves, so this never grows a per-operation capability.
    pub const RUNTIME_CONTROL: &str = "runtime_control.v1";

    /// The host checks the owner credential before invoking OWNER HTTP bindings.
    pub const OWNER_HTTP_BINDINGS: &str = "owner_http_bindings.v1";

    /// A host capability one manifest asks for, and how to see that it does.
    ///
    /// The manifest expresses requirements in several shapes (a required hook,
    /// a required status contribution, a local channel, a capability name), so
    /// each shape is one row here rather than one branch in the check.
    struct Requirement {
        /// Host capability the manifest needs (`InitializeRequest.host_capabilities`).
        capability: &'static str,
        /// Why a host without it cannot run this plugin.
        message: &'static str,
        /// Whether this manifest requires the capability.
        required: fn(&crate::proto::PluginManifest) -> bool,
    }

    const REQUIREMENTS: &[Requirement] = &[
        Requirement {
            capability: OPENAI_EXCHANGE,
            message: "host does not support required openai_exchange.v1 contract",
            required: |manifest| {
                manifest
                    .openai_exchange_hook
                    .as_ref()
                    .is_some_and(|hook| hook.required)
            },
        },
        Requirement {
            capability: PLUGIN_STATUS,
            message: "host does not support required plugin_status.v1 contributions",
            required: |manifest| {
                manifest
                    .plugin_status
                    .as_ref()
                    .is_some_and(|status| status.required)
            },
        },
        Requirement {
            capability: LOCAL_INFERENCE_OBSERVATION,
            message: "host does not support required local_inference_observation.v1 observation",
            required: |manifest| {
                manifest
                    .inference_observation
                    .as_ref()
                    .is_some_and(|observation| observation.required)
            },
        },
        Requirement {
            capability: LOCAL_CHANNELS,
            message: "host does not support required local_channels.v1 channels",
            required: |manifest| manifest.mesh_channels.iter().any(|channel| channel.local),
        },
        Requirement {
            capability: REQUEST_TRANSFORM,
            message: "host does not support required request_transform.v1 transforms",
            required: |manifest| declares_capability(manifest, REQUEST_TRANSFORM),
        },
        Requirement {
            capability: STAGE_SESSION,
            message: "host does not support required stage_session.v1 events",
            required: |manifest| declares_capability(manifest, STAGE_SESSION),
        },
        Requirement {
            capability: OPERATION_APPROVAL,
            message: "host does not support required operation_approval.v1 approvals",
            required: |manifest| declares_capability(manifest, OPERATION_APPROVAL),
        },
        Requirement {
            capability: OWNER_HTTP_BINDINGS,
            message: "host does not support required owner_http_bindings.v1 authorization",
            required: |manifest| {
                manifest
                    .http_bindings
                    .iter()
                    .any(|binding| binding.access == crate::proto::HttpBindingAccess::Owner as i32)
            },
        },
        Requirement {
            capability: RUNTIME_CONTROL,
            message: "host does not support required runtime_control.v1 operations",
            required: |manifest| declares_capability(manifest, RUNTIME_CONTROL),
        },
        Requirement {
            capability: MODEL_SOURCE,
            message: "host does not support required model_source.v1 model sources",
            required: |manifest| {
                manifest
                    .model_source
                    .as_ref()
                    .map(|declaration| declaration.required)
                    .unwrap_or_else(|| declares_capability(manifest, MODEL_SOURCE))
            },
        },
    ];

    fn declares_capability(manifest: &crate::proto::PluginManifest, name: &str) -> bool {
        manifest
            .capabilities
            .iter()
            .any(|capability| capability == name)
    }

    /// Why a plugin with `manifest` cannot run on this host: a capability its
    /// manifest requires that the host does not list.
    pub(crate) fn unsupported_requirement(
        manifest: Option<&crate::proto::PluginManifest>,
        host_supports: impl Fn(&str) -> bool,
    ) -> Option<&'static str> {
        let manifest = manifest?;
        REQUIREMENTS
            .iter()
            .find(|requirement| {
                (requirement.required)(manifest) && !host_supports(requirement.capability)
            })
            .map(|requirement| requirement.message)
    }
}

#[macro_export]
macro_rules! plugin_manifest {
    ($($item:expr_2021),* $(,)?) => {{
        let mut builder = $crate::plugin_manifest();
        $(
            builder = builder.item($item);
        )*
        builder.build()
    }};
}

#[macro_export]
macro_rules! plugin {
    (
        metadata: $metadata:expr_2021,
        $(startup_policy: $startup_policy:expr_2021,)?
        $(provides: [$($provide:expr_2021),* $(,)?],)?
        $(config: [$($config:expr_2021),* $(,)?],)?
        $(web_ui: [$($web_ui:expr_2021),* $(,)?],)?
        $(mesh: [$($mesh:expr_2021),* $(,)?],)?
        $(events: [$($event:expr_2021),* $(,)?],)?
        $(mcp: [$($mcp:expr_2021),* $(,)?],)?
        $(http: [$($http:expr_2021),* $(,)?],)?
        $(inference: [$($inference:expr_2021),* $(,)?],)?
        $(health: $health:expr_2021,)?
        $(on_initialized: $on_initialized:expr_2021,)?
        $(on_channel_message: $on_channel_message:expr_2021,)?
        $(on_mesh_event: $on_mesh_event:expr_2021,)?
    ) => {{
        let mut builder = $crate::DeclarativePluginBuilder::new($metadata);
        $(
            builder = builder.startup_policy($startup_policy);
        )?
        $(
            $(
                builder = builder.provide($provide);
            )*
        )?
        $(
            $(
                builder = builder.config_item($config);
            )*
        )?
        $(
            $(
                builder = builder.web_ui_item($web_ui);
            )*
        )?
        $(
            $(
                builder = builder.mesh_item($mesh);
            )*
        )?
        $(
            $(
                builder = builder.event_item($event);
            )*
        )?
        $(
            $(
                builder = builder.mcp_item($mcp);
            )*
        )?
        $(
            $(
                builder = builder.http_item($http);
            )*
        )?
        $(
            $(
                builder = builder.inference_item($inference);
            )*
        )?
        $(
            builder = builder.customize(move |plugin| plugin.with_health($health));
        )?
        $(
            builder = builder.customize(move |plugin| plugin.on_initialized($on_initialized));
        )?
        $(
            builder = builder.customize(move |plugin| plugin.on_channel_message($on_channel_message));
        )?
        $(
            builder = builder.customize(move |plugin| plugin.on_mesh_event($on_mesh_event));
        )?
        builder.build()
    }};
}
