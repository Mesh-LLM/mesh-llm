#![forbid(unsafe_code)]

pub use mesh_llm_host_runtime::initialize_host_runtime;
pub use mesh_llm_host_runtime::sdk::capacity;
pub use mesh_llm_host_runtime::sdk::runtime_metrics;
pub use mesh_llm_host_runtime::sdk::{
    EmbeddedChatMessage, EmbeddedMeshAdmissionConfig, EmbeddedMeshConfigDocument,
    EmbeddedMeshDiscoveryMode, EmbeddedMeshHttpConfig, EmbeddedMeshLogFormat,
    EmbeddedMeshNetworkConfig, EmbeddedMeshNodeBuilder, EmbeddedMeshNodeConfig,
    EmbeddedMeshNodeHandle, EmbeddedMeshNodeMode, EmbeddedMeshNodeStatus,
    EmbeddedMeshRequirementsConfig, EmbeddedMeshServingConfig, EmbeddedMeshStorageConfig,
    EmbeddedOpenAiResponse, EmbeddedOpenAiStream, EmbeddedServeConfig, EmbeddedServeHandle,
    EmbeddedServeMode, EmbeddedServeStatus, EmbeddedServingController, EmbeddedSseEvent,
    EmbeddedTrustPolicy, MeshMembershipConfig, MeshMembershipStatus,
    SIGNED_JOIN_TOKEN_MIN_PROTOCOL_VERSION,
};
pub use mesh_llm_host_runtime::sdk::{start_embedded_node, start_embedded_serve};

pub mod models {
    pub use mesh_llm_host_runtime::models::discovery::{
        MeshModel, MeshModelAvailability, MeshModelKind, MeshModelPage, MeshModelProvider,
        MeshModelQuery, ModelWorkloadClass,
    };
}

pub mod plugin {
    pub use mesh_llm_host_runtime::plugin::run_plugin_process;
}

pub mod config {
    pub use mesh_llm_host_runtime::sdk::config::*;
}

pub mod native {
    pub use mesh_llm_host_runtime::sdk::native::*;
}

pub mod native_runtime {
    pub use mesh_llm_host_runtime::sdk::native_runtime::*;
}

/// Typed in-process task execution: embeddings, rerank, speech, decisions,
/// transcription, OCR, image similarity, depth and classification.
pub mod task {
    pub use mesh_llm_host_runtime::sdk::task::*;
}
