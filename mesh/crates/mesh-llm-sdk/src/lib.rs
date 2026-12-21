#![forbid(unsafe_code)]

#[cfg(feature = "serving")]
pub mod embedded_node;

#[cfg(feature = "serving")]
pub use mesh_llm_embedded_runtime::capacity;
#[cfg(feature = "serving")]
pub use mesh_llm_embedded_runtime::runtime_metrics;

#[cfg(feature = "serving")]
pub mod documents;

#[cfg(feature = "serving")]
pub mod live_transcription;

/// Native discovery and inference types. Model metadata contains advertised
/// effort levels; inference targets retain their provider identity.
///
/// ```no_run
/// use mesh_llm_sdk::{MeshNode, inference::{
///     ChatCompletionRequest, ChatMessage, MessageContent, ReasoningEffort,
/// }};
/// use std::time::Duration;
///
/// async fn example(invite_token: String) -> anyhow::Result<()> {
///     let node = MeshNode::builder()
///         .client()
///         .join_token(invite_token)
///         .start()
///         .await?;
///     // Wait for a suitable local or remote model advertisement.
///     let model = tokio::time::timeout(Duration::from_secs(30), async {
///         loop {
///             if let Some(model) = node.inference_models().await?.into_iter().find(|model| {
///                 model.thinking_efforts.as_ref().is_some_and(|efforts| {
///                     efforts.iter().any(|effort| effort == "high")
///                 })
///             }) {
///                 break Ok::<_, anyhow::Error>(model);
///             }
///             tokio::time::sleep(Duration::from_millis(100)).await;
///         }
///     }).await??;
///     let request = ChatCompletionRequest {
///         messages: Some(vec![ChatMessage {
///             role: "user".into(),
///             content: Some(MessageContent::Text("Explain lock ordering.".into())),
///             extra: Default::default(),
///         }]),
///         reasoning_effort: Some(ReasoningEffort::High),
///         max_tokens: Some(512),
///         ..Default::default()
///     };
///     let response = node.chat_completion(model.target, request).await?;
///     println!("{response}");
///     node.shutdown().await?;
///     Ok(())
/// }
/// ```
#[cfg(feature = "serving")]
pub mod inference {
    pub use mesh_llm_embedded_runtime::native::{
        ChatCompletionRequest, ChatCompletionStream, ChatMessage, InferenceError,
        InferenceErrorKind, MessageContent, Model, ModelTarget, ReasoningEffort,
    };
}

#[cfg(feature = "serving")]
pub mod models;

/// Typed in-process task execution over local and mesh providers.
///
/// Rust only, for now: [`MeshNode::run_task`] and [`MeshNode::run_task_cancellable`]
/// are not yet reachable from the FFI bridge or the Node.js, Python, Swift and
/// Kotlin SDKs, and this surface has no website example. Until those land, this
/// module is a Rust capability rather than a five-language one, and the SDK
/// parity invariant is in progress for it.
#[cfg(feature = "serving")]
pub mod task {
    pub use mesh_llm_embedded_runtime::task::{
        DepthPreview, LabelScore, OcrPage, RankedDocument, TaskError, TaskErrorKind, TaskOperation,
        TaskRequest, TaskResponse, TaskUpload, TranscriptSegment,
    };
}

#[cfg(feature = "serving")]
pub use embedded_node::{
    MeshMembershipConfig, MeshMembershipStatus, MeshNode, MeshNodeBuilder, MeshNodeConfig,
    MeshNodeStatus, OpenAiClient,
};

#[cfg(feature = "serving")]
pub use mesh_llm_embedded_runtime::{config, initialize_host_runtime};

#[cfg(feature = "console")]
pub mod console {
    pub use mesh_llm_console_server::{
        ConsoleServerHandle, ConsoleServerOptions, start_file_console,
    };
}

#[cfg(feature = "serving")]
pub mod native_runtime {
    pub use mesh_llm_embedded_runtime::native_runtime::{
        CURRENT_MESH_VERSION, current_manifest_url, current_runtime_release, default_manifest_url,
        default_native_runtime_cache, default_release_manifest_url, discover_local_native_runtimes,
        discover_local_native_runtimes_with_filter, discover_native_runtime_bundle_dirs,
        install_native_runtime, load_release_manifest, load_release_manifest_with_sources,
        mesh_native_runtime_catalog, mesh_native_runtime_install_options,
        mesh_native_runtime_manifest_options, native_runtime_cache,
        native_runtime_versions_match_current_sdk,
    };
    pub use skippy_runtime_install::*;
}

/// Entry point for a host binary that the engine re-execs as a built-in
/// plugin (`<exe> --plugin <name>`), such as the blobstore.
#[cfg(feature = "serving")]
pub mod plugin {
    pub use mesh_llm_host_runtime::plugin::run_plugin_process;
}

/// Node identity keys on disk.
#[cfg(feature = "identity")]
pub use mesh_llm_identity as identity;

/// Install plugin archives into the local plugin store.
#[cfg(feature = "plugin-install")]
pub use mesh_llm_plugin_manager as plugin_install;
