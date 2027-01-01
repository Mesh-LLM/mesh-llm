use crate::inference::skippy::{SkippyDeviceDescriptor, SkippyModelHandle, SkippyModelLoadOptions};
use crate::models;
use anyhow::{Context, Result};
#[cfg(test)]
use mesh_llm_node::serving::UnloadOptions;
use mesh_llm_node::serving::{
    DevicePolicy, LoadModelRequest, ServedModel, ServingController, ServingFuture,
    ServingModelState, ServingStatus, UnloadModelRequest, UnloadTarget,
};
use mesh_llm_system::hardware::{self, Metric};
#[cfg(test)]
use mesh_llm_types::models::capabilities::ModelCapabilities;
use skippy_inference_api::{
    InferenceBackend, MessageContent, generation::GenerationMessage, generation::GenerationRequest,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
#[cfg(test)]
use std::time::Instant;
use tokio::sync::Mutex;

pub mod capacity;
mod embedded_config;
#[cfg(test)]
mod embedded_lifecycle_tests;
pub(crate) mod embedded_logging;
mod embedded_memberships;
mod embedded_models;
pub(crate) mod embedded_openai;
pub(crate) mod embedded_shutdown;
mod embedded_startup;
mod embedded_startup_config;
pub mod native;
pub mod runtime_metrics;
pub mod task;
mod task_binding;

pub use crate::runtime::{MeshMembershipConfig, MeshMembershipStatus};
pub use embedded_config::*;
pub use embedded_openai::{EmbeddedOpenAiResponse, EmbeddedOpenAiStream, EmbeddedSseEvent};

/// Independent mesh attachments backed by one host-owned local model.
pub use crate::runtime::shared_serving;

pub mod config {
    pub use mesh_llm_config::{
        AdvancedConfig, AdvancedServerConfig, BoolOrAuto, BoolOrString, ConfigEditor, ConfigStore,
        FlashAttentionType, GpuAssignment, GpuConfig, HardwareConfig, IntegerOrString,
        LocalServingNodeConfig, MeshConfig, ModelConfigDefaults, ModelConfigEditor,
        ModelConfigEntry, ModelDefaultsEditor, ModelFitConfig, ModelRuntimeKind, MultimodalConfig,
        OwnerControlConfig, PluginConfigEditor, PluginConfigEntry, PrefixCacheConfig,
        ReasoningBudget, ReasoningEnabled, RequestDefaultsConfig, ReservedObjectConfig,
        SkippyConfig, SpeculativeConfig, StringOrStringList, TelemetryConfig,
        TelemetryMetricsConfig, TensorSplitConfig, ThroughputConfig, config_path, config_to_toml,
        load_config, parse_config_toml, validate_config,
    };
}

#[path = "sdk/native_runtime.rs"]
pub mod native_runtime;

const DEFAULT_EMBEDDED_WORKER_STACK_SIZE: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct EmbeddedServeStatus {
    pub api_base_url: String,
    pub console_url: String,
    pub invite_token: Option<String>,
    pub payload: serde_json::Value,
}

pub type EmbeddedMeshNodeStatus = EmbeddedServeStatus;

pub struct EmbeddedServeHandle {
    api_base_url: String,
    console_url: String,
    invite_token: Option<String>,
    control_tx: Option<tokio::sync::mpsc::UnboundedSender<crate::api::RuntimeControlRequest>>,
    task: Option<std::thread::JoinHandle<Result<()>>>,
    shutdown: tokio::sync::watch::Sender<bool>,
    native_node: Option<crate::mesh::Node>,
}

pub type EmbeddedMeshNodeHandle = EmbeddedServeHandle;

impl EmbeddedServeHandle {
    pub fn api_base_url(&self) -> &str {
        &self.api_base_url
    }

    pub fn console_url(&self) -> &str {
        &self.console_url
    }

    pub fn invite_token(&self) -> Option<&str> {
        self.invite_token.as_deref()
    }

    /// Read the legacy management status over the local HTTP console.
    /// Native discovery and inference do not call this method.
    pub async fn status(&self) -> Result<EmbeddedServeStatus> {
        let payload = fetch_json(&format!("{}/api/status", self.console_url)).await?;
        Ok(EmbeddedServeStatus {
            api_base_url: self.api_base_url.clone(),
            console_url: self.console_url.clone(),
            invite_token: token_from_status(&payload),
            payload,
        })
    }

    pub async fn join_token(&self, invite_token: impl Into<String>) -> Result<()> {
        let control_tx = self
            .control_tx
            .as_ref()
            .context("embedded mesh runtime control channel is unavailable")?;
        let (resp, rx) = tokio::sync::oneshot::channel();
        control_tx
            .send(crate::api::RuntimeControlRequest::Join {
                invite_token: invite_token.into(),
                resp,
            })
            .map_err(|_| anyhow::anyhow!("embedded mesh runtime control channel is closed"))?;
        rx.await
            .context("embedded mesh runtime join response dropped")?
    }
}

pub async fn start_embedded_node(
    mut config: EmbeddedMeshNodeConfig,
) -> Result<EmbeddedServeHandle> {
    let startup_config = embedded_startup_config::PreparedConfig::new(&mut config)?;
    embedded_startup::prepare_embedded_native_runtime(&config.mode, || {
        startup_config.native_runtime_config()
    })?;
    let (control_tx, control_rx) = tokio::sync::mpsc::unbounded_channel();
    let (shutdown, shutdown_rx) = tokio::sync::watch::channel(false);
    // Readiness is reported only by the worker itself, after it has bound its
    // listeners, so a foreign HTTP service on the console port cannot make
    // startup report ready (#2147).
    let (readiness_tx, readiness_rx) = std::sync::mpsc::channel();
    let worker_readiness_tx = readiness_tx.clone();
    let mut runtime_options = embedded_runtime_options(&config, Some(control_rx));
    runtime_options.embedded_readiness_tx = Some(readiness_tx);
    let config_snapshot = match startup_config {
        embedded_startup_config::PreparedConfig::Snapshot(snapshot) => Some(snapshot),
        embedded_startup_config::PreparedConfig::InMemory(config) => {
            runtime_options.memory_config = Some(config);
            None
        }
    };
    let api_base_url = format!("http://127.0.0.1:{}/v1", config.http.api_port);
    let console_url = format!("http://127.0.0.1:{}", config.http.console_port);
    let startup_timeout = config.startup_timeout;
    let stack_size = embedded_worker_stack_size();
    let task = std::thread::Builder::new()
        .name("mesh-llm-embedded-serve".to_string())
        .stack_size(stack_size)
        .spawn(move || {
            // The snapshot must outlive startup cancellation and a dropped
            // handle, until the runtime has actually finished its cleanup.
            let _config_snapshot = config_snapshot;
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("mesh-llm-embedded-worker")
                .thread_stack_size(stack_size)
                .build()
                .context("build embedded mesh runtime")?;
            let result = runtime.block_on(embedded_shutdown::SHUTDOWN.scope(
                shutdown_rx,
                crate::runtime::run_embedded_runtime(runtime_options),
            ));
            if let Err(error) = &result {
                let _ = worker_readiness_tx.send(Err(error.to_string()));
            }
            result
        })
        .context("spawn embedded mesh runtime thread")?;
    // Install Drop's cancellation guard before the first await after spawning.
    let mut handle = EmbeddedServeHandle {
        api_base_url,
        console_url,
        invite_token: None,
        control_tx: Some(control_tx),
        task: Some(task),
        shutdown,
        native_node: None,
    };
    let node = wait_for_embedded_startup(&mut handle, readiness_rx, startup_timeout).await?;
    handle.invite_token = Some(node.invite_token().await);
    handle.native_node = Some(node);
    Ok(handle)
}

pub async fn start_embedded_serve(config: EmbeddedServeConfig) -> Result<EmbeddedServeHandle> {
    start_embedded_node(config.into()).await
}

fn embedded_runtime_options(
    config: &EmbeddedMeshNodeConfig,
    control_rx: Option<tokio::sync::mpsc::UnboundedReceiver<crate::api::RuntimeControlRequest>>,
) -> crate::runtime::EmbeddedRuntimeOptions {
    crate::runtime::EmbeddedRuntimeOptions {
        mode: match config.mode {
            EmbeddedMeshNodeMode::Serve | EmbeddedMeshNodeMode::ServeOnly => {
                crate::runtime::EmbeddedRuntimeMode::Serve
            }
            EmbeddedMeshNodeMode::Client => crate::runtime::EmbeddedRuntimeMode::Client,
        },
        models: config.serving.models.clone(),
        join: config.network.join_tokens.clone(),
        auto: config.network.auto_join,
        api_port: config.http.api_port,
        console_port: config.http.console_port,
        mesh_name: config.network.mesh_name.clone(),
        max_vram_gb: config.serving.max_vram_gb,
        publish: config.network.publish,
        discovery_mode: match config.network.discovery_mode {
            EmbeddedMeshDiscoveryMode::Nostr => crate::runtime::EmbeddedRuntimeDiscoveryMode::Nostr,
            EmbeddedMeshDiscoveryMode::Mdns => crate::runtime::EmbeddedRuntimeDiscoveryMode::Mdns,
        },
        relay: config.network.iroh_relays.clone(),
        disable_iroh_relays: config.network.disable_iroh_relays,
        relay_auth: config
            .network
            .iroh_relay_auth
            .iter()
            .map(|(relay, token)| (relay.clone(), token.clone()))
            .collect(),
        nostr_relay: config.network.nostr_relays.clone(),
        region: config.network.region.clone(),
        node_name: config.network.node_name.clone(),
        bind_ip: config.network.bind_ip,
        bind_port: config.network.bind_port,
        listen_all: config.network.listen_all,
        enumerate_host: config.network.enumerate_host,
        owner_key: config.admission.owner_key.clone(),
        owner_required: config.admission.owner_required,
        node_label: config.admission.node_label.clone(),
        trust_policy: config.admission.trust_policy.map(Into::into),
        trust_owner: config.admission.trusted_owners.clone(),
        mesh_requirements: crate::plugin::MeshRequirementsConfig {
            require_signed_gossip: config.admission.mesh_requirements.require_signed_gossip,
            min_node_version: config.admission.mesh_requirements.min_node_version.clone(),
            max_node_version: config.admission.mesh_requirements.max_node_version.clone(),
            min_protocol_version: config.admission.mesh_requirements.min_protocol_version,
            max_protocol_version: config.admission.mesh_requirements.max_protocol_version,
            require_release_attestation: config
                .admission
                .mesh_requirements
                .require_release_attestation,
            release_signer_keys: config
                .admission
                .mesh_requirements
                .release_signer_keys
                .clone(),
        },
        config_path: config.storage.config_path.clone(),
        memory_config: None,
        log_format: config.log_format.into(),
        headless: !config.http.console_ui,
        control_rx,
        embedded_readiness_tx: None,
    }
}

/// Wait for the embedded worker's own bind evidence, then acquire the native
/// node over the control channel. The readiness wait gives fast failure
/// reporting and the worker-only bind proof (#2147) before the node wait
/// turns the handoff into the handle's live `native_node` for direct
/// execution. Any startup failure shuts the runtime down and joins it before
/// returning.
async fn wait_for_embedded_startup(
    handle: &mut EmbeddedServeHandle,
    readiness_rx: std::sync::mpsc::Receiver<
        Result<crate::runtime::EmbeddedRuntimeReadiness, String>,
    >,
    timeout: Duration,
) -> Result<crate::mesh::Node> {
    if let Err(error) = wait_for_embedded_readiness(readiness_rx, timeout).await {
        return Err(embedded_shutdown::shutdown_after_startup_error(handle, error).await);
    }
    match native::wait_for_embedded_node(handle, timeout).await {
        Ok(node) => Ok(node),
        Err(error) => Err(embedded_shutdown::shutdown_after_startup_error(handle, error).await),
    }
}

async fn wait_for_embedded_readiness(
    readiness_rx: std::sync::mpsc::Receiver<
        Result<crate::runtime::EmbeddedRuntimeReadiness, String>,
    >,
    timeout: Duration,
) -> Result<crate::runtime::EmbeddedRuntimeReadiness> {
    let outcome = tokio::task::spawn_blocking(move || readiness_rx.recv_timeout(timeout))
        .await
        .context("wait for embedded mesh runtime readiness")?;
    match outcome {
        Ok(Ok(readiness)) => Ok(readiness),
        Ok(Err(error)) => {
            anyhow::bail!("embedded mesh runtime failed before the console became ready: {error}")
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            anyhow::bail!("timed out waiting for the embedded mesh runtime to become ready")
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            anyhow::bail!("embedded mesh runtime exited before the console became ready")
        }
    }
}

async fn fetch_json(url: &str) -> Result<serde_json::Value> {
    let response = crate::network::local_http::local_http_client()
        .get(url)
        .send()
        .await
        .with_context(|| format!("GET {url}"))?
        .error_for_status()
        .with_context(|| format!("GET {url} returned an error status"))?;
    response
        .json::<serde_json::Value>()
        .await
        .with_context(|| format!("decode JSON from {url}"))
}

fn token_from_status(payload: &serde_json::Value) -> Option<String> {
    payload
        .get("token")
        .and_then(serde_json::Value::as_str)
        .map(ToString::to_string)
}

fn embedded_worker_stack_size() -> usize {
    std::env::var("MESH_TOKIO_STACK_SIZE")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(DEFAULT_EMBEDDED_WORKER_STACK_SIZE)
}

#[derive(Clone, Debug)]
pub struct EmbeddedChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone)]
pub struct EmbeddedServingController {
    inner: Arc<Mutex<EmbeddedServingState>>,
}

struct EmbeddedServingState {
    next_instance_id: u64,
    default_device_policy: DevicePolicy,
    /// Maps (model_ref, profile) -> served model.
    /// The compound key ensures two profiles of the same model coexist
    /// without silently replacing each other.
    models: HashMap<(String, String), Arc<EmbeddedServedModel>>,
}

struct EmbeddedServedModel {
    served: ServedModel,
    handle: Option<Arc<SkippyModelHandle>>,
}

impl Default for EmbeddedServingController {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbeddedServingController {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(EmbeddedServingState {
                next_instance_id: 1,
                default_device_policy: DevicePolicy::Auto,
                models: HashMap::new(),
            })),
        }
    }

    pub async fn chat_completion_text(
        &self,
        model: &str,
        messages: Vec<EmbeddedChatMessage>,
    ) -> Result<String> {
        let loaded = self.loaded_model(model).await?;
        let request = GenerationRequest {
            model: loaded.served.model_id.clone(),
            messages: messages
                .into_iter()
                .map(|message| GenerationMessage {
                    role: message.role,
                    content: Some(MessageContent::Text(message.content)),
                    extra: BTreeMap::new(),
                })
                .collect(),
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            n: None,
            logprobs: None,
            top_logprobs: None,
            presence_penalty: None,
            frequency_penalty: None,
            logit_bias: None,
            response_format: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            user: None,
            stop: None,
            seed: None,
            reasoning: None,
            reasoning_effort: None,
            prompt_cache_key: None,
            prompt_cache_retention: None,
            stream_options: None,
            extra: BTreeMap::new(),
            // The backend stamps the accepted request's class from its own
            // context, so an SDK caller leaves the default in place.
            request_class: Default::default(),
        };
        let handle = loaded
            .handle
            .as_ref()
            .context("model handle not available")?;
        let response = handle
            .chat_completion(request)
            .await
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        Ok(response
            .choices
            .first()
            .and_then(|choice| choice.message.content.clone())
            .unwrap_or_default())
    }

    pub async fn model_list(&self) -> Vec<(String, String)> {
        self.inner
            .lock()
            .await
            .models
            .values()
            .map(|model| {
                (
                    model.served.model_id.clone(),
                    model.served.model_ref.clone(),
                )
            })
            .collect()
    }

    async fn loaded_model(&self, model: &str) -> Result<Arc<EmbeddedServedModel>> {
        let state = self.inner.lock().await;
        state
            .models
            .values()
            .find(|loaded| {
                loaded.served.model_id == model
                    || loaded.served.model_ref == model
                    || loaded.served.instance_id.as_deref() == Some(model)
            })
            .cloned()
            .with_context(|| format!("model is not loaded for local serving: {model}"))
    }
}

impl ServingController for EmbeddedServingController {
    fn load<'a>(&'a self, request: LoadModelRequest) -> ServingFuture<'a, ServedModel> {
        Box::pin(async move {
            let model_path =
                models::resolve_model_spec_with_progress(Path::new(&request.model_ref), true)
                    .await
                    .with_context(|| format!("resolve model {}", request.model_ref))?;
            let model_id = models::model_ref_for_path(&model_path);
            let device_policy = self.effective_device_policy(&request.device_policy).await;
            reject_obvious_vram_overcommit(&model_path, &device_policy)?;
            let options = apply_device_policy(
                embedded_load_options(&model_id, &model_path),
                &device_policy,
            )?;
            let handle = tokio::task::spawn_blocking(move || SkippyModelHandle::load(options))
                .await
                .context("join embedded model load task")??;
            let capabilities = models::runtime_verified_model_capabilities(
                &model_id,
                &model_path,
                models::RuntimeMediaCapabilityEvidence::default(),
            );

            let mut state = self.inner.lock().await;
            let instance_id = format!("embedded-{}", state.next_instance_id);
            state.next_instance_id += 1;
            let model_ref = request.model_ref.clone();
            let profile = request.profile.clone();
            let served = ServedModel {
                model_ref: request.model_ref,
                profile: profile.clone(),
                model_id: model_id.clone(),
                instance_id: Some(instance_id),
                state: ServingModelState::Ready,
                backend: Some("skippy".to_string()),
                capabilities,
                context_length: Some(handle.status().ctx_size),
                error: None,
            };
            state.models.insert(
                (model_ref, profile),
                Arc::new(EmbeddedServedModel {
                    served: served.clone(),
                    handle: Some(Arc::new(handle)),
                }),
            );
            Ok(served)
        })
    }

    fn unload<'a>(&'a self, request: UnloadModelRequest) -> ServingFuture<'a, ()> {
        Box::pin(async move {
            let mut state = self.inner.lock().await;
            match request.target {
                UnloadTarget::Model(model_ref) => {
                    let key = resolve_model_unload_key(&state.models, &model_ref)?;
                    state.models.remove(&key);
                    Ok(())
                }
                UnloadTarget::Instance(instance_id) => {
                    let keys = matching_instance_unload_keys(&state.models, &instance_id);
                    match keys.as_slice() {
                        [key] => {
                            state.models.remove(key);
                            Ok(())
                        }
                        [] => {
                            anyhow::bail!("instance is not loaded for local serving: {instance_id}")
                        }
                        _ => {
                            anyhow::bail!(
                                "ambiguous instance unload target {instance_id}: matched {} loaded instances",
                                keys.len()
                            )
                        }
                    }
                }
            }
        })
    }

    fn served_models<'a>(&'a self) -> ServingFuture<'a, Vec<ServedModel>> {
        Box::pin(async move {
            Ok(self
                .inner
                .lock()
                .await
                .models
                .values()
                .map(|model| model.served.clone())
                .collect())
        })
    }

    fn status<'a>(&'a self) -> ServingFuture<'a, ServingStatus> {
        Box::pin(async move {
            let models = self.served_models().await?;
            Ok(ServingStatus {
                enabled: true,
                models,
            })
        })
    }

    fn set_device_policy<'a>(&'a self, policy: DevicePolicy) -> ServingFuture<'a, ()> {
        Box::pin(async move {
            self.inner.lock().await.default_device_policy = policy;
            Ok(())
        })
    }
}

impl EmbeddedServingController {
    async fn effective_device_policy(&self, request_policy: &DevicePolicy) -> DevicePolicy {
        match request_policy {
            DevicePolicy::Auto => self.inner.lock().await.default_device_policy.clone(),
            explicit => explicit.clone(),
        }
    }
}

fn resolve_model_unload_key(
    models: &HashMap<(String, String), Arc<EmbeddedServedModel>>,
    target: &str,
) -> Result<(String, String)> {
    let keys = matching_model_unload_keys(models, target);
    match keys.as_slice() {
        [key] => Ok(key.clone()),
        [] => anyhow::bail!("model is not loaded for local serving: {target}"),
        _ => anyhow::bail!(
            "ambiguous model unload target {target}: matched {} loaded profiles; use model#profile or an instance id",
            keys.len()
        ),
    }
}

fn matching_model_unload_keys(
    models: &HashMap<(String, String), Arc<EmbeddedServedModel>>,
    target: &str,
) -> Vec<(String, String)> {
    let (model_target, profile_target) = split_model_ref_and_profile(target);
    models
        .iter()
        .filter_map(|(key, loaded)| {
            let model_matches =
                loaded.served.model_id == model_target || loaded.served.model_ref == model_target;
            let profile_matches = profile_target
                .map(|profile| loaded.served.profile == profile)
                .unwrap_or(true);
            (model_matches && profile_matches).then(|| key.clone())
        })
        .collect()
}

fn matching_instance_unload_keys(
    models: &HashMap<(String, String), Arc<EmbeddedServedModel>>,
    instance_id: &str,
) -> Vec<(String, String)> {
    models
        .iter()
        .filter(|(_, loaded)| loaded.served.instance_id.as_deref() == Some(instance_id))
        .map(|(key, _)| key.clone())
        .collect()
}

fn split_model_ref_and_profile(model_ref: &str) -> (&str, Option<&str>) {
    if let Some(hash_pos) = model_ref.rfind('#') {
        (&model_ref[..hash_pos], Some(&model_ref[hash_pos + 1..]))
    } else {
        (model_ref, None)
    }
}

fn reject_obvious_vram_overcommit(model_path: &Path, policy: &DevicePolicy) -> Result<()> {
    if matches!(policy, DevicePolicy::Cpu) {
        return Ok(());
    }
    let survey = hardware::query(&[Metric::GpuFacts]);
    let total_vram_bytes = survey.gpus.iter().map(|gpu| gpu.vram_bytes).sum::<u64>();
    if total_vram_bytes == 0 {
        return Ok(());
    }
    let model_size_bytes = std::fs::metadata(model_path)
        .with_context(|| format!("read model metadata {}", model_path.display()))?
        .len();
    anyhow::ensure!(
        model_size_bytes <= total_vram_bytes,
        "model file is larger than detected total GPU VRAM: model={} bytes, vram={} bytes",
        model_size_bytes,
        total_vram_bytes
    );
    Ok(())
}

/// Options for one embedded model.
///
/// `for_direct_gguf` assumes native MTP. A model without its own MTP heads gains
/// nothing from that, and concurrent requests lose decode batching. So decide by
/// the model, like the default of ordinary serving.
fn embedded_load_options(model_id: &str, model_path: &Path) -> SkippyModelLoadOptions {
    let mut options = SkippyModelLoadOptions::for_direct_gguf(model_id, model_path);
    options.native_mtp_enabled = skippy_model_artifact::gguf::supports_native_mtp(model_path);
    options
}

fn apply_device_policy(
    mut options: SkippyModelLoadOptions,
    policy: &DevicePolicy,
) -> Result<SkippyModelLoadOptions> {
    match policy {
        DevicePolicy::Auto => Ok(options),
        DevicePolicy::Cpu => {
            options.n_gpu_layers = 0;
            Ok(options)
        }
        DevicePolicy::Gpu { device_ids } => {
            if device_ids.is_empty() {
                return Ok(options);
            }
            anyhow::ensure!(
                device_ids.len() == 1,
                "embedded serving can pin one GPU per loaded model; got {} device ids",
                device_ids.len()
            );
            let survey = hardware::query(&[Metric::GpuFacts]);
            let gpu =
                hardware::resolve_pinned_gpu_strict(Some(device_ids[0].as_str()), &survey.gpus)
                    .with_context(|| {
                        format!(
                            "resolve requested serving GPU '{}' from local hardware",
                            device_ids[0]
                        )
                    })?;
            let backend_device = gpu.backend_device.clone().with_context(|| {
                format!(
                    "requested serving GPU '{}' has no backend device name",
                    device_ids[0]
                )
            })?;
            Ok(options.with_selected_device(SkippyDeviceDescriptor {
                backend_device,
                stable_id: gpu.stable_id.clone(),
                index: Some(gpu.index),
                vram_bytes: Some(gpu.vram_bytes),
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[tokio::test]
    async fn explicit_load_policy_overrides_stored_default() {
        let controller = EmbeddedServingController::new();
        controller
            .set_device_policy(DevicePolicy::Cpu)
            .await
            .unwrap();

        assert_eq!(
            controller
                .effective_device_policy(&DevicePolicy::Gpu {
                    device_ids: vec!["metal:0".to_string()],
                })
                .await,
            DevicePolicy::Gpu {
                device_ids: vec!["metal:0".to_string()],
            }
        );
    }

    #[tokio::test]
    async fn auto_load_policy_uses_stored_default() {
        let controller = EmbeddedServingController::new();
        controller
            .set_device_policy(DevicePolicy::Cpu)
            .await
            .unwrap();

        assert_eq!(
            controller
                .effective_device_policy(&DevicePolicy::Auto)
                .await,
            DevicePolicy::Cpu
        );
    }

    /// Native MTP keeps concurrent requests out of decode batches, so only a model
    /// with MTP heads may switch it on.
    #[test]
    fn embedded_native_mtp_follows_the_model() {
        for mtp_layers in [0, 1] {
            let package = tempfile::tempdir().unwrap();
            crate::inference::skippy::write_test_package_v2_fixture_with_layers(
                package.path(),
                "fixture/model",
                &[("payload", "shared/payload.gguf", "blk.0.weight")],
                2,
                mtp_layers,
            )
            .unwrap();
            let model_path = package.path().join("shared/metadata.gguf");

            let options = embedded_load_options("fixture/model", &model_path);

            assert_eq!(options.native_mtp_enabled, mtp_layers > 0);
        }
    }

    #[test]
    fn cpu_policy_forces_cpu_only_runtime_load() {
        let options =
            apply_device_policy(test_load_options(), &DevicePolicy::Cpu).expect("cpu policy");

        assert_eq!(options.n_gpu_layers, 0);
        assert!(options.selected_device.is_none());
    }

    #[test]
    fn multi_gpu_policy_is_rejected_instead_of_ignored() {
        let err = apply_device_policy(
            test_load_options(),
            &DevicePolicy::Gpu {
                device_ids: vec!["metal:0".to_string(), "metal:1".to_string()],
            },
        )
        .expect_err("multi-gpu policy should be rejected");

        assert!(
            err.to_string().contains("can pin one GPU per loaded model"),
            "{err}"
        );
    }

    #[test]
    fn embedded_serve_config_maps_to_runtime_surface() {
        let config = EmbeddedMeshNodeConfig::builder()
            .model("Qwen3-8B-Q4_K_M")
            .mesh_name("sprout")
            .api_port(19337)
            .console_port(13131)
            .max_vram_gb(3.0)
            .iroh_relay("https://relay.example")
            .iroh_relay_auth("https://relay.example", "token")
            .disable_iroh_relays(true)
            .nostr_relay("wss://nostr.example")
            .bind_port(17777)
            .owner_key("/tmp/sprout-owner.json")
            .owner_required(true)
            .node_label("sprout-desktop")
            .trust_policy(EmbeddedTrustPolicy::RequireOwned)
            .trust_owner("owner-a")
            .trust_owner("owner-b")
            .min_node_version("0.65.0")
            .require_signed_gossip(true)
            .signed_join_tokens(true)
            .build();
        let options = embedded_runtime_options(&config, None);

        assert_eq!(options.mode, crate::runtime::EmbeddedRuntimeMode::Serve);
        assert_eq!(options.models, vec!["Qwen3-8B-Q4_K_M".to_string()]);
        assert_eq!(options.api_port, 19337);
        assert_eq!(options.console_port, 13131);
        assert_eq!(options.mesh_name.as_deref(), Some("sprout"));
        assert_eq!(options.max_vram_gb, Some(3.0));
        assert_embedded_runtime_network_options(&options);
        assert_embedded_runtime_admission_options(&options);
        assert_eq!(options.log_format, mesh_llm_events::LogFormat::Json);
        assert!(options.headless);
    }

    fn assert_embedded_runtime_network_options(options: &crate::runtime::EmbeddedRuntimeOptions) {
        assert_eq!(options.relay, vec!["https://relay.example".to_string()]);
        assert_eq!(
            options.relay_auth,
            vec![("https://relay.example".to_string(), "token".to_string())]
        );
        assert!(options.disable_iroh_relays);
        assert_eq!(options.nostr_relay, vec!["wss://nostr.example".to_string()]);
        assert_eq!(options.bind_port, Some(17777));
    }

    fn assert_embedded_runtime_admission_options(options: &crate::runtime::EmbeddedRuntimeOptions) {
        assert_eq!(
            options.owner_key.as_deref(),
            Some(std::path::Path::new("/tmp/sprout-owner.json"))
        );
        assert!(options.owner_required);
        assert_eq!(options.node_label.as_deref(), Some("sprout-desktop"));
        assert_eq!(
            options.trust_policy,
            Some(crate::crypto::TrustPolicy::RequireOwned)
        );
        assert_eq!(options.trust_owner, vec!["owner-a", "owner-b"]);
        assert_eq!(
            options.mesh_requirements.min_node_version.as_deref(),
            Some("0.65.0")
        );
        assert_eq!(options.mesh_requirements.min_protocol_version, Some(1));
        assert!(!options.mesh_requirements.require_release_attestation);
        assert!(options.mesh_requirements.require_signed_gossip);
    }

    #[test]
    fn signed_join_tokens_sets_genesis_requirement_without_lowering_existing_bound() {
        let config = EmbeddedMeshNodeConfig::builder()
            .signed_join_tokens(true)
            .build();
        assert_eq!(
            config.admission.mesh_requirements.min_protocol_version,
            Some(SIGNED_JOIN_TOKEN_MIN_PROTOCOL_VERSION)
        );

        let config = EmbeddedMeshNodeConfig::builder()
            .min_protocol_version(2)
            .signed_join_tokens(true)
            .build();
        assert_eq!(
            config.admission.mesh_requirements.min_protocol_version,
            Some(2)
        );
    }

    #[test]
    fn embedded_client_config_maps_to_auto_join_runtime_surface() {
        let config = EmbeddedMeshNodeConfig::builder()
            .client()
            .join_token("mesh-test-token")
            .auto_join(true)
            .api_port(29337)
            .console_port(23131)
            .discovery_mode(EmbeddedMeshDiscoveryMode::Mdns)
            .listen_all(true)
            .enumerate_host(false)
            .console_ui(true)
            .build();
        let options = embedded_runtime_options(&config, None);

        assert_eq!(options.mode, crate::runtime::EmbeddedRuntimeMode::Client);
        assert_eq!(options.join, vec!["mesh-test-token".to_string()]);
        assert!(options.auto);
        assert!(options.models.is_empty());
        assert_eq!(options.api_port, 29337);
        assert_eq!(options.console_port, 23131);
        assert_eq!(
            options.discovery_mode,
            crate::runtime::EmbeddedRuntimeDiscoveryMode::Mdns
        );
        assert!(options.listen_all);
        assert!(!options.enumerate_host);
        assert!(!options.headless);
    }

    #[test]
    fn embedded_serve_only_config_retains_serving_runtime() {
        let config = EmbeddedMeshNodeConfig::builder()
            .serve_only()
            .model("Qwen3-8B-Q4_K_M")
            .build();
        let options = embedded_runtime_options(&config, None);

        assert_eq!(options.mode, crate::runtime::EmbeddedRuntimeMode::Serve);
        assert_eq!(options.models, vec!["Qwen3-8B-Q4_K_M".to_string()]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "opens localhost mesh runtime sockets"]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn embedded_client_start_stop_exposes_local_status() {
        let api_port = free_local_port();
        let console_port = free_local_port();
        let handle = start_embedded_serve(EmbeddedServeConfig {
            mode: EmbeddedMeshNodeMode::Client,
            api_port,
            console_port,
            startup_timeout: Duration::from_secs(15),
            ..EmbeddedServeConfig::default()
        })
        .await
        .expect("start embedded mesh client");

        let status = handle.status().await.expect("embedded status");
        assert_eq!(
            status.api_base_url,
            format!("http://127.0.0.1:{api_port}/v1")
        );
        assert_eq!(
            status.console_url,
            format!("http://127.0.0.1:{console_port}")
        );
        assert!(status.payload.is_object());

        handle.stop().await.expect("stop embedded mesh client");
    }

    /// Regression test for issue #2147: embedded startup must not report
    /// readiness from a console served by a foreign process on the requested
    /// console port. A stub HTTP server answering `/api/status` with a token
    /// must not make `start_embedded_serve` return a successful handle whose
    /// advertised `invite_token` belongs to that foreign instance.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial_test::serial]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn embedded_startup_rejects_foreign_console_on_requested_port() {
        let _data_dir = IsolatedDataDir::new();
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let stub_body = r#"{"token":"foreign-stub-token"}"#;
        let stub = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind foreign stub console");
        let console_port = stub.local_addr().expect("foreign stub local addr").port();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = stub.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    // Drain the request head, then answer with the foreign token.
                    let mut request = [0u8; 1024];
                    let _ = socket.read(&mut request).await;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        stub_body.len(),
                        stub_body
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });

        let keystore_dir = tempfile::tempdir().expect("isolated owner keystore");
        let api_port = free_local_port();
        let startup = start_embedded_serve(EmbeddedServeConfig {
            mode: EmbeddedMeshNodeMode::Client,
            admission: EmbeddedMeshAdmissionConfig {
                owner_key: Some(keystore_dir.path().join("owner-keystore.json")),
                ..EmbeddedMeshAdmissionConfig::default()
            },
            api_port,
            console_port,
            startup_timeout: Duration::from_secs(5),
            ..EmbeddedServeConfig::default()
        })
        .await;

        if let Ok(handle) = startup {
            let observed_token = handle.invite_token().unwrap_or("<none>").to_string();
            let observed_console = handle.console_url().to_string();
            // Clean up before failing so the test process does not hang.
            let _ = handle.stop().await;
            panic!(
                "embedded startup reported ready from a foreign console at {observed_console} with invite_token = {observed_token:?} (issue #2147)"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial_test::serial]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn embedded_startup_fails_when_api_port_is_occupied() {
        let _data_dir = IsolatedDataDir::new();
        let keystore_dir = tempfile::tempdir().expect("isolated owner keystore");
        let api_stub = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind api port occupier");
        let api_port = api_stub.local_addr().expect("occupier local addr").port();
        let console_port = free_local_port();

        let startup = start_embedded_serve(EmbeddedServeConfig {
            mode: EmbeddedMeshNodeMode::Client,
            admission: EmbeddedMeshAdmissionConfig {
                owner_key: Some(keystore_dir.path().join("owner-keystore.json")),
                ..EmbeddedMeshAdmissionConfig::default()
            },
            api_port,
            console_port,
            startup_timeout: Duration::from_secs(30),
            ..EmbeddedServeConfig::default()
        })
        .await;

        drop(api_stub);
        let error = match startup {
            Ok(handle) => {
                let _ = handle.stop().await;
                panic!("embedded startup must fail when the API port is already occupied");
            }
            Err(error) => error,
        };
        let message = format!("{error:#}");
        assert!(
            !message.contains("waiting for embedded mesh runtime thread to exit"),
            "startup failure must stop and join the worker thread, not time out: {message}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial_test::serial]
    #[serial_test::serial(runtime_event_engine_state)]
    #[ignore = "opens localhost mesh runtime sockets"]
    async fn embedded_startup_reports_ready_from_in_process_worker() {
        let _data_dir = IsolatedDataDir::new();
        let keystore_dir = tempfile::tempdir().expect("isolated owner keystore");
        let api_port = free_local_port();
        let console_port = free_local_port();
        let handle = start_embedded_serve(EmbeddedServeConfig {
            mode: EmbeddedMeshNodeMode::Client,
            admission: EmbeddedMeshAdmissionConfig {
                owner_key: Some(keystore_dir.path().join("owner-keystore.json")),
                ..EmbeddedMeshAdmissionConfig::default()
            },
            api_port,
            console_port,
            startup_timeout: Duration::from_secs(30),
            // Local only, as the sibling lifecycle tests are: without network,
            // the relay probes' DNS lookups keep the worker past its 5 s join.
            discovery_mode: EmbeddedMeshDiscoveryMode::Mdns,
            disable_iroh_relays: true,
            ..EmbeddedServeConfig::default()
        })
        .await
        .expect("start embedded mesh client");

        assert!(
            handle.invite_token().is_some_and(|token| !token.is_empty()),
            "invite token must come from the in-process worker readiness signal"
        );
        assert_eq!(
            handle.api_base_url(),
            format!("http://127.0.0.1:{api_port}/v1")
        );
        assert_eq!(
            handle.console_url(),
            format!("http://127.0.0.1:{console_port}")
        );
        let status = handle.status().await.expect("embedded status");
        assert!(status.payload.is_object());

        handle.stop().await.expect("stop embedded mesh client");
    }

    /// Starts a client node that times out at once and returns the startup
    /// error with the time until the worker was stopped and joined.
    async fn stop_during_startup(relay: Option<String>) -> (String, Duration) {
        let keystore_dir = tempfile::tempdir().expect("isolated owner keystore");
        let started = Instant::now();
        let startup = start_embedded_serve(EmbeddedServeConfig {
            mode: EmbeddedMeshNodeMode::Client,
            admission: EmbeddedMeshAdmissionConfig {
                owner_key: Some(keystore_dir.path().join("owner-keystore.json")),
                ..EmbeddedMeshAdmissionConfig::default()
            },
            api_port: free_local_port(),
            console_port: free_local_port(),
            startup_timeout: Duration::from_millis(1),
            disable_iroh_relays: relay.is_none(),
            relay: relay.into_iter().collect(),
            bind_ip: Some(std::net::Ipv4Addr::LOCALHOST.into()),
            ..EmbeddedServeConfig::default()
        })
        .await;
        let elapsed = started.elapsed();
        match startup {
            Ok(handle) => {
                let _ = handle.stop().await;
                panic!(
                    "embedded startup must not report ready before its worker signals readiness"
                );
            }
            Err(error) => (format!("{error:#}"), elapsed),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial_test::serial]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn embedded_startup_timeout_does_not_wait_out_the_relay_connection() {
        let _data_dir = IsolatedDataDir::new();
        // Without relays the node skips its relay and net report waits; the
        // stop time there is this machine's baseline.
        let (_, baseline) = stop_during_startup(None).await;

        // A relay that accepts connections but never answers holds startup in
        // those waits (5 s and the net report's 3 s) on any machine.
        let relay = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let relay_url = format!("http://{}", relay.local_addr().unwrap());
        let (message, elapsed) = stop_during_startup(Some(relay_url)).await;
        drop(relay);

        assert!(
            message.contains("timed out waiting for the embedded mesh runtime to become ready"),
            "startup must end in its own timeout, not an earlier failure: {message}"
        );
        assert!(
            !message.contains("waiting for embedded mesh runtime thread to exit"),
            "a stop during the relay wait must end the worker in time: {message}"
        );
        // Either wait left running adds at least two seconds.
        assert!(
            elapsed < baseline + Duration::from_secs(2),
            "stopping took {elapsed:?}, {baseline:?} without relays"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial_test::serial]
    #[serial_test::serial(runtime_event_engine_state)]
    async fn embedded_startup_times_out_and_cleans_up_worker() {
        let _data_dir = IsolatedDataDir::new();
        let keystore_dir = tempfile::tempdir().expect("isolated owner keystore");
        let api_port = free_local_port();
        let console_port = free_local_port();
        let startup = start_embedded_serve(EmbeddedServeConfig {
            mode: EmbeddedMeshNodeMode::Client,
            admission: EmbeddedMeshAdmissionConfig {
                owner_key: Some(keystore_dir.path().join("owner-keystore.json")),
                ..EmbeddedMeshAdmissionConfig::default()
            },
            api_port,
            console_port,
            // This exercises worker cleanup, not public relay or STUN readiness.
            discovery_mode: EmbeddedMeshDiscoveryMode::Mdns,
            bind_ip: Some(std::net::Ipv4Addr::LOCALHOST.into()),
            enumerate_host: false,
            startup_timeout: Duration::from_millis(1),
            // Local only, as the lifecycle tests are: without network, the
            // relay probes' DNS lookups keep the worker past its 5 s join.
            disable_iroh_relays: true,
            ..EmbeddedServeConfig::default()
        })
        .await;

        let error = match startup {
            Ok(handle) => {
                let _ = handle.stop().await;
                panic!(
                    "embedded startup must not report ready before its worker signals readiness"
                );
            }
            Err(error) => error,
        };
        let message = format!("{error:#}");
        assert!(
            message.contains("timed out waiting for the embedded mesh runtime to become ready"),
            "startup must fail because readiness timed out: {message}"
        );
        assert!(
            !message.contains("waiting for embedded mesh runtime thread to exit"),
            "startup timeout must still stop and join the worker thread, not time out: {message}"
        );
    }

    fn make_served_model(
        model_ref: &str,
        profile: &str,
        instance_id: u64,
    ) -> Arc<EmbeddedServedModel> {
        Arc::new(EmbeddedServedModel {
            served: ServedModel {
                model_ref: model_ref.to_string(),
                profile: profile.to_string(),
                model_id: format!("{model_ref}-model-id"),
                instance_id: Some(format!("embedded-{instance_id}")),
                state: ServingModelState::Ready,
                backend: Some("skippy".to_string()),
                capabilities: ModelCapabilities::default(),
                context_length: Some(4096),
                error: None,
            },
            handle: None,
        })
    }

    #[tokio::test]
    async fn model_list_returns_both_profiles_for_same_model() {
        let controller = EmbeddedServingController::new();
        {
            let mut state = controller.inner.lock().await;
            state.models.insert(
                ("model-a".to_string(), "gaming".to_string()),
                make_served_model("model-a", "gaming", 1),
            );
            state.models.insert(
                ("model-a".to_string(), "coding".to_string()),
                make_served_model("model-a", "coding", 2),
            );
        }

        let models = controller.model_list().await;
        assert_eq!(models.len(), 2, "should return both profile entries");
        assert_eq!(models[0].1, "model-a", "model_ref matches");
        assert_eq!(models[1].1, "model-a", "both entries have same model_ref");
    }

    #[tokio::test]
    async fn served_models_returns_both_profiles() {
        let controller = EmbeddedServingController::new();
        {
            let mut state = controller.inner.lock().await;
            state.models.insert(
                ("model-a".to_string(), "gaming".to_string()),
                make_served_model("model-a", "gaming", 1),
            );
            state.models.insert(
                ("model-a".to_string(), "coding".to_string()),
                make_served_model("model-a", "coding", 2),
            );
        }

        let list = controller.served_models().await.unwrap();
        assert_eq!(list.len(), 2, "should return both profile entries");
        let profiles: Vec<&str> = list.iter().map(|m| m.profile.as_str()).collect();
        assert!(profiles.contains(&"gaming"));
        assert!(profiles.contains(&"coding"));
    }

    #[tokio::test]
    async fn unload_by_bare_model_rejects_ambiguous_profiles() {
        let controller = EmbeddedServingController::new();
        {
            let mut state = controller.inner.lock().await;
            state.models.insert(
                ("model-a".to_string(), "gaming".to_string()),
                make_served_model("model-a", "gaming", 1),
            );
            state.models.insert(
                ("model-a".to_string(), "coding".to_string()),
                make_served_model("model-a", "coding", 2),
            );
        }

        let err = controller
            .unload(UnloadModelRequest {
                target: UnloadTarget::Model("model-a".to_string()),
                options: UnloadOptions::default(),
            })
            .await
            .expect_err("bare model unload should reject ambiguous profiles");

        assert!(
            err.to_string().contains("ambiguous"),
            "error should explain ambiguity: {err}"
        );
        let remaining = controller.served_models().await.unwrap();
        assert_eq!(
            remaining.len(),
            2,
            "ambiguous bare unload must not remove an arbitrary profile"
        );
    }

    #[tokio::test]
    async fn unload_by_profile_qualified_model_removes_only_target_profile() {
        let controller = EmbeddedServingController::new();
        {
            let mut state = controller.inner.lock().await;
            state.models.insert(
                ("model-a".to_string(), "gaming".to_string()),
                make_served_model("model-a", "gaming", 1),
            );
            state.models.insert(
                ("model-a".to_string(), "coding".to_string()),
                make_served_model("model-a", "coding", 2),
            );
        }

        controller
            .unload(UnloadModelRequest {
                target: UnloadTarget::Model("model-a#gaming".to_string()),
                options: UnloadOptions::default(),
            })
            .await
            .expect("unload gaming profile");

        let remaining = controller.served_models().await.unwrap();
        assert_eq!(remaining.len(), 1, "one entry should remain");
        assert_eq!(
            remaining[0].profile.as_str(),
            "coding",
            "coding profile should survive"
        );
    }

    #[tokio::test]
    async fn unload_by_instance_id_removes_only_target_entry() {
        let controller = EmbeddedServingController::new();
        {
            let mut state = controller.inner.lock().await;
            state.models.insert(
                ("model-a".to_string(), "gaming".to_string()),
                make_served_model("model-a", "gaming", 1),
            );
            state.models.insert(
                ("model-a".to_string(), "coding".to_string()),
                make_served_model("model-a", "coding", 2),
            );
        }

        controller
            .unload(UnloadModelRequest {
                target: UnloadTarget::Instance("embedded-1".to_string()),
                options: UnloadOptions::default(),
            })
            .await
            .expect("unload gaming profile");

        let remaining = controller.served_models().await.unwrap();
        assert_eq!(remaining.len(), 1, "one entry should remain");
        assert_eq!(
            remaining[0].profile.as_str(),
            "coding",
            "coding profile should survive"
        );
    }

    fn test_load_options() -> SkippyModelLoadOptions {
        SkippyModelLoadOptions::for_direct_gguf("test-model", PathBuf::from("/tmp/test.gguf"))
    }

    /// Points `MESH_LLM_DATA_DIR`, and with it the embedded runtime's log
    /// store, at a temporary directory instead of the developer's home.
    /// Callers are `#[serial]`.
    struct IsolatedDataDir {
        _root: tempfile::TempDir,
        previous: Option<std::ffi::OsString>,
    }

    impl IsolatedDataDir {
        fn new() -> Self {
            let root = tempfile::tempdir().expect("isolated data dir");
            let previous = std::env::var_os("MESH_LLM_DATA_DIR");
            // SAFETY: callers are `#[serial]`, and Drop restores the previous value.
            unsafe { std::env::set_var("MESH_LLM_DATA_DIR", root.path()) };
            Self {
                _root: root,
                previous,
            }
        }
    }

    impl Drop for IsolatedDataDir {
        fn drop(&mut self) {
            match self.previous.take() {
                // SAFETY: callers are `#[serial]`; this restores the value `new` replaced.
                Some(value) => unsafe { std::env::set_var("MESH_LLM_DATA_DIR", value) },
                // SAFETY: callers are `#[serial]`; this restores the value `new` replaced.
                None => unsafe { std::env::remove_var("MESH_LLM_DATA_DIR") },
            }
        }
    }

    fn free_local_port() -> u16 {
        std::net::TcpListener::bind(("127.0.0.1", 0))
            .expect("bind local port")
            .local_addr()
            .expect("local addr")
            .port()
    }
}
