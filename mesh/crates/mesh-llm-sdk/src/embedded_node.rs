use std::net::IpAddr;
use std::path::PathBuf;
use std::time::Duration;

use crate::task::{TaskError, TaskRequest, TaskResponse, TaskRouting};

pub use mesh_llm_embedded_runtime::{
    EmbeddedMeshAdmissionConfig, EmbeddedMeshDiscoveryMode, EmbeddedMeshHttpConfig,
    EmbeddedMeshLogFormat, EmbeddedMeshNetworkConfig, EmbeddedMeshNodeConfig, EmbeddedMeshNodeMode,
    EmbeddedMeshRequirementsConfig, EmbeddedMeshServingConfig, EmbeddedMeshStorageConfig,
    EmbeddedTrustPolicy, MeshMembershipConfig, MeshMembershipStatus,
    SIGNED_JOIN_TOKEN_MIN_PROTOCOL_VERSION,
};

pub type MeshNodeStatus = mesh_llm_embedded_runtime::EmbeddedMeshNodeStatus;

/// Editable in-memory configuration for an embedded Mesh node.
#[derive(Clone, Debug, Default)]
pub struct MeshNodeConfig(mesh_llm_embedded_runtime::EmbeddedMeshConfigDocument);

impl MeshNodeConfig {
    /// Creates an empty in-memory config using the Mesh and SDK defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parses `[sdk]` options and the standard Mesh tables from memory.
    /// The effective Mesh configuration is validated when the node starts.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid TOML or invalid SDK options.
    pub fn from_toml(raw: &str) -> anyhow::Result<Self> {
        mesh_llm_embedded_runtime::EmbeddedMeshConfigDocument::from_toml(raw).map(Self)
    }

    /// Reads the complete native startup options and optional `mesh` settings
    /// from the same configuration object used by the platform SDKs.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid JSON or invalid SDK startup options.
    pub fn from_json(raw: &str) -> anyhow::Result<Self> {
        mesh_llm_embedded_runtime::EmbeddedMeshConfigDocument::from_json(raw).map(Self)
    }

    /// Edits Mesh settings before startup, including models, plugins, and runtime options.
    pub fn mesh_mut(&mut self) -> &mut mesh_llm_embedded_runtime::config::MeshConfig {
        self.0.mesh_mut()
    }

    /// Edits models, plugins, and other settings through the Mesh config editor.
    /// The edit is committed when the closure succeeds.
    ///
    /// # Errors
    ///
    /// Returns the error reported by the closure.
    pub fn edit_mesh(
        &mut self,
        edit: impl FnOnce(&mut mesh_llm_embedded_runtime::config::ConfigEditor) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        self.0.edit_mesh(edit)
    }

    /// Configures node startup. Subsequent builder calls override existing startup options.
    pub fn into_builder(self) -> MeshNodeBuilder {
        MeshNodeBuilder {
            inner: self.0.into_builder(),
        }
    }
}

pub struct MeshNode {
    handle: mesh_llm_embedded_runtime::EmbeddedMeshNodeHandle,
    mode: EmbeddedMeshNodeMode,
}

impl MeshNode {
    pub fn builder() -> MeshNodeBuilder {
        MeshNodeBuilder::default()
    }

    pub fn api_base_url(&self) -> &str {
        self.handle.api_base_url()
    }

    pub fn console_url(&self) -> &str {
        self.handle.console_url()
    }

    pub fn invite_token(&self) -> Option<&str> {
        self.handle.invite_token()
    }

    pub fn mode(&self) -> &EmbeddedMeshNodeMode {
        &self.mode
    }

    /// Native discovery of all workloads advertised in this node's primary mesh.
    pub fn models(&self) -> crate::models::ModelCatalog<'_> {
        crate::models::ModelCatalog {
            handle: &self.handle,
        }
    }

    pub fn openai_client(&self) -> anyhow::Result<OpenAiClient> {
        anyhow::ensure!(
            self.mode.allows_client_inference(),
            "client inference is disabled for a serve-only node"
        );
        Ok(OpenAiClient::new(self.api_base_url()))
    }

    /// Starts in-process transcription with a locally loaded speech model.
    /// Remote-only models are rejected; use [`crate::live_transcription::LiveTranscription::start`]
    /// explicitly when a network session is needed.
    pub async fn start_live_transcription(
        &self,
        options: crate::live_transcription::LiveTranscriptionOptions,
    ) -> anyhow::Result<crate::live_transcription::LiveTranscription> {
        anyhow::ensure!(
            self.mode.allows_client_inference(),
            "client inference is disabled for a serve-only node"
        );
        crate::live_transcription::LiveTranscription::start_native(&self.handle, options).await
    }

    pub async fn status(&self) -> anyhow::Result<MeshNodeStatus> {
        self.handle.status().await
    }

    /// Latest local lane and context budgets, read in process. Unknown,
    /// unsupported or incomplete observations return `None`; a stopped node
    /// returns an error. See [`crate::capacity::LaneCapacity`] for freshness.
    pub fn runtime_capacity(
        &self,
        model: &str,
    ) -> anyhow::Result<Option<crate::capacity::LaneCapacity>> {
        self.handle.runtime_capacity(model)
    }

    /// Latest observations for local instances of an exact serving ID with available metrics.
    /// An unobserved or unsupported instance has no entry. Gauges can be absent
    /// independently. Use their capture timestamps to determine freshness.
    ///
    /// # Errors
    /// Returns an error if the embedded node is no longer running.
    pub fn runtime_metrics(
        &self,
        model: &str,
    ) -> anyhow::Result<Vec<crate::runtime_metrics::RuntimeMetrics>> {
        self.handle.runtime_metrics(model)
    }

    /// Discover local and peer models, including their advertised effort levels.
    /// Each entry retains its exact provider and serving ID. This query uses
    /// in-process mesh state, including plugin health observations, without HTTP.
    ///
    /// `MeshNode::models()` remains the paged [`crate::models::ModelCatalog`]
    /// view over every advertised workload; this method returns the native
    /// inference entries with their provider-bound targets.
    pub async fn inference_models(&self) -> anyhow::Result<Vec<crate::inference::Model>> {
        self.handle.models().await
    }

    /// Execute a non-streaming chat request against a discovered provider.
    /// Peers use native QUIC. The selected provider runs built-in models in
    /// process and posts plugin chat requests to the plugin's HTTP endpoint.
    /// The selected provider never changes.
    pub async fn chat_completion(
        &self,
        target: crate::inference::ModelTarget,
        request: crate::inference::ChatCompletionRequest,
    ) -> anyhow::Result<serde_json::Value> {
        anyhow::ensure!(
            self.mode.allows_client_inference(),
            "client inference is disabled for a serve-only node"
        );
        self.handle.chat_completion(target, request).await
    }

    /// Stream chat deltas over the same native local or mesh execution path.
    /// Dropping the returned stream cancels inference.
    pub async fn chat_completion_stream(
        &self,
        target: crate::inference::ModelTarget,
        request: crate::inference::ChatCompletionRequest,
    ) -> anyhow::Result<crate::inference::ChatCompletionStream> {
        anyhow::ensure!(
            self.mode.allows_client_inference(),
            "client inference is disabled for a serve-only node"
        );
        self.handle.chat_completion_stream(target, request).await
    }

    /// Run one typed task against the model that serves it, in process.
    ///
    /// The model is matched against the local runtime first, then against
    /// discovered peers whose descriptor advertises the operation. A model name
    /// that no provider can run, or that advertises another operation, fails
    /// with a typed [`crate::task::TaskError`] naming what it does serve.
    ///
    /// Dropping the future signals cancellation. An admitted decision keeps
    /// its slot, in-flight count and model residency until the backend returns.
    pub async fn run_task(
        &self,
        model: &str,
        request: TaskRequest,
    ) -> Result<TaskResponse, TaskError> {
        self.require_client_inference()?;
        self.handle.run_task(model, request).await
    }

    /// Run one typed task with an explicit provider routing policy.
    ///
    /// [`TaskRouting::LocalOnly`] limits execution to this node and returns
    /// [`crate::task::TaskErrorKind::ModelUnavailable`] when no local provider
    /// can run the requested operation. Local on-demand models remain eligible.
    /// A build without the `onnx-task-runtime` feature reports
    /// [`crate::task::TaskErrorKind::Unsupported`] for local-only ONNX media tasks.
    pub async fn run_task_with_routing(
        &self,
        model: &str,
        request: TaskRequest,
        routing: TaskRouting,
    ) -> Result<TaskResponse, TaskError> {
        self.require_client_inference()?;
        self.handle
            .run_task_with_routing(model, request, routing)
            .await
    }

    /// Run one typed task until `cancelled` completes.
    ///
    /// Use this to propagate a caller disconnect or a request deadline into
    /// Mesh. Cancelling signals active inference to stop. An admitted
    /// decision keeps its slot, in-flight count and model residency until the
    /// backend exits. Dropping the future also signals cancellation.
    pub async fn run_task_cancellable(
        &self,
        model: &str,
        request: TaskRequest,
        cancelled: impl std::future::Future<Output = ()> + Send,
    ) -> Result<TaskResponse, TaskError> {
        self.require_client_inference()?;
        self.handle
            .run_task_cancellable(model, request, cancelled)
            .await
    }

    /// Run one typed task with the supplied routing policy until `cancelled` resolves.
    pub async fn run_task_with_routing_cancellable(
        &self,
        model: &str,
        request: TaskRequest,
        routing: TaskRouting,
        cancelled: impl std::future::Future<Output = ()> + Send,
    ) -> Result<TaskResponse, TaskError> {
        self.require_client_inference()?;
        self.handle
            .run_task_with_routing_cancellable(model, request, routing, cancelled)
            .await
    }

    fn require_client_inference(&self) -> Result<(), TaskError> {
        if self.mode.allows_client_inference() {
            return Ok(());
        }
        Err(TaskError::unsupported(
            "client inference is disabled for a serve-only node",
        ))
    }

    pub async fn join_token(&self, token: impl Into<String>) -> anyhow::Result<()> {
        self.handle.join_token(token).await
    }

    /// Serves this node's models into a further mesh, with its own identity,
    /// owner allowlist, peers and local API port, replacing a membership of
    /// the same name. The models are not loaded again. See the crate README
    /// for what a failed replacement leaves running.
    pub async fn add_membership(
        &self,
        config: MeshMembershipConfig,
    ) -> anyhow::Result<MeshMembershipStatus> {
        self.handle.add_membership(config).await
    }

    /// Leaves a membership's mesh. Returns whether there was one by that name.
    pub async fn remove_membership(&self, name: impl Into<String>) -> anyhow::Result<bool> {
        self.handle.remove_membership(name).await
    }

    /// The running memberships, with their peers and any join failure.
    pub async fn memberships(&self) -> anyhow::Result<Vec<MeshMembershipStatus>> {
        self.handle.memberships().await
    }

    /// Prepare an owned task future for native bindings that store this node behind a lock.
    #[doc(hidden)]
    pub fn task_binding_call<F>(
        &self,
        model: String,
        request: crate::task::TaskRequest,
        routing: crate::task::TaskRouting,
        cancelled: F,
    ) -> impl std::future::Future<Output = Result<crate::task::TaskResponse, crate::task::TaskError>>
    + Send
    + 'static
    + use<F>
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let can_run = self.require_client_inference();
        let task = self
            .handle
            .task_binding_call(model, request, routing, cancelled);
        async move {
            can_run?;
            task.await
        }
    }

    pub async fn shutdown(self) -> anyhow::Result<()> {
        self.handle.stop().await
    }

    pub async fn stop(self) -> anyhow::Result<()> {
        self.shutdown().await
    }
}

#[derive(Clone, Debug, Default)]
pub struct MeshNodeBuilder {
    inner: mesh_llm_embedded_runtime::EmbeddedMeshNodeBuilder,
}

impl MeshNodeBuilder {
    /// Configure every native node setting through the same validated startup
    /// path used by the builder's individual setters.
    pub fn from_config(config: EmbeddedMeshNodeConfig) -> Self {
        Self {
            inner: mesh_llm_embedded_runtime::EmbeddedMeshNodeBuilder::from_config(config),
        }
    }

    /// Returns the node role configured on this builder.
    pub fn node_mode(&self) -> &EmbeddedMeshNodeMode {
        self.inner.node_mode()
    }

    pub fn mode(mut self, mode: EmbeddedMeshNodeMode) -> Self {
        self.inner = self.inner.mode(mode);
        self
    }

    pub fn serve(mut self) -> Self {
        self.inner = self.inner.serve();
        self
    }

    pub fn serve_only(mut self) -> Self {
        self.inner = self.inner.serve_only();
        self
    }

    pub fn client(mut self) -> Self {
        self.inner = self.inner.client();
        self
    }

    pub fn model(mut self, model_ref: impl Into<String>) -> Self {
        self.inner = self.inner.model(model_ref);
        self
    }

    pub fn models<I, S>(mut self, model_refs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner = self.inner.models(model_refs);
        self
    }

    pub fn max_vram_gb(mut self, max_vram_gb: f64) -> Self {
        self.inner = self.inner.max_vram_gb(max_vram_gb);
        self
    }

    pub fn api_port(mut self, port: u16) -> Self {
        self.inner = self.inner.api_port(port);
        self
    }

    pub fn console_port(mut self, port: u16) -> Self {
        self.inner = self.inner.console_port(port);
        self
    }

    pub fn console_ui(mut self, enabled: bool) -> Self {
        self.inner = self.inner.console_ui(enabled);
        self
    }

    pub fn join_token(mut self, token: impl Into<String>) -> Self {
        self.inner = self.inner.join_token(token);
        self
    }

    pub fn join_tokens<I, S>(mut self, tokens: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner = self.inner.join_tokens(tokens);
        self
    }

    pub fn auto_join(mut self, enabled: bool) -> Self {
        self.inner = self.inner.auto_join(enabled);
        self
    }

    pub fn auto_join_public_mesh(mut self) -> Self {
        self.inner = self
            .inner
            .auto_join(true)
            .discovery_mode(EmbeddedMeshDiscoveryMode::Nostr);
        self
    }

    pub fn discovery_mode(mut self, mode: EmbeddedMeshDiscoveryMode) -> Self {
        self.inner = self.inner.discovery_mode(mode);
        self
    }

    pub fn publish(mut self, enabled: bool) -> Self {
        self.inner = self.inner.publish(enabled);
        self
    }

    pub fn mesh_name(mut self, name: impl Into<String>) -> Self {
        self.inner = self.inner.mesh_name(name);
        self
    }

    pub fn region(mut self, region: impl Into<String>) -> Self {
        self.inner = self.inner.region(region);
        self
    }

    pub fn node_name(mut self, name: impl Into<String>) -> Self {
        self.inner = self.inner.node_name(name);
        self
    }

    pub fn iroh_relay(mut self, url: impl Into<String>) -> Self {
        self.inner = self.inner.iroh_relay(url);
        self
    }

    pub fn iroh_relays<I, S>(mut self, urls: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner = self.inner.iroh_relays(urls);
        self
    }

    pub fn iroh_relay_auth(
        mut self,
        relay_url: impl Into<String>,
        bearer_token: impl Into<String>,
    ) -> Self {
        self.inner = self.inner.iroh_relay_auth(relay_url, bearer_token);
        self
    }

    pub fn disable_iroh_relays(mut self, disabled: bool) -> Self {
        self.inner = self.inner.disable_iroh_relays(disabled);
        self
    }

    pub fn nostr_relay(mut self, url: impl Into<String>) -> Self {
        self.inner = self.inner.nostr_relay(url);
        self
    }

    pub fn nostr_relays<I, S>(mut self, urls: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner = self.inner.nostr_relays(urls);
        self
    }

    pub fn bind_ip(mut self, ip: IpAddr) -> Self {
        self.inner = self.inner.bind_ip(ip);
        self
    }

    pub fn bind_port(mut self, port: u16) -> Self {
        self.inner = self.inner.bind_port(port);
        self
    }

    pub fn listen_all(mut self, enabled: bool) -> Self {
        self.inner = self.inner.listen_all(enabled);
        self
    }

    pub fn enumerate_host(mut self, enabled: bool) -> Self {
        self.inner = self.inner.enumerate_host(enabled);
        self
    }

    pub fn owner_key(mut self, path: impl Into<PathBuf>) -> Self {
        self.inner = self.inner.owner_key(path);
        self
    }

    pub fn owner_required(mut self, required: bool) -> Self {
        self.inner = self.inner.owner_required(required);
        self
    }

    pub fn node_label(mut self, label: impl Into<String>) -> Self {
        self.inner = self.inner.node_label(label);
        self
    }

    pub fn trust_policy(mut self, policy: EmbeddedTrustPolicy) -> Self {
        self.inner = self.inner.trust_policy(policy);
        self
    }

    pub fn trust_owner(mut self, owner_id: impl Into<String>) -> Self {
        self.inner = self.inner.trust_owner(owner_id);
        self
    }

    pub fn trust_owners<I, S>(mut self, owner_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner = self.inner.trust_owners(owner_ids);
        self
    }

    pub fn min_node_version(mut self, version: impl Into<String>) -> Self {
        self.inner = self.inner.min_node_version(version);
        self
    }

    pub fn max_node_version(mut self, version: impl Into<String>) -> Self {
        self.inner = self.inner.max_node_version(version);
        self
    }

    pub fn min_protocol_version(mut self, version: u32) -> Self {
        self.inner = self.inner.min_protocol_version(version);
        self
    }

    pub fn signed_join_tokens(mut self, enabled: bool) -> Self {
        self.inner = self.inner.signed_join_tokens(enabled);
        self
    }

    pub fn max_protocol_version(mut self, version: u32) -> Self {
        self.inner = self.inner.max_protocol_version(version);
        self
    }

    pub fn require_release_attestation(mut self, required: bool) -> Self {
        self.inner = self.inner.require_release_attestation(required);
        self
    }

    /// Require origin signatures for relayed records in a newly created mesh.
    pub fn require_signed_gossip(mut self, required: bool) -> Self {
        self.inner = self.inner.require_signed_gossip(required);
        self
    }

    pub fn release_signer_key(mut self, key: impl Into<String>) -> Self {
        self.inner = self.inner.release_signer_key(key);
        self
    }

    pub fn release_signer_keys<I, S>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner = self.inner.release_signer_keys(keys);
        self
    }

    pub fn config_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.inner = self.inner.config_path(path);
        self
    }

    /// Sets the directory for durable state used by in-memory configuration.
    pub fn state_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.inner = self.inner.state_dir(path);
        self
    }

    pub fn isolated_config(mut self, enabled: bool) -> Self {
        self.inner = self.inner.isolated_config(enabled);
        self
    }

    pub fn log_format(mut self, format: EmbeddedMeshLogFormat) -> Self {
        self.inner = self.inner.log_format(format);
        self
    }

    pub fn startup_timeout(mut self, timeout: Duration) -> Self {
        self.inner = self.inner.startup_timeout(timeout);
        self
    }

    pub fn build(self) -> EmbeddedMeshNodeConfig {
        self.inner.build()
    }

    pub async fn start(self) -> anyhow::Result<MeshNode> {
        let config = self.build();
        let mode = config.mode.clone();
        let handle = mesh_llm_embedded_runtime::start_embedded_node(config).await?;
        Ok(MeshNode { handle, mode })
    }
}

/// Client for the embedded node's OpenAI-compatible API on 127.0.0.1.
#[derive(Clone)]
pub struct OpenAiClient {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl OpenAiClient {
    /// `base_url` is the embedded node's own API on 127.0.0.1. Without a CA
    /// bundle the default client can't be built, so fall back to one without
    /// TLS roots (as plugin health probes do), which is all that API needs.
    /// Bypass system proxies and redirects so loopback requests always stay
    /// local.
    pub(crate) fn new(base_url: impl Into<String>) -> Self {
        let loopback_builder = || {
            reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
        };
        let http = loopback_builder()
            .build()
            .or_else(|_| loopback_builder().tls_certs_only([]).build())
            .expect("a client without TLS roots builds");
        Self {
            http,
            base_url: base_url.into(),
            api_key: "mesh".to_string(),
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = api_key.into();
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn http_client(&self) -> &reqwest::Client {
        &self.http
    }

    /// Send a request, returning a typed error for a non-success provider response.
    pub async fn request(
        &self,
        path: &str,
        body_json: String,
    ) -> anyhow::Result<RawOpenAiResponse> {
        self.request_raw(path, body_json).await?.error_for_status()
    }

    /// Send a request and preserve provider status, content type and body unchanged.
    pub async fn request_raw(
        &self,
        path: &str,
        body_json: String,
    ) -> anyhow::Result<RawOpenAiResponse> {
        let response = self
            .post_request(path, body_json)
            .timeout(Duration::from_secs(120))
            .send()
            .await?;
        let status_code = response.status().as_u16();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(ToString::to_string);
        let body = response.text().await?;
        Ok(RawOpenAiResponse {
            status_code,
            content_type,
            body,
        })
    }

    /// Start a stream, rejecting unsuccessful provider responses before yielding it.
    pub async fn stream(&self, path: &str, body_json: String) -> anyhow::Result<reqwest::Response> {
        let response = self.stream_raw(path, body_json).await?;
        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(ToString::to_string);
            return Err(OpenAiRequestError {
                status_code,
                content_type,
                body: response.text().await?,
            }
            .into());
        }
        Ok(response)
    }

    /// Start a stream while preserving non-success responses for explicit handling.
    pub async fn stream_raw(
        &self,
        path: &str,
        body_json: String,
    ) -> anyhow::Result<reqwest::Response> {
        // Bound the header wait without limiting the lifetime of the response body.
        Ok(tokio::time::timeout(
            Duration::from_secs(120),
            self.post_request(path, body_json).send(),
        )
        .await??)
    }

    fn post_request(&self, path: &str, body_json: String) -> reqwest::RequestBuilder {
        self.http
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body_json)
    }

    pub(crate) fn document_request(
        &self,
        form: reqwest::multipart::Form,
    ) -> reqwest::RequestBuilder {
        self.http
            .post(format!(
                "{}/mesh/v1/documents/ocr",
                self.base_url.trim_end_matches('/').trim_end_matches("/v1")
            ))
            .bearer_auth(&self.api_key)
            .multipart(form)
    }

    /// Starts live transcription against this client's node; see
    /// [`crate::live_transcription`].
    pub async fn start_live_transcription(
        &self,
        options: crate::live_transcription::LiveTranscriptionOptions,
    ) -> anyhow::Result<crate::live_transcription::LiveTranscription> {
        crate::live_transcription::LiveTranscription::start_with_api_key(
            &self.base_url,
            Some(&self.api_key),
            options,
        )
        .await
    }

    pub async fn models(&self) -> anyhow::Result<serde_json::Value> {
        self.get_json("models").await
    }

    pub async fn chat_completions(
        &self,
        body: impl serde::Serialize,
    ) -> anyhow::Result<serde_json::Value> {
        self.post_json("chat/completions", body).await
    }

    pub async fn responses(
        &self,
        body: impl serde::Serialize,
    ) -> anyhow::Result<serde_json::Value> {
        self.post_json("responses", body).await
    }

    async fn get_json(&self, path: &str) -> anyhow::Result<serde_json::Value> {
        let response = self
            .http
            .get(self.url(path))
            .bearer_auth(&self.api_key)
            .send()
            .await?
            .error_for_status()?;
        Ok(response.json().await?)
    }

    async fn post_json(
        &self,
        path: &str,
        body: impl serde::Serialize,
    ) -> anyhow::Result<serde_json::Value> {
        let response = self
            .http
            .post(self.url(path))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await?
            .error_for_status()?;
        Ok(response.json().await?)
    }

    fn url(&self, path: &str) -> String {
        let path = path.trim_start_matches('/');
        let path = path.strip_prefix("v1/").unwrap_or(path);
        format!("{}/{}", self.base_url.trim_end_matches('/'), path)
    }
}

pub struct RawOpenAiResponse {
    pub status_code: u16,
    pub content_type: Option<String>,
    pub body: String,
}

/// A checked inference request failed; provider response metadata is preserved.
#[derive(Debug)]
pub struct OpenAiRequestError {
    pub status_code: u16,
    pub content_type: Option<String>,
    pub body: String,
}

impl std::fmt::Display for OpenAiRequestError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "OpenAI request failed with HTTP {}: {}",
            self.status_code, self.body
        )
    }
}

impl std::error::Error for OpenAiRequestError {}

impl RawOpenAiResponse {
    /// Return this response when successful, or an error containing provider status/body.
    ///
    /// Explicit raw inference calls preserve provider responses. This helper
    /// applies the same status check as the default checked SDK methods.
    ///
    /// # Errors
    /// Returns an error for a status outside the HTTP success range.
    pub fn error_for_status(self) -> anyhow::Result<Self> {
        if !(200..300).contains(&self.status_code) {
            return Err(OpenAiRequestError {
                status_code: self.status_code,
                content_type: self.content_type,
                body: self.body,
            }
            .into());
        }
        Ok(self)
    }
}

pub struct SseFrame {
    pub event_type: Option<String>,
    pub data: String,
    pub raw: String,
}

#[derive(Default)]
pub struct SseDecoder {
    buffer: Vec<u8>,
    scan_offset: usize,
}

impl SseDecoder {
    pub fn push(&mut self, chunk: &[u8]) -> anyhow::Result<Vec<SseFrame>> {
        const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;
        self.buffer.extend_from_slice(chunk);
        let mut frames = Vec::new();
        // A CRLF terminator may begin three bytes before the previous chunk ended.
        while let Some(end) = sse_frame_end(&self.buffer, self.scan_offset.saturating_sub(3)) {
            anyhow::ensure!(end <= MAX_FRAME_BYTES, "SSE frame exceeds 8 MiB");
            let raw = self.buffer.drain(..end).collect::<Vec<_>>();
            self.scan_offset = 0;
            if let Some(frame) = parse_sse_frame(raw)? {
                frames.push(frame);
            }
        }
        self.scan_offset = self.buffer.len();
        anyhow::ensure!(
            self.buffer.len() <= MAX_FRAME_BYTES,
            "SSE frame exceeds 8 MiB"
        );
        Ok(frames)
    }

    pub fn finish(&mut self) -> anyhow::Result<Option<SseFrame>> {
        if self.buffer.is_empty() {
            return Ok(None);
        }
        self.scan_offset = 0;
        parse_sse_frame(std::mem::take(&mut self.buffer))
    }
}

fn sse_frame_end(buffer: &[u8], start: usize) -> Option<usize> {
    let unscanned = &buffer[start..];
    let lf = unscanned
        .windows(2)
        .position(|window| window == b"\n\n")
        .map(|index| start + index + 2);
    let crlf = unscanned
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| start + index + 4);
    match (lf, crlf) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(end), None) | (None, Some(end)) => Some(end),
        (None, None) => None,
    }
}

fn parse_sse_frame(raw: Vec<u8>) -> anyhow::Result<Option<SseFrame>> {
    let raw = String::from_utf8(raw)?;
    let mut data = Vec::new();
    let mut event_type = None;
    // Resume metadata (`id:` and `retry:`) is ignored; frames without `data:` are dropped.
    for line in raw.lines().map(|line| line.trim_end_matches('\r')) {
        if let Some(value) = line.strip_prefix("data:") {
            data.push(value.strip_prefix(' ').unwrap_or(value).to_string());
        } else if let Some(value) = line.strip_prefix("event:") {
            event_type = Some(value.trim().to_string());
        }
    }
    if data.is_empty() {
        return Ok(None);
    }
    Ok(Some(SseFrame {
        event_type,
        data: data.join("\n"),
        raw,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_from_an_empty_config_in_memory() {
        let mut config = MeshNodeConfig::new();
        assert!(config.mesh_mut().models.is_empty());
        config.mesh_mut().gpu.parallel = Some(2);

        let config = config
            .into_builder()
            .serve_only()
            .model("local.gguf")
            .disable_iroh_relays(true)
            .build();
        assert_eq!(config.mode, EmbeddedMeshNodeMode::ServeOnly);
        assert_eq!(config.serving.models, ["local.gguf"]);
        assert!(config.network.disable_iroh_relays);
        assert!(config.storage.config_path.is_none());
        assert!(config.storage.mesh_config.is_some());
    }

    #[test]
    fn edits_plugins_from_rust_and_rolls_back_a_failed_edit() {
        let mut config = MeshNodeConfig::new();
        config
            .edit_mesh(|mesh| {
                mesh.upsert_external_plugin("example", "mesh-example", ["--stdio"])?;
                mesh.upsert_plugin("example")?
                    .optional(true)
                    .set_setting("limit", 4_i64);
                Ok(())
            })
            .unwrap();
        let failed = config.edit_mesh(|mesh| {
            mesh.disable_plugin("example")?;
            mesh.upsert_plugin("")?;
            Ok(())
        });
        assert!(failed.is_err());
        let plugin = &config.mesh_mut().plugins[0];
        assert_eq!(plugin.enabled, Some(true));
        assert_eq!(plugin.command.as_deref(), Some("mesh-example"));
        assert_eq!(plugin.args, ["--stdio"]);
        assert!(plugin.startup.optional);
        assert_eq!(plugin.settings["limit"].as_integer(), Some(4));
    }

    #[test]
    fn json_accepts_native_startup_options_and_the_shared_mesh_schema() {
        let mut config = MeshNodeConfig::from_json(
            r#"{
            "mode": "serve_only",
            "network": {"discovery_mode": "mdns", "enumerate_host": false},
            "admission": {"trust_policy": "require_owned", "owner_required": true},
            "storage": {"state_dir": "/tmp/mesh-test"},
            "startup_timeout": {"secs": 12, "nanos": 0},
            "mesh": {
                "gpu": {"parallel": 2},
                "models": [{"model": "test.gguf", "model_fit": {"ctx_size": 8192}}],
                "plugin": [{"name": "example", "settings": {"limits": {"max_batch": 4}}}]
            }
        }"#,
        )
        .unwrap();
        let mesh = config.mesh_mut();
        assert_eq!(mesh.gpu.parallel, Some(2));
        assert_eq!(mesh.models[0].model, "test.gguf");
        assert_eq!(
            mesh.plugins[0].settings["limits"]["max_batch"].as_integer(),
            Some(4)
        );
        let config = config.into_builder().build();
        assert_eq!(config.mode, EmbeddedMeshNodeMode::ServeOnly);
        assert_eq!(
            config.network.discovery_mode,
            EmbeddedMeshDiscoveryMode::Mdns
        );
        assert!(!config.network.enumerate_host);
        assert!(config.admission.owner_required);
        assert_eq!(config.startup_timeout, Duration::from_secs(12));
        assert_eq!(
            config.storage.state_dir,
            Some(PathBuf::from("/tmp/mesh-test"))
        );
        assert!(config.storage.mesh_config.is_some());
    }

    #[test]
    fn json_defaults_to_in_memory_and_rejects_conflicting_config_sources() {
        let default = MeshNodeConfig::from_json("{}")
            .unwrap()
            .into_builder()
            .build();
        assert!(default.storage.mesh_config.is_some());
        assert!(default.storage.config_path.is_none());
        let file = MeshNodeConfig::from_json(r#"{"storage":{"config_path":"mesh.toml"}}"#)
            .unwrap()
            .into_builder()
            .build();
        assert!(file.storage.mesh_config.is_none());
        assert!(
            MeshNodeConfig::from_json(r#"{"storage":{"config_path":"mesh.toml"},"mesh":{}}"#)
                .unwrap_err()
                .to_string()
                .contains("storage.config_path")
        );
        assert!(
            MeshNodeConfig::from_json(r#"{"network":{"typo":true}}"#)
                .unwrap_err()
                .to_string()
                .contains("typo")
        );
    }

    #[test]
    fn toml_configuration_combines_models_and_builder_overrides() {
        let mut config = MeshNodeConfig::from_toml(
            r#"
            version = 1
            [sdk]
            mode = "serve_only"
            api_port = 9347
            console_port = 3141
            startup_timeout_secs = 60
            auto_join = true
            publish = true

            [[models]]
            model = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q4_K_M"
            [models.model_fit]
            ctx_size = 65536
            [models.throughput]
            parallel = 1

            [[models]]
            model = "ggerganov/whisper.cpp:ggml-large-v3-turbo-q5_0.bin"
            "#,
        )
        .expect("parse the app's startup defaults");
        let mesh = config.mesh_mut();
        assert_eq!(mesh.models.len(), 2);
        assert_eq!(
            mesh.models[0].model_fit.as_ref().unwrap().ctx_size,
            Some(65_536)
        );
        assert_eq!(
            mesh.models[1].model,
            "ggerganov/whisper.cpp:ggml-large-v3-turbo-q5_0.bin"
        );
        assert!(!mesh.extra.contains_key("sdk"));
        mesh.models[0].throughput.as_mut().unwrap().parallel = Some(2);
        let config = config.into_builder().api_port(19347).publish(false).build();
        assert_eq!(config.mode, EmbeddedMeshNodeMode::ServeOnly);
        assert_eq!(config.http.api_port, 19347);
        assert_eq!(config.http.console_port, 3141);
        assert_eq!(config.startup_timeout, Duration::from_secs(60));
        assert!(config.network.auto_join);
        assert!(!config.network.publish);
        assert!(config.serving.models.is_empty());
        assert!(config.storage.mesh_config.is_some());
    }

    #[test]
    fn toml_configuration_reports_invalid_sdk_fields() {
        for (input, field) in [
            ("mode = 'worker'", "mode"),
            ("api_port = 0", "api_port"),
            ("typo = true", "typo"),
        ] {
            let error = MeshNodeConfig::from_toml(&format!("[sdk]\n{input}")).unwrap_err();
            let error = error.to_string();
            assert!(error.contains("sdk") && error.contains(field), "{error}");
        }
    }

    #[tokio::test]
    async fn in_memory_configuration_rejects_a_config_path() {
        let result = MeshNodeConfig::from_toml("[sdk]\nmode = 'client'")
            .unwrap()
            .into_builder()
            .config_path("unused.toml")
            .start()
            .await;
        let error = result.err().expect("the two inputs must conflict");
        assert!(error.to_string().contains("config_path"));
    }

    #[test]
    fn builder_shapes_public_auto_join_serve_node() {
        let config = MeshNode::builder()
            .serve()
            .model("unsloth/Qwen3-0.6B-GGUF:Q4_K_M")
            .auto_join_public_mesh()
            .api_port(19447)
            .console_port(13141)
            .build();

        assert_eq!(config.mode, EmbeddedMeshNodeMode::Serve);
        assert_eq!(
            config.serving.models,
            vec!["unsloth/Qwen3-0.6B-GGUF:Q4_K_M"]
        );
        assert!(config.network.auto_join);
        assert_eq!(
            config.network.discovery_mode,
            EmbeddedMeshDiscoveryMode::Nostr
        );
        assert_eq!(config.http.api_port, 19447);
        assert_eq!(config.http.console_port, 13141);
    }

    #[test]
    fn builder_configures_each_node_role() {
        let client = MeshNode::builder().client().build();
        let serve_only = MeshNode::builder().serve_only().build();
        let combined = MeshNode::builder().serve().build();

        assert_eq!(client.mode, EmbeddedMeshNodeMode::Client);
        assert_eq!(serve_only.mode, EmbeddedMeshNodeMode::ServeOnly);
        assert_eq!(combined.mode, EmbeddedMeshNodeMode::Serve);
        assert!(client.mode.allows_client_inference());
        assert!(!client.mode.allows_serving());
        assert!(!serve_only.mode.allows_client_inference());
        assert!(serve_only.mode.allows_serving());
        assert!(combined.mode.allows_client_inference());
        assert!(combined.mode.allows_serving());
    }

    #[test]
    fn openai_client_builds_v1_urls() {
        let client = OpenAiClient::new("http://127.0.0.1:9337/v1/");
        assert_eq!(client.url("models"), "http://127.0.0.1:9337/v1/models");
        assert_eq!(
            client.url("chat/completions"),
            "http://127.0.0.1:9337/v1/chat/completions"
        );
        for path in [
            "/v1/chat/completions",
            "v1/chat/completions",
            "/chat/completions",
        ] {
            assert_eq!(
                client.url(path),
                "http://127.0.0.1:9337/v1/chat/completions"
            );
        }
    }

    #[tokio::test]
    async fn checked_and_raw_requests_preserve_provider_error_details() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let mut buffer = [0; 2048];
                loop {
                    let count = stream.read(&mut buffer).await.unwrap();
                    assert!(count > 0);
                    request.extend_from_slice(&buffer[..count]);
                    if request.ends_with(b"{}") {
                        break;
                    }
                }
                let body = r#"{"error":"provider refused"}"#;
                let response = format!(
                    "HTTP/1.1 422 Unprocessable Entity\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        let client = OpenAiClient::new(format!("http://{address}/v1"));
        let error = client
            .request("responses", "{}".into())
            .await
            .err()
            .unwrap();
        let provider = error.downcast_ref::<OpenAiRequestError>().unwrap();
        assert_eq!(provider.status_code, 422);
        assert!(provider.body.contains("provider refused"));
        let raw = client.request_raw("responses", "{}".into()).await.unwrap();
        assert_eq!(raw.status_code, 422);
        assert!(raw.body.contains("provider refused"));
        let error = client.stream("responses", "{}".into()).await.err().unwrap();
        assert_eq!(
            error
                .downcast_ref::<OpenAiRequestError>()
                .unwrap()
                .status_code,
            422
        );
        let raw = client.stream_raw("responses", "{}".into()).await.unwrap();
        assert_eq!(raw.status().as_u16(), 422);
        server.await.unwrap();
    }

    // SSL_CERT_FILE and SSL_CERT_DIR point the system root loading at an empty
    // file and directory, as on a Linux host without a CA bundle. The client
    // only talks plain HTTP to the node's own API, so it must not need one.
    #[test]
    fn openai_client_works_without_a_ca_bundle() {
        let temp = tempfile::tempdir().unwrap();
        let empty_file = temp.path().join("empty.pem");
        std::fs::write(&empty_file, "").unwrap();
        let empty_dir = temp.path().join("certs");
        std::fs::create_dir(&empty_dir).unwrap();
        let test = "embedded_node::tests::checked_and_raw_requests_preserve_provider_error_details";
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env("SSL_CERT_FILE", &empty_file)
            .env("SSL_CERT_DIR", &empty_dir)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{test} failed without a CA bundle:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("1 passed"), "{test} did not run:\n{stdout}");
    }

    #[tokio::test]
    async fn openai_client_does_not_follow_redirects() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let redirect_hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits = std::sync::Arc::clone(&redirect_hits);
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buffer = [0; 2048];
                let count = stream.read(&mut buffer).await.unwrap();
                let req = String::from_utf8_lossy(&buffer[..count]);
                if req.starts_with("POST /v1/chat/completions") {
                    let body = "moved";
                    let response = format!(
                        "HTTP/1.1 302 Found\r\nLocation: http://{addr}/redirect-target\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(response.as_bytes()).await.unwrap();
                } else {
                    hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let response = "HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\nredirected";
                    stream.write_all(response.as_bytes()).await.unwrap();
                }
            }
        });

        let client = OpenAiClient::new(format!("http://{addr}/v1"));
        let raw = client
            .request_raw("chat/completions", "{}".to_string())
            .await
            .unwrap();
        assert_eq!(raw.status_code, 302);
        assert_eq!(raw.body, "moved");
        assert_eq!(
            redirect_hits.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "OpenAiClient must not follow redirects"
        );

        server.abort();
    }

    #[test]
    fn openai_client_ignores_proxy_env_vars() {
        let test = "embedded_node::tests::openai_client_does_not_follow_redirects";
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env("HTTP_PROXY", "http://127.0.0.1:1")
            .env("http_proxy", "http://127.0.0.1:1")
            .env("ALL_PROXY", "http://127.0.0.1:1")
            .env("NO_PROXY", "")
            .env("no_proxy", "")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{test} failed with unreachable proxy env vars:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("1 passed"), "{test} did not run:\n{stdout}");
    }

    #[test]
    fn sse_decoder_preserves_split_utf8_and_crlf_frames() {
        let mut decoder = SseDecoder::default();
        let payload = "event: delta\r\ndata: café\r\n\r\n".as_bytes();
        let split = payload.iter().position(|byte| *byte == 0xc3).unwrap() + 1;
        assert!(decoder.push(&payload[..split]).unwrap().is_empty());
        let frames = decoder.push(&payload[split..]).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].event_type.as_deref(), Some("delta"));
        assert_eq!(frames[0].data, "café");
        assert_eq!(frames[0].raw, "event: delta\r\ndata: café\r\n\r\n");
    }

    #[test]
    fn sse_decoder_rejects_oversized_frame() {
        let mut decoder = SseDecoder::default();
        assert!(decoder.push(&vec![b'x'; 8 * 1024 * 1024 + 1]).is_err());
    }

    #[test]
    fn sse_decoder_finds_split_terminators_after_long_frames() {
        for terminator in [b"\n\n".as_slice(), b"\r\n\r\n".as_slice()] {
            for split in 1..terminator.len() {
                let mut decoder = SseDecoder::default();
                let mut prefix = b"data: ".to_vec();
                prefix.extend(vec![b'x'; 64 * 1024]);
                prefix.extend_from_slice(&terminator[..split]);
                assert!(decoder.push(&prefix).unwrap().is_empty());
                let frames = decoder.push(&terminator[split..]).unwrap();
                assert_eq!(frames.len(), 1);
                assert_eq!(frames[0].data.len(), 64 * 1024);
            }
        }
    }
}
