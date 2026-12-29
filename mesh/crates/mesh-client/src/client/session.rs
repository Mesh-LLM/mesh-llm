//! An outbound-only mesh endpoint. Catalog reads and inference share the peer's authenticated connection.

mod admission;
mod catalog;
mod discovery;
mod dispatch;
mod gossip;

use super::builder::{MAX_MESH_RESPONSE_BYTES, OpenAiResponse, openai_stream};
use super::openai_wire::decode_response;
use crate::events::{OpenAiStreamEvent, OpenAiStreamListener};
use admission::{Invite, Scope};
use anyhow::{Result, anyhow};
use gossip::{Observation, observe};
use iroh::{Endpoint, EndpointAddr, EndpointId};
use mesh_llm_types::models::discovery::query::{lookup, query_models, resolve_model, validate_id};
pub use mesh_llm_types::models::discovery::{MeshModel, MeshModelPage, MeshModelQuery};
#[cfg(test)]
use serde_json::Value;
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio::{sync::Mutex, time::Instant};

const REFRESH_AFTER: Duration = Duration::from_secs(2);
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(45);
const MAX_CONCURRENT_PROBES: usize = 8;

#[derive(Clone)]
struct Directory {
    seeds: BTreeMap<EndpointId, EndpointAddr>,
    peers: BTreeMap<EndpointId, Arc<Observation>>,
    scope: Scope,
    refreshed: Option<Instant>,
    invite_relays: iroh::RelayMap,
    retry_after: BTreeMap<EndpointId, Instant>,
    hint_offset: usize,
    untried: Vec<EndpointAddr>,
}

pub struct ClientSession {
    endpoint: Endpoint,
    directory: Arc<Mutex<Directory>>,
    writer: Arc<Mutex<()>>,
}

impl ClientSession {
    pub async fn start(tokens: &[String]) -> Result<Self> {
        let seeds = tokens
            .iter()
            .map(|token| Invite::decode(token))
            .collect::<Result<Vec<_>>>()?;
        // Keep the relay transport available for later joinToken calls. An
        // empty map starts no relay connections until an invite supplies one.
        let invite_relays = iroh::RelayMap::empty();
        let endpoint = Endpoint::builder(iroh::endpoint::presets::Minimal)
            .ca_tls_config(mesh_llm_transport::relay_tls_config())
            .relay_mode(iroh::RelayMode::Custom(invite_relays.clone()))
            .bind()
            .await?;
        let mut directory = Directory::new(invite_relays);
        // A signed invitation binds startup even if its own seed is offline.
        if let Some(invite) = seeds.iter().find(|invite| invite.scope.mesh_id.is_some()) {
            directory.scope = invite.scope.clone();
        }
        let session = Self {
            endpoint,
            directory: Arc::new(Mutex::new(directory)),
            writer: Arc::new(Mutex::new(())),
        };
        let mut joined = false;
        let mut offline = None;
        for invite in seeds {
            match session.join(invite).await {
                Ok(()) => joined = true,
                Err(error) if offline_invite(&error) => offline = Some(error),
                Err(error) => {
                    session.close().await;
                    return Err(error);
                }
            }
        }
        if !joined && let Some(error) = offline {
            session.close().await;
            return Err(error);
        }
        Ok(session)
    }

    pub async fn close(&self) {
        self.endpoint.close().await;
    }

    pub async fn join_token(&self, token: &str) -> Result<()> {
        self.join(Invite::decode(token)?).await
    }

    async fn join(&self, invite: Invite) -> Result<()> {
        let _writer = self.writer.lock().await;
        let mut directory = self.directory.lock().await.clone();
        let mut scope = directory.scope.for_join(
            &invite.scope,
            !directory.seeds.is_empty() || directory.scope.mesh_id.is_some(),
        )?;
        for url in invite.addresses.iter().flat_map(EndpointAddr::relay_urls) {
            if !directory.invite_relays.contains(url) {
                self.endpoint
                    .insert_relay(url.clone(), std::sync::Arc::new(url.clone().into()))
                    .await;
            }
        }
        let mut failure = None;
        for addr in &invite.addresses {
            match observe(
                &self.endpoint,
                addr.clone(),
                directory.link(addr.id),
                &scope,
                directory.hint_offset,
            )
            .await
            {
                Ok((peer, _)) => {
                    if scope.mesh_id.is_none() {
                        scope.mesh_id.clone_from(&peer.announcement.mesh_id);
                    }
                    directory.scope = scope;
                    directory.peers.insert(addr.id, Arc::new(peer));
                    directory.retry_after.remove(&addr.id);
                    for seed in invite.addresses {
                        directory
                            .seeds
                            .entry(seed.id)
                            .or_insert_with(|| EndpointAddr::new(seed.id))
                            .addrs
                            .extend(seed.addrs);
                    }
                    directory.refreshed = None;
                    *self.directory.lock().await = directory;
                    return Ok(());
                }
                Err(error) => {
                    if failure.as_ref().is_none_or(offline_invite) {
                        failure = Some(error);
                    }
                }
            }
        }
        Err(failure.unwrap_or_else(|| anyhow!("empty invite")))
    }

    pub async fn list(&self, query: MeshModelQuery) -> Result<MeshModelPage> {
        self.refresh_until(|_| true).await?;
        query_models(self.snapshot(&*self.directory.lock().await), query)
    }

    pub async fn get(&self, id: &str) -> Result<MeshModel> {
        validate_id(id)?;
        self.refresh_until(|directory| {
            resolve_model(&self.snapshot(directory), id)
                .is_some_and(|m| m.providers.iter().any(|p| p.available))
        })
        .await?;
        lookup(self.snapshot(&*self.directory.lock().await), id)
    }

    pub async fn models(&self) -> Result<Vec<MeshModel>> {
        self.refresh_until(|_| true).await?;
        Ok(mesh_llm_types::models::discovery::catalog::group_replicas(
            self.snapshot(&*self.directory.lock().await),
        ))
    }

    fn snapshot(&self, directory: &Directory) -> Vec<MeshModel> {
        catalog::snapshot(&self.endpoint.id().to_string(), directory.peers.values())
    }

    pub async fn request(&self, path: &str, body: &str) -> Result<OpenAiResponse> {
        let mut request = dispatch::Request::new(path, body, false)?;
        let selection = self.replicas(&request).await?;
        let mut replicas = selection.targets.into_iter();
        while let Some(mut recv) = request.send_next(&mut replicas).await? {
            let bytes = recv.read_to_end(MAX_MESH_RESPONSE_BYTES).await?;
            let decoded = decode_response(&bytes).map_err(|error| anyhow!(error))?;
            let response = decoded.response;
            if replicas.len() == 0
                || !decoded.complete
                || !dispatch::refused(response.status_code, &response.body)
            {
                return Ok(response);
            }
        }
        Ok(model_unavailable(selection.context_error.as_deref()))
    }

    /// The caller owns cancellation: dropping this future drops the QUIC stream.
    pub async fn stream(
        &self,
        path: &str,
        body: &str,
        id: &str,
        listener: &dyn OpenAiStreamListener,
    ) -> Result<()> {
        let mut request = dispatch::Request::new(path, body, true)?;
        let selection = self.replicas(&request).await?;
        let mut replicas = selection.targets.into_iter();
        while let Some(mut recv) = request.send_next(&mut replicas).await? {
            let event = match openai_stream::read_events(&mut recv, id, listener, || false).await {
                Ok(()) => OpenAiStreamEvent::Completed {
                    request_id: id.into(),
                },
                // read_events returns HTTP errors before emitting Started or any SSE data.
                Err(failure)
                    if replicas.len() > 0
                        && failure.body_complete
                        && failure
                            .status_code
                            .zip(failure.body.as_deref())
                            .is_some_and(|(status, body)| dispatch::refused(status, body)) =>
                {
                    continue;
                }
                Err(failure) => OpenAiStreamEvent::Failed {
                    request_id: id.into(),
                    status_code: failure.status_code,
                    error: failure.message,
                    body: failure.body,
                },
            };
            listener.on_event(event);
            return Ok(());
        }
        let response = model_unavailable(selection.context_error.as_deref());
        listener.on_event(OpenAiStreamEvent::Failed {
            request_id: id.into(),
            status_code: Some(response.status_code),
            error: selection
                .context_error
                .unwrap_or_else(|| "model unavailable".into()),
            body: Some(response.body),
        });
        Ok(())
    }
}

fn offline_invite(error: &anyhow::Error) -> bool {
    error.is::<iroh::endpoint::ConnectError>() || error.is::<tokio::time::error::Elapsed>()
}

fn supports_path(
    provider: &mesh_llm_types::models::discovery::MeshModelProvider,
    path: &str,
) -> bool {
    let Some(operation) = path_operation(path) else {
        return true;
    };
    provider.operations.iter().any(|op| op == operation)
        || (provider.workload_class.is_none()
            && matches!(operation, "chat" | "completions" | "responses"))
}

fn path_operation(path: &str) -> Option<&'static str> {
    Some(match path.split_once('?').map_or(path, |(path, _)| path) {
        "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/tokenize" => {
            "chat"
        }
        "/v1/completions" => "completions",
        "/v1/responses" | "/v1/responses/compact" => "responses",
        "/v1/embeddings" => "embedding",
        "/v1/rerank" => "rerank",
        "/v1/audio/speech" => "speech",
        "/v1/audio/transcriptions" => "transcription",
        "/v1/audio/translations" => "translation",
        "/v1/realtime" => "live_transcription",
        "/v1/systemone" | "/v1/decisions" => "system_one",
        _ => return None,
    })
}

fn model_unavailable(context_error: Option<&str>) -> OpenAiResponse {
    let (kind, code, message) = match context_error {
        Some(reason) => ("server_error", "service_unavailable", reason),
        None => (
            "service_unavailable",
            "model_unavailable",
            "no available mesh provider for this model",
        ),
    };
    OpenAiResponse {
        status_code: 503,
        content_type: Some("application/json".into()),
        body: json!({"error": {"type": kind, "message": message, "code": code}}).to_string(),
    }
}

#[cfg(test)]
mod tests;
