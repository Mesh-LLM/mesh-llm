//! An outbound-only mesh endpoint. Catalog reads and inference share the peer's authenticated connection.

mod admission;
mod catalog;
mod gossip;

use super::builder::{MAX_MESH_RESPONSE_BYTES, OpenAiResponse, openai_stream};
use super::openai_wire::{http_post_request, parse_openai_response, prepare_openai_request};
use crate::events::{OpenAiStreamEvent, OpenAiStreamListener};
use crate::protocol::STREAM_TUNNEL_HTTP;
use admission::{Invite, Scope};
use anyhow::{Context, Result, anyhow, ensure};
use gossip::{Observation, PeerLink, observe};
use iroh::{
    Endpoint, EndpointAddr, EndpointId,
    endpoint::{Connection, RecvStream},
};
use mesh_llm_types::models::discovery::query::{lookup, query_models};
pub use mesh_llm_types::models::discovery::{MeshModel, MeshModelPage, MeshModelQuery};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

const REFRESH_AFTER: Duration = Duration::from_secs(2);
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(45);
const MAX_CONCURRENT_PROBES: usize = 8;

#[derive(Default)]
struct Directory {
    seeds: BTreeMap<EndpointId, EndpointAddr>,
    peers: BTreeMap<EndpointId, Observation>,
    scope: Scope,
    refreshed: Option<Instant>,
}

pub struct ClientSession {
    endpoint: Endpoint,
    directory: Mutex<Directory>,
}

impl ClientSession {
    pub async fn start(tokens: &[String]) -> Result<Self> {
        let seeds = tokens
            .iter()
            .map(|token| Invite::decode(token))
            .collect::<Result<Vec<_>>>()?;
        // Keep the relay transport available for later joinToken calls. An
        // empty map starts no relay connections until an invite supplies one.
        let relay_mode = iroh::RelayMode::Custom(iroh::RelayMap::empty());
        let endpoint = Endpoint::builder(iroh::endpoint::presets::Minimal)
            .relay_mode(relay_mode)
            .bind()
            .await?;
        let session = Self {
            endpoint,
            directory: Mutex::default(),
        };
        for invite in seeds {
            if let Err(error) = session.join(invite).await {
                session.close().await;
                return Err(error);
            }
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
        let mut directory = self.directory.lock().await;
        let mut scope = directory.scope.for_join(&invite.scope)?;
        let mut failure = None;
        for addr in invite.addresses {
            for url in addr.relay_urls() {
                self.endpoint
                    .insert_relay(url.clone(), std::sync::Arc::new(url.clone().into()))
                    .await;
            }
            match observe(
                &self.endpoint,
                addr.clone(),
                directory.link(addr.id),
                &scope,
            )
            .await
            {
                Ok((peer, _)) => {
                    if scope.mesh_id.is_none() {
                        scope.mesh_id.clone_from(&peer.announcement.mesh_id);
                    }
                    directory.scope = scope;
                    directory.peers.insert(addr.id, peer);
                    directory.seeds.insert(addr.id, addr);
                    directory.refreshed = None;
                    return Ok(());
                }
                Err(error) => failure = Some(error),
            }
        }
        Err(failure.unwrap_or_else(|| anyhow!("empty invite")))
    }

    pub async fn list(&self, query: MeshModelQuery) -> Result<MeshModelPage> {
        query_models(self.models().await?, query)
    }

    pub async fn get(&self, id: &str) -> Result<MeshModel> {
        lookup(self.models().await?, id)
    }

    pub async fn models(&self) -> Result<Vec<MeshModel>> {
        let mut directory = self.directory.lock().await;
        directory.refresh(&self.endpoint).await?;
        Ok(catalog::snapshot(
            &self.endpoint.id().to_string(),
            directory.peers.values(),
        ))
    }

    async fn open_request(
        &self,
        path: &str,
        body: &str,
        stream: bool,
    ) -> Result<Option<RecvStream>> {
        let wire = prepare_openai_request(path, body, stream).map_err(|error| anyhow!(error))?;
        let mut body: Value = serde_json::from_str(&wire)?;
        let name = body
            .get("model")
            .map(|value| value.as_str().context("model must be a string"))
            .transpose()?
            .unwrap_or(mesh_llm_types::models::discovery::catalog::AUTOMATIC_MODEL);
        if name.ends_with("@private") || name.ends_with("@incognito") {
            return Ok(None);
        }
        let automatic = matches!(name, "auto" | "mesh");
        let mut directory = self.directory.lock().await;
        directory.refresh(&self.endpoint).await?;
        let models = catalog::snapshot(&self.endpoint.id().to_string(), directory.peers.values());
        let mut candidates = models.iter().filter(|m| {
            if automatic {
                m.is_available_llm()
            } else {
                m.id == name
            }
        });
        let selected = candidates.find_map(|model| {
            let connection = model
                .providers
                .iter()
                .filter(|provider| {
                    provider.available && !provider.local && supports_path(provider, path)
                })
                .find_map(|provider| {
                    directory
                        .connection(provider.provider_id.parse().ok()?)
                        .cloned()
                })?;
            Some((model, connection))
        });
        drop(directory);
        let Some((model, connection)) = selected else {
            return Ok(None);
        };
        // Peer inference accepts only a concrete local model, including for an automatic request.
        let request = if automatic {
            body["model"] = Value::String(model.id.clone());
            serde_json::to_string(&body)?
        } else {
            wire
        };
        Ok(Some(send_request(&connection, path, request).await?))
    }

    pub async fn request(&self, path: &str, body: &str) -> Result<OpenAiResponse> {
        let Some(mut recv) = self.open_request(path, body, false).await? else {
            return Ok(model_unavailable());
        };
        let response = recv.read_to_end(MAX_MESH_RESPONSE_BYTES).await?;
        parse_openai_response(&response).map_err(|error| anyhow!(error))
    }

    /// The caller owns cancellation: dropping this future drops the QUIC stream.
    pub async fn stream(
        &self,
        path: &str,
        body: &str,
        id: &str,
        listener: &dyn OpenAiStreamListener,
    ) -> Result<()> {
        let Some(mut recv) = self.open_request(path, body, true).await? else {
            let response = model_unavailable();
            listener.on_event(OpenAiStreamEvent::Failed {
                request_id: id.into(),
                status_code: Some(response.status_code),
                error: "model unavailable".into(),
                body: Some(response.body),
            });
            return Ok(());
        };
        let event = match openai_stream::read_events(&mut recv, id, listener).await {
            Ok(()) => OpenAiStreamEvent::Completed {
                request_id: id.into(),
            },
            Err(failure) => OpenAiStreamEvent::Failed {
                request_id: id.into(),
                status_code: failure.status_code,
                error: failure.message,
                body: failure.body,
            },
        };
        listener.on_event(event);
        Ok(())
    }
}

fn supports_path(
    provider: &mesh_llm_types::models::discovery::MeshModelProvider,
    path: &str,
) -> bool {
    let operation = match path {
        "/v1/chat/completions" => "chat",
        "/v1/completions" => "completions",
        "/v1/responses" => "responses",
        "/v1/embeddings" => "embedding",
        "/v1/rerank" => "rerank",
        _ => return true,
    };
    provider.workload_class.is_none() || provider.operations.iter().any(|op| op == operation)
}

async fn send_request(connection: &Connection, path: &str, body: String) -> Result<RecvStream> {
    let (mut send, recv) = connection.open_bi().await?;
    send.write_all(&[STREAM_TUNNEL_HTTP]).await?;
    let request = http_post_request(path, "mesh.local", "mesh-llm-nodejs", body);
    send.write_all(request.as_bytes()).await?;
    send.finish()?;
    Ok(recv)
}

fn model_unavailable() -> OpenAiResponse {
    OpenAiResponse { status_code: 503, content_type: Some("application/json".into()),
        body: json!({"error":{"type":"service_unavailable","message":"no available mesh provider for this model","code":"model_unavailable"}}).to_string() }
}

impl Directory {
    fn link(&self, id: EndpointId) -> Option<std::sync::Arc<PeerLink>> {
        self.peers.get(&id).map(|peer| peer.link.clone())
    }

    fn connection(&self, id: EndpointId) -> Option<&Connection> {
        self.peers.get(&id).map(|peer| &peer.link.connection)
    }

    async fn refresh(&mut self, endpoint: &Endpoint) -> Result<()> {
        ensure!(!endpoint.is_closed(), "node is not running");
        if self
            .refreshed
            .is_some_and(|last| last.elapsed() < REFRESH_AFTER)
        {
            return Ok(());
        }
        let mut peers = BTreeMap::new();
        let mut candidates = BTreeMap::new();
        let mut last_error = None;
        for (id, addr) in &self.seeds {
            match observe(endpoint, addr.clone(), self.link(*id), &self.scope).await {
                Ok((peer, hints)) => {
                    peers.insert(*id, peer);
                    if self.scope.mesh_id.is_some() {
                        for hint in hints {
                            candidates.insert(hint.id, hint);
                        }
                    }
                }
                Err(error) => last_error = Some(error),
            }
        }
        if peers.is_empty()
            && let Some(error) = last_error
        {
            return Err(error);
        }
        candidates.retain(|id, _| !self.seeds.contains_key(id) && *id != endpoint.id());
        tokio::time::timeout(DISCOVERY_TIMEOUT, async {
            let mut probes = tokio::task::JoinSet::new();
            for (id, addr) in candidates {
                let endpoint = endpoint.clone();
                let previous = self.link(id);
                let scope = self.scope.clone();
                probes.spawn(async move { observe(&endpoint, addr, previous, &scope).await });
                if probes.len() >= MAX_CONCURRENT_PROBES {
                    collect_probe(&mut probes, &mut peers).await;
                }
            }
            while !probes.is_empty() {
                collect_probe(&mut probes, &mut peers).await;
            }
        })
        .await
        .context("timed out discovering mesh providers")?;
        self.peers = peers;
        self.refreshed = Some(Instant::now());
        Ok(())
    }
}

async fn collect_probe(
    probes: &mut tokio::task::JoinSet<Result<(Observation, Vec<EndpointAddr>)>>,
    peers: &mut BTreeMap<EndpointId, Observation>,
) {
    if let Some(Ok(Ok((peer, _)))) = probes.join_next().await {
        peers.insert(peer.link.connection.remote_id(), peer);
    }
}
