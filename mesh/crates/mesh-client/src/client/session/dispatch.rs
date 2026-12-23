//! Route one request to replicas of one eligible model. Catalog ordering stays public and stable.
use super::super::openai_wire::http_post_request;
use super::{Directory, catalog, path_operation, supports_path};
use crate::protocol::STREAM_TUNNEL_HTTP;
use anyhow::{Context, Result, anyhow};
use iroh::{
    EndpointId,
    endpoint::{Connection, RecvStream},
};
use mesh_llm_protocol::proto::node::InferenceAdmissionState;
use mesh_llm_routing::affinity::replica_order_key;
use mesh_llm_types::{
    models::discovery::{MeshModelProvider, catalog::AUTOMATIC_MODEL, query::resolve_model},
    router::{MediaRequirements, media_requirements, model_satisfies_media_requirements},
};
use serde_json::Value;

pub(super) struct Request<'a> {
    path: &'a str,
    body: Value,
    media: MediaRequirements,
}

pub(super) struct Replica {
    connection: Connection,
    target: String,
}

impl<'a> Request<'a> {
    pub fn new(path: &'a str, body: &str, stream: bool) -> Result<Self> {
        let body = super::super::openai_wire::prepare_openai_body(path, body, stream)
            .map_err(|error| anyhow!(error))?;
        if let Some(model) = body.get("model") {
            model.as_str().context("model must be a string")?;
        }
        Ok(Self {
            path,
            media: media_requirements(&body),
            body,
        })
    }

    fn eligible(&self, provider: &MeshModelProvider) -> bool {
        provider.available
            && !provider.local
            && supports_path(provider, self.path)
            && (!self.media.requires_runtime_modality()
                || provider
                    .capabilities
                    .as_ref()
                    .is_some_and(|caps| model_satisfies_media_requirements(caps, &self.media)))
    }

    pub fn replicas(&self, origin: EndpointId, directory: &Directory) -> Vec<Replica> {
        let name = self
            .body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(AUTOMATIC_MODEL);
        let automatic = matches!(name, "auto" | "mesh");
        if name.ends_with("@private")
            || name.ends_with("@incognito")
            || (automatic && path_operation(self.path).is_none())
        {
            return Vec::new();
        }
        let models = catalog::snapshot(&origin.to_string(), directory.peers.values());
        let requested = resolve_model(&models, name);
        let pairs =
            mesh_llm_types::mesh::model_names::quant_replicas(models.iter().map(|m| m.id.as_str()));
        // For automatic selection visit a mixed group once, even if the
        // filename sorts before the quant. Keep the source ID for each dial.
        let files: std::collections::BTreeSet<_> = pairs.values().copied().collect();
        for model in models.iter().filter(|model| {
            if automatic {
                !files.contains(model.id.as_str())
            } else {
                requested.is_some_and(|r| r.id == model.id)
            }
        }) {
            let replica = pairs
                .get(model.id.as_str())
                .and_then(|file| resolve_model(&models, file));
            let mut peers: Vec<_> = std::iter::once(model)
                .chain(replica)
                .flat_map(|m| m.providers.iter().map(move |p| (m.id.as_str(), p)))
                .filter(|(_, provider)| self.eligible(provider))
                .filter_map(|(id, p)| {
                    directory
                        .peers
                        .get(&p.provider_id.parse::<EndpointId>().ok()?)
                        .map(|peer| (id, peer))
                })
                .collect();
            if peers.is_empty() {
                continue;
            }
            peers.sort_by_key(|(_, peer)| {
                replica_order_key(
                    origin,
                    peer.link.connection.remote_id(),
                    peer.announcement.inference_admission_state()
                        == InferenceAdmissionState::AcceptingDeprioritized,
                )
            });
            // A peer can advertise several compatible workloads for the same artifact.
            peers.dedup_by_key(|(_, peer)| peer.link.connection.remote_id());
            return peers
                .into_iter()
                .map(|(id, peer)| Replica {
                    connection: peer.link.connection.clone(),
                    target: catalog::wire_id(&peer.announcement, &peer.descriptors, id, |p| {
                        self.eligible(p)
                    }),
                })
                .collect();
        }
        Vec::new()
    }

    pub async fn send_next(
        &mut self,
        replicas: &mut std::vec::IntoIter<Replica>,
    ) -> Result<Option<RecvStream>> {
        while let Some(replica) = replicas.next() {
            // A failed open cannot have submitted anything. Once writing starts,
            // a transport error is ambiguous and must never trigger a replay.
            let (mut send, recv) = match replica.connection.open_bi().await {
                Ok(streams) => streams,
                Err(_) if replicas.len() > 0 => continue,
                Err(error) => return Err(error.into()),
            };
            self.body["model"] = Value::String(replica.target);
            let body = serde_json::to_string(&self.body)?;
            let request = http_post_request(self.path, "mesh.local", "mesh-llm-nodejs", body);
            send.write_all(&[STREAM_TUNNEL_HTTP]).await?;
            send.write_all(request.as_bytes()).await?;
            send.finish()?;
            return Ok(Some(recv));
        }
        Ok(None)
    }
}

/// Only explicit pre-execution rejections are safe to replay. Older tunnel
/// frontends use a generic code for admission refusals, so match their reason too.
pub(super) fn refused(status: u16, body: &str) -> bool {
    if status != 503 {
        return false;
    }
    let Ok(response) = serde_json::from_str::<Value>(body) else {
        return false;
    };
    let error = &response["error"];
    match error["code"].as_str() {
        Some("model_not_ready" | "model_unavailable") => true,
        Some("service_unavailable") => error["message"].as_str().is_some_and(|message| {
            message.starts_with("inference paused: ")
                || (message.starts_with("model '")
                    && message.ends_with("' is unavailable on this execution host"))
                || matches!(
                    message,
                    "no local execution provider is ready"
                        | "shared ingress capacity exhausted; retry later"
                )
        }),
        _ => false,
    }
}
