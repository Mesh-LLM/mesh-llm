use crate::policy::{ModelIntentGeneration, PolicyStore, PolicyUpdateResult};
use crate::proto::node::{
    MeshModelIntent, MeshModelIntentAction, MeshPolicyPayload, SignedMeshPolicy,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU16, Ordering};

pub(crate) struct PolicyApplicator {
    store: Arc<PolicyStore>,
    /// Atomically updatable so the actual OS-assigned port can be written
    /// after the console listener binds (fixes `--console 0` / port 0).
    management_port: Arc<AtomicU16>,
    owner_control_token: String,
    data_dir: Option<std::path::PathBuf>,
    /// The owner IDs authorised to inject policy into this node.
    /// Passed to `PolicyStore::update` on every inbound gossip policy.
    authorized_owner_ids: Vec<String>,
}

impl PolicyApplicator {
    pub fn new(
        store: Arc<PolicyStore>,
        management_port: u16,
        owner_control_token: String,
        data_dir: Option<std::path::PathBuf>,
        authorized_owner_ids: Vec<String>,
    ) -> Arc<Self> {
        Arc::new(Self {
            store,
            management_port: Arc::new(AtomicU16::new(management_port)),
            owner_control_token,
            data_dir,
            authorized_owner_ids,
        })
    }

    /// Update the management port after the console listener has bound.
    /// Called from the serving surface once the actual ephemeral port is known.
    pub fn set_management_port(&self, port: u16) {
        self.management_port.store(port, Ordering::Relaxed);
    }

    pub async fn apply_if_newer(
        self: &Arc<Self>,
        incoming: SignedMeshPolicy,
        node_mesh_id: Option<&str>,
    ) {
        let Some(data_dir) = self.data_dir.as_deref() else {
            tracing::warn!("fleet policy: no state directory for incoming gossip policy");
            return;
        };
        match self
            .store
            .update(incoming, &self.authorized_owner_ids, node_mesh_id, data_dir)
            .await
        {
            PolicyUpdateResult::Accepted {
                applied: Some(payload),
                ..
            } => {
                let applicator = Arc::clone(self);
                tokio::spawn(async move {
                    applicator.apply_model_intents(&payload).await;
                });
            }
            PolicyUpdateResult::PersistenceFailed(error) => {
                tracing::warn!("fleet policy: gossip persistence failed: {error:#}");
            }
            _ => {}
        }
    }

    /// Apply model intents from a payload directly, bypassing the store's
    /// generation check. Used after an owner-signed policy is accepted via the
    /// management API so intents run on this host immediately without waiting
    /// for the next gossip round (a second gossip call would return `Stale`).
    pub(crate) async fn apply_policy_payload(self: &Arc<Self>, payload: &MeshPolicyPayload) {
        self.apply_model_intents(payload).await;
    }

    async fn fetch_local_control_endpoint(&self, client: &reqwest::Client) -> Option<String> {
        let port = self.management_port.load(Ordering::Relaxed);
        let url = format!("http://127.0.0.1:{port}/api/runtime/control-bootstrap");
        let Ok(resp) = client.get(&url).send().await else {
            return None;
        };
        let Ok(json) = resp.json::<serde_json::Value>().await else {
            return None;
        };
        json.get("endpoint")?.as_str().map(str::to_string)
    }

    async fn wait_for_local_control_endpoint(
        &self,
        client: &reqwest::Client,
        payload: &MeshPolicyPayload,
    ) -> Option<String> {
        use std::time::Duration;

        tokio::time::timeout(Duration::from_secs(10), async {
            while self.store.is_current(payload).await {
                if self.management_port.load(Ordering::Relaxed) != 0
                    && let Some(endpoint) = self.fetch_local_control_endpoint(client).await
                {
                    return Some(endpoint);
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            None
        })
        .await
        .ok()
        .flatten()
    }

    async fn apply_model_intents(&self, payload: &MeshPolicyPayload) {
        if payload.model_intents.is_empty() {
            return;
        }
        let Some((client, local_endpoint)) = self.connect_for_policy(payload).await else {
            return;
        };

        let policy_generation = ModelIntentGeneration {
            owner_id: payload.owner_id.clone(),
            policy_gen: payload.policy_gen,
            mesh_id: payload.mesh_id.clone(),
        };
        // Retry failed intents once. The management API verifies this
        // generation again when it executes each request.
        let mut pending: Vec<_> = payload.model_intents.iter().collect();
        for attempt in 1..=2 {
            if pending.is_empty() || !self.store.is_current(payload).await {
                return;
            }
            let mut failed = Vec::new();
            for intent in pending {
                if !self.store.is_current(payload).await {
                    return;
                }
                if let Err(error) = self
                    .submit_model_intent(&client, &local_endpoint, &policy_generation, intent)
                    .await
                {
                    tracing::warn!(model = %intent.canonical_model_ref, attempt, %error,
                        "policy model intent failed");
                    failed.push(intent);
                }
            }
            pending = failed;
        }
    }

    async fn connect_for_policy(
        &self,
        payload: &MeshPolicyPayload,
    ) -> Option<(reqwest::Client, String)> {
        let client = match mesh_llm_system::local_http::local_http_client_builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("PolicyApplicator: failed to build HTTP client: {e}");
                return None;
            }
        };

        // Resolve the local control endpoint token (a real QUIC endpoint address,
        // not the literal string "local").
        let local_endpoint = match self.wait_for_local_control_endpoint(&client, payload).await {
            Some(ep) => ep,
            None => {
                tracing::warn!(
                    "PolicyApplicator: control-bootstrap endpoint not ready yet; \
                     skipping model intent application"
                );
                return None;
            }
        };

        Some((client, local_endpoint))
    }

    async fn submit_model_intent(
        &self,
        client: &reqwest::Client,
        endpoint: &str,
        generation: &ModelIntentGeneration,
        intent: &MeshModelIntent,
    ) -> reqwest::Result<()> {
        // The owner-control lifecycle resolves canonical model refs and owns
        // idempotency. Advertised names are not a local model state lookup.
        let path = match MeshModelIntentAction::try_from(intent.action) {
            Ok(MeshModelIntentAction::Ensure) => "ensure-model",
            Ok(MeshModelIntentAction::Drain) => "drain-model",
            _ => return Ok(()),
        };
        let port = self.management_port.load(Ordering::Relaxed);
        client
            .post(format!(
                "http://127.0.0.1:{port}/api/runtime/control/{path}"
            ))
            .bearer_auth(&self.owner_control_token)
            .json(&serde_json::json!({
                "endpoint": endpoint,
                "model": intent.canonical_model_ref,
                "policy_generation": generation,
            }))
            .send()
            .await?
            .error_for_status()?;
        Ok(())
    }
}
