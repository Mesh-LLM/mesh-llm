use crate::crypto::owner_id_from_verifying_key;
use crate::proto::node::{MeshPolicyPayload, SignedMeshPolicy};
use prost::Message;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::{Mutex, MutexGuard, RwLock};

pub(crate) mod applicator;

#[derive(Debug, Default)]
pub(crate) struct PolicyStore {
    // Keep publication ordered with in-flight local model intent commands.
    model_intent_gate: Mutex<()>,
    current: RwLock<Option<StoredPolicy>>,
    owner_gens: RwLock<PolicyGenerations>,
}

type PolicyGenerations = HashMap<String, HashMap<String, u32>>;

const POLICY_STATE_FILE: &str = "mesh_policy_state.json";

#[derive(serde::Deserialize, serde::Serialize)]
struct PolicyDiskState {
    generations: PolicyGenerations,
    active_policy: Option<Vec<u8>>,
}

impl PolicyDiskState {
    fn save(
        dir: &Path,
        generations: &PolicyGenerations,
        active: Option<&StoredPolicy>,
    ) -> anyhow::Result<()> {
        std::fs::create_dir_all(dir)?;
        let state = Self {
            generations: generations.clone(),
            active_policy: active.map(|stored| stored.signed.encode_to_vec()),
        };
        let mut pending = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer(&mut pending, &state)?;
        pending.flush()?;
        pending.as_file().sync_all()?;
        pending.persist(dir.join(POLICY_STATE_FILE))?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StoredPolicy {
    pub signed: SignedMeshPolicy,
    pub payload: MeshPolicyPayload,
}

#[derive(Debug, serde::Deserialize, serde::Serialize)]
pub(crate) struct ModelIntentGeneration {
    pub(crate) owner_id: String,
    pub(crate) policy_gen: u32,
    pub(crate) mesh_id: String,
}

#[derive(Debug)]
pub(crate) enum PolicyUpdateResult {
    Accepted {
        policy_gen: u32,
        applied: Option<Box<MeshPolicyPayload>>,
    },
    Stale {
        current_gen: u32,
    },
    Invalid(String),
    PersistenceFailed(anyhow::Error),
}

impl PolicyStore {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Update the store with an incoming signed policy.
    ///
    /// `authorized_owner_ids` is the set of owner IDs that are permitted to
    /// inject policy into this node.  Pass the node's own verified owner ID
    /// (and any additionally trusted owners).  An empty slice rejects every
    /// policy because no owner is authorised.
    ///
    /// A policy requires the same known mesh ID as the local node.
    pub async fn update(
        &self,
        incoming: SignedMeshPolicy,
        authorized_owner_ids: &[String],
        node_mesh_id: Option<&str>,
        data_dir: &Path,
    ) -> PolicyUpdateResult {
        let payload = match verify_policy(&incoming, authorized_owner_ids, node_mesh_id) {
            Ok(payload) => payload,
            Err(error) => return PolicyUpdateResult::Invalid(error),
        };
        let _model_intent_gate = self.model_intent_gate.lock().await;
        if policy_expired(&payload) {
            return PolicyUpdateResult::Invalid("policy has expired".into());
        }
        let mut owner_gens = self.owner_gens.write().await;
        let mut current = self.current.write().await;
        let mut next_gens = owner_gens.clone();
        let scope_gens = next_gens.entry(payload.mesh_id.clone()).or_default();
        if let Some(&current_gen) = scope_gens.get(&payload.owner_id)
            && payload.policy_gen <= current_gen
        {
            return PolicyUpdateResult::Stale { current_gen };
        }
        let policy_gen = payload.policy_gen;
        scope_gens.insert(payload.owner_id.clone(), policy_gen);

        let new_policy = current
            .as_ref()
            .is_none_or(|existing| policy_replaces(&payload, &existing.payload, node_mesh_id))
            .then_some(StoredPolicy {
                signed: incoming,
                payload,
            });
        let next_active = new_policy.as_ref().or(current.as_ref());
        // Publish in memory only after the combined snapshot has been replaced.
        // There is no await between the write and publication.
        if let Err(error) = PolicyDiskState::save(data_dir, &next_gens, next_active) {
            return PolicyUpdateResult::PersistenceFailed(error);
        }
        *owner_gens = next_gens;
        let applied = new_policy
            .as_ref()
            .map(|stored| Box::new(stored.payload.clone()));
        if new_policy.is_some() {
            *current = new_policy;
        }
        PolicyUpdateResult::Accepted {
            policy_gen,
            applied,
        }
    }

    pub async fn current(&self) -> Option<StoredPolicy> {
        self.current.read().await.clone()
    }

    /// Hold policy publication until the current policy's command has finished.
    pub(crate) async fn guard_model_intent(
        &self,
        generation: &ModelIntentGeneration,
        mesh_id: Option<&str>,
    ) -> Option<MutexGuard<'_, ()>> {
        let guard = self.model_intent_gate.lock().await;
        self.current
            .read()
            .await
            .as_ref()
            .is_some_and(|current| {
                let payload = &current.payload;
                payload.owner_id == generation.owner_id
                    && payload.policy_gen == generation.policy_gen
                    && payload.mesh_id == generation.mesh_id
                    && matches_mesh_scope(payload, mesh_id)
                    && !policy_expired(payload)
            })
            .then_some(guard)
    }

    async fn is_current(&self, payload: &MeshPolicyPayload) -> bool {
        self.current
            .read()
            .await
            .as_ref()
            .is_some_and(|current| current.payload == *payload && !policy_expired(payload))
    }

    /// Synchronous snapshot of the current policy for use in non-async contexts
    /// such as building outbound gossip. Returns `None` if no policy is stored
    /// or if the lock is unavailable.
    pub fn current_sync(&self) -> Option<StoredPolicy> {
        self.current.try_read().ok().and_then(|g| g.clone())
    }

    pub async fn clear(&self, data_dir: &Path) -> anyhow::Result<()> {
        let _model_intent_gate = self.model_intent_gate.lock().await;
        let generations = self.owner_gens.read().await;
        let mut current = self.current.write().await;
        PolicyDiskState::save(data_dir, &generations, None)?;
        *current = None;
        Ok(())
    }

    /// Restore the atomic snapshot, falling back to the previous two-file format.
    pub(crate) async fn restore_from_disk(
        &self,
        dir: &Path,
        authorized_owner_ids: &[String],
        node_mesh_id: Option<&str>,
    ) -> anyhow::Result<Option<MeshPolicyPayload>> {
        let _model_intent_gate = self.model_intent_gate.lock().await;
        let state = match read_optional(dir.join(POLICY_STATE_FILE)).await? {
            Some(bytes) => serde_json::from_slice::<PolicyDiskState>(&bytes)?,
            None => {
                let legacy_generations = read_optional(dir.join("mesh_policy_gens.json"))
                    .await?
                    .map(|bytes| serde_json::from_slice::<HashMap<String, u32>>(&bytes))
                    .transpose()?
                    .unwrap_or_default();
                PolicyDiskState {
                    generations: HashMap::from([(String::new(), legacy_generations)]),
                    active_policy: read_optional(dir.join("mesh_policy.bin")).await?,
                }
            }
        };
        let mut owner_gens = self.owner_gens.write().await;
        for (mesh_id, incoming) in state.generations {
            let mesh_generations = owner_gens.entry(mesh_id).or_default();
            for (owner, generation) in incoming {
                let latest = mesh_generations.entry(owner).or_default();
                *latest = (*latest).max(generation);
            }
        }
        let Some(bytes) = state.active_policy else {
            return Ok(None);
        };
        let signed = SignedMeshPolicy::decode(bytes.as_slice())?;
        let payload = verify_policy(&signed, authorized_owner_ids, node_mesh_id)
            .map_err(anyhow::Error::msg)?;
        let mut current = self.current.write().await;
        let latest = owner_gens
            .entry(payload.mesh_id.clone())
            .or_default()
            .entry(payload.owner_id.clone())
            .or_default();
        if current.is_some() || *latest > payload.policy_gen {
            return Ok(None);
        }
        *latest = payload.policy_gen;
        *current = Some(StoredPolicy {
            signed,
            payload: payload.clone(),
        });
        Ok(Some(payload))
    }
}

async fn read_optional(path: std::path::PathBuf) -> std::io::Result<Option<Vec<u8>>> {
    match tokio::fs::read(path).await {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn policy_replaces(
    candidate: &MeshPolicyPayload,
    current: &MeshPolicyPayload,
    mesh_id: Option<&str>,
) -> bool {
    !matches_mesh_scope(current, mesh_id)
        || policy_expired(current)
        || candidate.policy_gen > current.policy_gen
        || (candidate.policy_gen == current.policy_gen && candidate.owner_id < current.owner_id)
}

fn verify_policy(
    incoming: &SignedMeshPolicy,
    authorized_owner_ids: &[String],
    node_mesh_id: Option<&str>,
) -> Result<MeshPolicyPayload, String> {
    let payload = match MeshPolicyPayload::decode(incoming.policy_payload_bytes.as_slice()) {
        Ok(p) => p,
        Err(e) => return Err(format!("decode error: {e}")),
    };
    if policy_expired(&payload) {
        return Err("policy has expired".into());
    }
    // Verify owner public key and signature before trusting any payload field.
    let vk = {
        let key_hex = &payload.owner_sign_public_key;
        let key_bytes_vec = match hex::decode(key_hex) {
            Ok(b) => b,
            Err(_) => {
                return Err("owner_sign_public_key is not valid hex".into());
            }
        };
        let key_arr: [u8; 32] = match key_bytes_vec.try_into() {
            Ok(a) => a,
            Err(_) => {
                return Err("owner_sign_public_key must be 32 bytes".into());
            }
        };
        match ed25519_dalek::VerifyingKey::from_bytes(&key_arr) {
            Ok(k) => k,
            Err(_) => {
                return Err("owner_sign_public_key is not a valid Ed25519 key".into());
            }
        }
    };
    // owner_id must be sha256(public_key) — prevents impersonation.
    let derived_owner_id = owner_id_from_verifying_key(&vk);
    if payload.owner_id != derived_owner_id {
        return Err("owner_id does not match sha256(owner_sign_public_key)".into());
    }
    // Reject policies from owners not on this node's trust list.
    // This prevents any valid Ed25519 key-pair from injecting policy.
    if !authorized_owner_ids
        .iter()
        .any(|id| id == &payload.owner_id)
    {
        return Err("owner_id is not authorised to control this node".into());
    }
    if !matches_mesh_scope(&payload, node_mesh_id) {
        return Err(format!(
            "policy mesh_id {:?} does not match this node's mesh_id {:?}",
            payload.mesh_id, node_mesh_id,
        ));
    }
    // Signature must cover the raw policy_payload_bytes.
    let sig_arr: [u8; 64] = match incoming.signature.as_slice().try_into() {
        Ok(a) => a,
        Err(_) => return Err("signature must be 64 bytes".into()),
    };
    let sig = ed25519_dalek::Signature::from_bytes(&sig_arr);
    if vk
        .verify_strict(&incoming.policy_payload_bytes, &sig)
        .is_err()
    {
        return Err("policy signature verification failed".into());
    }
    Ok(payload)
}

fn policy_expired(payload: &MeshPolicyPayload) -> bool {
    payload.expires_at_unix_ms != 0
        && std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
            >= u128::from(payload.expires_at_unix_ms)
}

pub(crate) fn matches_mesh_scope(payload: &MeshPolicyPayload, node_mesh_id: Option<&str>) -> bool {
    !payload.mesh_id.is_empty() && node_mesh_id == Some(payload.mesh_id.as_str())
}

#[cfg(test)]
mod model_intent_tests {
    use super::*;

    #[tokio::test]
    async fn an_inflight_intent_precedes_clear_and_queued_old_intents_are_rejected() {
        let store = PolicyStore::default();
        let payload = MeshPolicyPayload {
            policy_gen: 1,
            mesh_id: "mesh-a".into(),
            ..Default::default()
        };
        *store.current.write().await = Some(StoredPolicy {
            signed: SignedMeshPolicy::default(),
            payload: payload.clone(),
        });
        let generation = ModelIntentGeneration {
            owner_id: payload.owner_id.clone(),
            policy_gen: payload.policy_gen,
            mesh_id: payload.mesh_id.clone(),
        };
        assert!(
            store
                .guard_model_intent(&generation, Some("mesh-b"))
                .await
                .is_none()
        );
        let in_flight = store
            .guard_model_intent(&generation, Some("mesh-a"))
            .await
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let clearing = store.clear(dir.path());
        tokio::pin!(clearing);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), clearing.as_mut())
                .await
                .is_err()
        );
        drop(in_flight);
        clearing.await.unwrap();
        assert!(
            store
                .guard_model_intent(&generation, Some("mesh-a"))
                .await
                .is_none()
        );
    }

    fn sign_test_policy(mesh_id: &str, policy_gen: u32) -> (String, SignedMeshPolicy) {
        use ed25519_dalek::{Signer, SigningKey};
        let key = SigningKey::from_bytes(&[42; 32]);
        let verifying_key = key.verifying_key();
        let owner_id = owner_id_from_verifying_key(&verifying_key);
        let payload = MeshPolicyPayload {
            owner_id: owner_id.clone(),
            owner_sign_public_key: hex::encode(verifying_key.as_bytes()),
            mesh_id: mesh_id.to_string(),
            policy_gen,
            ..Default::default()
        };
        let policy_payload_bytes = payload.encode_to_vec();
        let signature = key.sign(&policy_payload_bytes).to_bytes().to_vec();
        (
            owner_id,
            SignedMeshPolicy {
                policy_payload_bytes,
                signature,
            },
        )
    }

    #[tokio::test]
    async fn unscoped_policy_is_rejected_and_another_mesh_cannot_restore_a_policy() {
        let dir = tempfile::tempdir().unwrap();
        let (owner, unscoped) = sign_test_policy("", 1);
        let (_, scoped) = sign_test_policy("mesh-a", 1);
        let authorized = [owner];
        let store = PolicyStore::default();

        for mesh_id in [None, Some("mesh-a")] {
            assert!(matches!(
                store
                    .update(unscoped.clone(), &authorized, mesh_id, dir.path())
                    .await,
                PolicyUpdateResult::Invalid(_)
            ));
        }
        assert!(matches!(
            store
                .update(scoped, &authorized, Some("mesh-a"), dir.path())
                .await,
            PolicyUpdateResult::Accepted { .. }
        ));

        let restarted = PolicyStore::default();
        assert!(
            restarted
                .restore_from_disk(dir.path(), &authorized, Some("mesh-b"))
                .await
                .is_err()
        );
        assert!(restarted.current().await.is_none());
    }

    #[tokio::test]
    async fn failed_persistence_leaves_policy_and_generation_retryable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(POLICY_STATE_FILE);
        std::fs::create_dir(&path).unwrap();
        let store = PolicyStore::default();
        let (owner, signed) = sign_test_policy("mesh-a", 1);
        assert!(matches!(
            store
                .update(
                    signed.clone(),
                    std::slice::from_ref(&owner),
                    Some("mesh-a"),
                    dir.path()
                )
                .await,
            PolicyUpdateResult::PersistenceFailed(_)
        ));
        assert!(store.current().await.is_none());
        std::fs::remove_dir(&path).unwrap();
        assert!(matches!(
            store
                .update(
                    signed,
                    std::slice::from_ref(&owner),
                    Some("mesh-a"),
                    dir.path()
                )
                .await,
            PolicyUpdateResult::Accepted {
                policy_gen: 1,
                applied: Some(_)
            }
        ));
        let restored = PolicyStore::default();
        assert_eq!(
            restored
                .restore_from_disk(dir.path(), &[owner], Some("mesh-a"))
                .await
                .unwrap()
                .unwrap()
                .policy_gen,
            1
        );
    }

    #[tokio::test]
    async fn clear_keeps_the_watermark_across_restarts_for_each_scope() {
        let dir = tempfile::tempdir().unwrap();
        let store = PolicyStore::default();
        let (owner, first) = sign_test_policy("mesh-a", 9);
        let (other_owner, other) = sign_test_policy("mesh-b", 1);
        assert_eq!(owner, other_owner);
        let owners = [owner];
        assert!(matches!(
            store
                .update(first.clone(), &owners, Some("mesh-a"), dir.path())
                .await,
            PolicyUpdateResult::Accepted { .. }
        ));
        store.clear(dir.path()).await.unwrap();

        let restarted = PolicyStore::default();
        assert!(
            restarted
                .restore_from_disk(dir.path(), &owners, Some("mesh-a"))
                .await
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            restarted
                .update(first, &owners, Some("mesh-a"), dir.path())
                .await,
            PolicyUpdateResult::Stale { current_gen: 9 }
        ));
        assert!(matches!(
            restarted
                .update(other, &owners, Some("mesh-b"), dir.path())
                .await,
            PolicyUpdateResult::Accepted {
                policy_gen: 1,
                applied: Some(_)
            }
        ));
    }
}
