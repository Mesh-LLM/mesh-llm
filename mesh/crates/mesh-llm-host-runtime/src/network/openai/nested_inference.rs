//! One-use host facts about a plugin's nested inference calls: the
//! single-model and exclusive-GPU capabilities, and the turn that made them.
//!
//! The plugin bridge mints a fresh request identity before its loopback call.
//! Only an identity registered here can bypass an automatic virtual override or
//! take over a parent's exchange and nonce; neither a JSON field nor an
//! arbitrary HTTP header grants that authority.
use super::client_nonce::ClientNonce;
use crate::plugin::nested_exchanges::ParentTurn;
use mesh_llm_events::logging::identifiers::RequestId;
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

fn pending() -> &'static Mutex<HashSet<RequestId>> {
    static PENDING: OnceLock<Mutex<HashSet<RequestId>>> = OnceLock::new();
    PENDING.get_or_init(Mutex::default)
}

pub(super) struct SingleModelCapability(RequestId);

impl SingleModelCapability {
    pub(super) fn new() -> Self {
        let id = RequestId::new();
        pending().lock().unwrap().insert(id);
        Self(id)
    }

    pub(super) fn request_id(&self) -> RequestId {
        self.0
    }
}

impl Drop for SingleModelCapability {
    fn drop(&mut self) {
        pending().lock().unwrap().remove(&self.0);
    }
}

fn pending_exclusive_gpu() -> &'static Mutex<HashSet<RequestId>> {
    static PENDING: OnceLock<Mutex<HashSet<RequestId>>> = OnceLock::new();
    PENDING.get_or_init(Mutex::default)
}

pub(super) struct ExclusiveGpuCallerCapability(RequestId);

impl ExclusiveGpuCallerCapability {
    pub(super) fn new(id: RequestId) -> Self {
        pending_exclusive_gpu().lock().unwrap().insert(id);
        Self(id)
    }
}

impl Drop for ExclusiveGpuCallerCapability {
    fn drop(&mut self) {
        pending_exclusive_gpu().lock().unwrap().remove(&self.0);
    }
}

pub(super) fn consume_exclusive_gpu_caller(id: RequestId) -> bool {
    pending_exclusive_gpu().lock().unwrap().remove(&id)
}

fn pending_parents() -> &'static Mutex<HashMap<RequestId, ParentTurn>> {
    static PENDING: OnceLock<Mutex<HashMap<RequestId, ParentTurn>>> = OnceLock::new();
    PENDING.get_or_init(Mutex::default)
}

/// Names the turn a nested call belongs to, for the ingress that reads
/// the call. Nothing on the wire carries it, so a client cannot claim one.
pub(super) struct ParentExchange(RequestId);

impl ParentExchange {
    pub(super) fn new(id: RequestId, turn: ParentTurn) -> Self {
        pending_parents().lock().unwrap().insert(id, turn);
        Self(id)
    }

    pub(super) fn request_id(&self) -> RequestId {
        self.0
    }
}

impl Drop for ParentExchange {
    fn drop(&mut self) {
        pending_parents().lock().unwrap().remove(&self.0);
    }
}

pub(super) fn consume_parent_exchange(id: RequestId) -> Option<String> {
    pending_parents().lock().unwrap().remove(&id)?.exchange_id
}

/// The nonce of the turn that made the nested call `id`.
pub(super) fn client_nonce(id: RequestId) -> Option<ClientNonce> {
    let parents = pending_parents().lock().unwrap();
    parents.get(&id).map(|turn| turn.client_nonce.clone())
}

pub(super) fn consume(id: RequestId) -> bool {
    pending().lock().unwrap().remove(&id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_identity_does_not_grant_override_bypass() {
        assert!(!consume(RequestId::new()));
        let capability = SingleModelCapability::new();
        assert!(consume(capability.request_id()));
        assert!(!consume(capability.request_id()));
    }

    #[test]
    fn a_parent_exchange_is_named_once_and_only_for_its_own_call() {
        let id = RequestId::new();
        let turn = ParentTurn {
            exchange_id: Some("outer".into()),
            client_nonce: ClientNonce::mint(),
        };
        let parent = ParentExchange::new(id, turn.clone());
        assert_eq!(consume_parent_exchange(RequestId::new()), None);
        assert_eq!(client_nonce(RequestId::new()), None);
        assert_eq!(client_nonce(id), Some(turn.client_nonce.clone()));
        assert_eq!(consume_parent_exchange(id).as_deref(), Some("outer"));
        assert_eq!(consume_parent_exchange(id), None);
        drop(parent);

        assert_eq!(client_nonce(id), None);
        drop(ParentExchange::new(id, turn));
        assert_eq!(consume_parent_exchange(id), None);
    }

    #[test]
    fn abandoned_nested_call_revokes_its_capability() {
        let capability = SingleModelCapability::new();
        let id = capability.request_id();
        drop(capability);
        assert!(!consume(id));
    }
}
