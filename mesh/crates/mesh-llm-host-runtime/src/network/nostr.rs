//! Publish and discover mesh-llm meshes via Nostr relays.
//!
//! A running mesh publishes a replaceable event (kind 31990, d-tag "mesh-llm")
//! containing bootstrap metadata, a join token, served models, VRAM, node count, etc.
//! Other nodes can discover available meshes and auto-join.

mod auto;
mod contracts;
mod discovery;
mod keys;
mod model_packs;
mod publish;

pub use auto::{AutoDecision, RankedMesh, is_auto_eligible, rank_meshes, score_mesh, smart_auto};
pub(crate) use contracts::printable_text;
pub use contracts::{DEFAULT_RELAYS, DiscoveredMesh, MeshListing};
pub use discovery::{MeshFilter, RelayHealth, discover, discover_with_health};
pub(crate) use keys::node_keys;
pub use keys::rotate_keys;
pub use model_packs::default_models_for_vram;
pub(crate) use model_packs::small_node_default_model;
pub(crate) use publish::collect_available_models;
pub use publish::{
    PublishLoopConfig, PublishStateUpdate, Publisher, publish_loop, publish_watchdog,
};

fn default_tls_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::aws_lc_rs::default_provider()
}

pub(super) fn install_default_tls_provider() {
    let _ = default_tls_provider().install_default();
}

#[cfg(test)]
mod tls_provider_tests {
    use super::*;

    #[test]
    fn default_tls_provider_prefers_hybrid_post_quantum_key_exchange() {
        let provider = default_tls_provider();
        assert_eq!(
            provider.kx_groups.first().map(|group| group.name()),
            Some(rustls::NamedGroup::X25519MLKEM768)
        );
    }
}
