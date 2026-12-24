//! Whose saved state under `~/.mesh-llm` a run of this node may use.

use super::NodeRole;
use super::node::uses_ephemeral_key;
use anyhow::Result;
use mesh_llm_membership::adopted_membership::{
    AdoptedMeshMembership, load_adopted_mesh_membership,
};
use mesh_llm_membership::client_state;
use std::path::PathBuf;

/// Decided by the key the run starts with. A run on a throwaway key is not the
/// saved identity, so it does not take that identity's Nostr key, mesh ID,
/// genesis policy or last mesh, and does not change or delete the files kept
/// through here. `peer_blocks.json` and `receipt-evidence/` are kept
/// elsewhere, and such a run still shares them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateOwner {
    /// The saved node key: the run is that identity.
    NodeKey,
    /// A client that got a throwaway key by default. It remembers its mesh in
    /// files of its own.
    Client,
    /// A run that asked for a throwaway key with `MESH_LLM_EPHEMERAL_KEY`. It
    /// remembers nothing.
    Nobody,
}

impl StateOwner {
    pub(crate) fn for_role(role: &NodeRole) -> Self {
        let ephemeral_requested = std::env::var_os("MESH_LLM_EPHEMERAL_KEY").is_some();
        let node_key_path = std::env::var_os("MESH_LLM_NODE_KEY_PATH");
        if !uses_ephemeral_key(role, ephemeral_requested, node_key_path.as_deref()) {
            Self::NodeKey
        } else if ephemeral_requested {
            Self::Nobody
        } else {
            Self::Client
        }
    }

    /// The mesh this run prefers to rejoin.
    pub(crate) fn load_last_mesh_id(self) -> Option<String> {
        match self {
            Self::NodeKey => mesh_llm_membership::load_last_mesh_id(),
            Self::Client => client_state::load_client_last_mesh_id(),
            Self::Nobody => None,
        }
    }

    /// The preference is only a hint, so a failed save stops nothing.
    pub(crate) fn save_last_mesh_id(self, mesh_id: &str) {
        let saved = match self {
            Self::NodeKey => mesh_llm_membership::save_last_mesh_id(mesh_id),
            Self::Client => client_state::save_client_last_mesh_id(mesh_id),
            Self::Nobody => Ok(()),
        };
        if let Err(error) = saved {
            tracing::warn!(error = %error, "failed to save last mesh ID");
        }
    }

    /// Where this run saves the membership that lets it back into its mesh.
    pub(crate) fn adopted_membership_path(self) -> Result<Option<PathBuf>> {
        match self {
            Self::NodeKey => mesh_llm_membership::adopted_mesh_membership_path().map(Some),
            Self::Client => client_state::client_adopted_membership_path().map(Some),
            Self::Nobody => Ok(None),
        }
    }

    pub(crate) fn load_adopted_membership(self) -> Result<Option<AdoptedMeshMembership>> {
        match self {
            Self::NodeKey => {
                load_adopted_mesh_membership(&mesh_llm_membership::adopted_mesh_membership_path()?)
            }
            Self::Client => client_state::load_client_adopted_membership(),
            Self::Nobody => Ok(None),
        }
    }
}
