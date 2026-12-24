use super::RuntimeOptions;
use crate::mesh::{self, NodeRole, state_owner::StateOwner};
use crate::network::discovery as mesh_discovery;
use anyhow::Result;
use mesh_llm_events::{OutputEvent, emit_event};
use mesh_llm_membership::client_state::enter_client_mode;

pub(super) fn emit_private_mesh_name_warning(options: &RuntimeOptions) {
    let Some(mesh_name) = options
        .mesh_name
        .as_ref()
        .filter(|_| !options.publish && !options.auto && options.discover.is_none())
    else {
        return;
    };

    let _ = emit_event(OutputEvent::Info {
        message: format!(
            "Mesh named '{}' — private by default. Add --publish to make it publicly discoverable.",
            mesh_name
        ),
        context: None,
    });
}

pub(super) fn startup_role(options: &RuntimeOptions) -> NodeRole {
    if options.client {
        NodeRole::Client
    } else {
        NodeRole::Worker
    }
}

pub(super) fn state_owner(options: &RuntimeOptions) -> StateOwner {
    StateOwner::for_role(&startup_role(options))
}

pub(super) fn handle_public_identity_transition(options: &RuntimeOptions) -> Result<()> {
    let is_public = options.mesh_discovery_mode == mesh_discovery::MeshDiscoveryMode::Nostr
        && (options.auto || options.publish || options.discover.is_some());
    // The saved identity takes no part in a run on a throwaway key. It stays on
    // the side it was last used on, so its own next start still sees a crossing.
    match state_owner(options) {
        StateOwner::NodeKey => {}
        StateOwner::Client => return enter_client_mode(is_public),
        StateOwner::Nobody => return Ok(()),
    }
    if is_public {
        mesh::mark_was_public()?;
        return Ok(());
    }

    if mesh::was_previously_public()? {
        let _ = emit_event(OutputEvent::Info {
            message: "Previous run was public — rotating identity for private mesh".to_string(),
            context: None,
        });
        mesh::clear_public_identity()?;
    }
    Ok(())
}
