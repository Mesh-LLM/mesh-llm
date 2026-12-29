//! What a client remembers between runs.
//!
//! A client starts on a new key every time unless `MESH_LLM_NODE_KEY_PATH` names
//! one, so it has no saved identity. These files keep its way back to its mesh,
//! apart from the saved identity of a node on the same account.

use crate::adopted_membership::{AdoptedMeshMembership, load_adopted_mesh_membership};
use crate::identity_persistence::{
    adopted_mesh_membership_path, enter_mode, identity_state_dir, load_last_mesh_id_at,
    write_state_file,
};
use anyhow::Result;
use std::path::PathBuf;

const LAST_MESH: &str = "client-last-mesh";
const ADOPTED_MEMBERSHIP: &str = "client-adopted-membership.json";
const WAS_PUBLIC: &str = "client-was-public";

fn state_file(name: &str) -> Result<PathBuf> {
    Ok(identity_state_dir()?.join(name))
}

/// Save the mesh ID of the last mesh a client joined.
pub fn save_client_last_mesh_id(mesh_id: &str) -> Result<()> {
    write_state_file(&state_file(LAST_MESH)?, mesh_id.as_bytes())
}

/// Load the mesh ID of the last mesh a client joined.
pub fn load_client_last_mesh_id() -> Option<String> {
    load_last_mesh_id_at(state_file(LAST_MESH))
}

/// Where a client keeps the signed membership that lets it back into a private
/// mesh after its invite expires.
pub fn client_adopted_membership_path() -> Result<PathBuf> {
    state_file(ADOPTED_MEMBERSHIP)
}

/// Load a client's membership. One that has none yet gets the saved identity's,
/// where clients kept theirs before they had a file of their own.
pub fn load_client_adopted_membership() -> Result<Option<AdoptedMeshMembership>> {
    match load_adopted_mesh_membership(&client_adopted_membership_path()?)? {
        None => load_adopted_mesh_membership(&adopted_mesh_membership_path()?),
        own => Ok(own),
    }
}

/// Start a client in public or private mode, forgetting its mesh if its last
/// run was in the other one.
pub fn enter_client_mode(public: bool) -> Result<()> {
    let files = [
        ("client's last mesh", state_file(LAST_MESH)?),
        ("client's mesh membership", state_file(ADOPTED_MEMBERSHIP)?),
    ];
    match enter_mode(&state_file(WAS_PUBLIC)?, &files, public) {
        // Nothing of a private mesh is left, so an unmarked client can go public.
        // What it saves then counts as private, and its next public start forgets it.
        Err(error)
            if public
                && files
                    .iter()
                    .all(|(_, file)| matches!(file.try_exists(), Ok(false))) =>
        {
            tracing::warn!("cannot mark this client as public: {error:#}");
            Ok(())
        }
        entered => entered,
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A state folder that can't be found is an error, as it is for a saved
    /// identity, and not a folder somewhere else.
    #[test]
    fn a_client_without_a_state_folder_gets_an_error() {
        const CHILD: &str = "MESH_LLM_TEST_NO_STATE_FOLDER";
        if std::env::var_os(CHILD).is_some() {
            let gone = tempfile::tempdir().unwrap();
            std::env::set_current_dir(gone.path()).unwrap();
            gone.close().unwrap();
            assert!(enter_client_mode(true).is_err());
            assert!(save_client_last_mesh_id("mesh").is_err());
            assert!(client_adopted_membership_path().is_err());
            assert_eq!(load_client_last_mesh_id(), None);
            return;
        }
        // The folder goes missing with the working directory a relative key path
        // needs, and that is shared by the whole process.
        let home = tempfile::tempdir().unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "client_state::tests::a_client_without_a_state_folder_gets_an_error",
            ])
            .env(CHILD, "1")
            .env("MESH_LLM_NODE_KEY_PATH", "relative-node.key")
            .env("MESH_LLM_TEST_HOME", home.path())
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(home.path().read_dir().unwrap().count(), 0);
    }
}
