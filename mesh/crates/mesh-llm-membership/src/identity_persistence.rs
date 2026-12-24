use anyhow::{Context, Result};
use iroh::SecretKey;

/// Generate a mesh ID for a new mesh.
/// Named meshes: `sha256("mesh-llm:" + name + ":" + nostr_pubkey)` — deterministic, unique per creator.
/// Unnamed meshes: random UUID, persisted to `~/.mesh-llm/mesh-id`.
pub fn generate_mesh_id(name: Option<&str>, nostr_pubkey: Option<&str>) -> Result<String> {
    if let Some(name) = name {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(b"mesh-llm:");
        hasher.update(name.as_bytes());
        hasher.update(b":");
        hasher.update(nostr_pubkey.unwrap_or_default().as_bytes());
        Ok(hex::encode(hasher.finalize()))
    } else {
        generate_random_mesh_id_at(&mesh_id_path()?)
    }
}

/// A mesh ID for one run, saved nowhere.
pub fn random_mesh_id() -> String {
    format!(
        "{:016x}{:016x}",
        rand::random::<u64>(),
        rand::random::<u64>()
    )
}

pub(crate) fn generate_random_mesh_id_at(path: &std::path::Path) -> Result<String> {
    match std::fs::read_to_string(path) {
        Ok(id) => {
            let id = id.trim().to_string();
            if !id.is_empty() {
                return Ok(id);
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    }
    let id = random_mesh_id();
    write_state_file(path, id.as_bytes())?;
    Ok(id)
}

/// Replace a state file in one step, readable by its owner only. A run that is
/// killed meanwhile leaves the old content or the new, never a part of it.
pub(crate) fn write_state_file(path: &std::path::Path, content: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    mesh_llm_identity::keystore::write_keystore_bytes_atomically(path, content)
        .with_context(|| format!("write {}", path.display()))
}

pub(crate) fn mesh_id_path() -> Result<std::path::PathBuf> {
    Ok(identity_state_dir()?.join("mesh-id"))
}

pub fn mesh_genesis_policy_path() -> Result<std::path::PathBuf> {
    Ok(identity_state_dir()?.join("mesh-genesis-policy.json"))
}

pub fn adopted_mesh_membership_path() -> Result<std::path::PathBuf> {
    Ok(identity_state_dir()?.join("mesh-adopted-membership.json"))
}

/// Save the mesh ID of the last mesh we successfully joined.
pub fn save_last_mesh_id(mesh_id: &str) -> Result<()> {
    write_state_file(&identity_state_dir()?.join("last-mesh"), mesh_id.as_bytes())
}

/// Load the mesh ID of the last mesh we successfully joined.
///
/// A key-path resolution failure yields `None` (no sticky mesh) rather than
/// reading the default identity's `last-mesh`; the callers only use this as
/// a scoring hint, so there is nothing to propagate beyond the warning.
pub fn load_last_mesh_id() -> Option<String> {
    load_last_mesh_id_at(identity_state_dir().map(|dir| dir.join("last-mesh")))
}

pub(crate) fn load_last_mesh_id_at(path: Result<std::path::PathBuf>) -> Option<String> {
    let path = path
        .inspect_err(|error| {
            tracing::warn!("cannot resolve identity state dir for last-mesh: {error:#}");
        })
        .ok()?;
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

// ---------------------------------------------------------------------------
// Public-to-private identity transition
// ---------------------------------------------------------------------------

/// Return the state directory owned by the active node key.
///
/// The historical default key keeps using `~/.mesh-llm`, while an explicit
/// key path gets a private namespace under `~/.mesh-llm/identities`. This
/// prevents one process from rotating another process's Nostr and mesh state.
///
/// A key-path resolution failure (for example a relative
/// `MESH_LLM_NODE_KEY_PATH` when the working directory is gone) is an error
/// rather than a fallback to the default namespace, so a custom-key process
/// never reads or rotates the default identity's state by accident.
pub fn identity_state_dir() -> Result<std::path::PathBuf> {
    let home = identity_home_dir();
    let active_key_path = default_node_key_path()?;
    Ok(identity_state_dir_for(&home, &active_key_path))
}

/// Where the active node key's ownership certificate is saved: with the rest of
/// that identity's state, so a second node with its own key path leaves the
/// default identity's certificate alone.
pub fn node_ownership_path() -> Result<std::path::PathBuf> {
    node_ownership_path_for(&default_node_key_path()?)
}

/// The same for the node that uses this key file, whether or not it is the
/// active one.
pub fn node_ownership_path_for(key_path: &std::path::Path) -> Result<std::path::PathBuf> {
    let key_path = absolute_key_path(key_path.to_owned())?;
    Ok(identity_state_dir_for(&identity_home_dir(), &key_path).join("node-ownership.json"))
}

pub fn identity_home_dir() -> std::path::PathBuf {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(home) = std::env::var_os("MESH_LLM_TEST_HOME") {
        return home.into();
    }
    dirs::home_dir().unwrap_or_else(|| std::path::PathBuf::from("."))
}

fn identity_state_dir_for(
    home: &std::path::Path,
    active_key_path: &std::path::Path,
) -> std::path::PathBuf {
    let dir = home.join(".mesh-llm");
    if active_key_path == dir.join("key") {
        return dir;
    }
    dir.join("identities")
        .join(key_path_digest(active_key_path))
}

fn key_path_digest(path: &std::path::Path) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(key_path_bytes(path));
    hex::encode(hasher.finalize())
}

#[cfg(unix)]
fn key_path_bytes(path: &std::path::Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    path.as_os_str().as_bytes().to_vec()
}

#[cfg(windows)]
fn key_path_bytes(path: &std::path::Path) -> Vec<u8> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str()
        .encode_wide()
        .flat_map(u16::to_le_bytes)
        .collect()
}

#[cfg(not(any(unix, windows)))]
fn key_path_bytes(path: &std::path::Path) -> Vec<u8> {
    path.to_string_lossy().as_bytes().to_vec()
}

pub(crate) fn was_public_path() -> Result<std::path::PathBuf> {
    let home = identity_home_dir();
    let active_key_path = default_node_key_path()?;
    Ok(was_public_path_for(&home, &active_key_path))
}

fn was_public_path_for(
    home: &std::path::Path,
    active_key_path: &std::path::Path,
) -> std::path::PathBuf {
    identity_state_dir_for(home, active_key_path).join("was-public")
}

/// What the marker holds while the state next to it is being deleted. Any other
/// content means public, and no marker means private.
const ROTATING: &[u8] = b"rotating";

/// A file that a rotation deletes, and what an error calls it: errors shown to
/// the user have their paths removed.
pub(crate) type StateFile = (&'static str, std::path::PathBuf);

/// Start in public or private mode. State from the other mode is deleted first,
/// and so is state whose deletion was cut short, whichever mode that was for.
pub(crate) fn enter_mode(
    marker: &std::path::Path,
    state_files: &[StateFile],
    public: bool,
) -> Result<()> {
    let old_marker = match std::fs::read(marker) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            return Err(error).with_context(|| format!("inspect {}", marker.display()));
        }
        read => read,
    };
    let state_is_from_this_mode = match &old_marker {
        Ok(content) => public && content != ROTATING,
        Err(_) => !public,
    };
    if state_is_from_this_mode {
        return Ok(());
    }
    clear_state(marker, old_marker, state_files)?;
    if public {
        write_state_file(marker, b"1")?;
    }
    Ok(())
}

/// The marker says that a deletion is under way before the first file goes, and
/// goes last. So no start can mix what is left with new state. If a file can't be
/// deleted while none is gone yet, the old state is whole and keeps its marker.
///
/// `old_marker` is what the caller read, and is not read again: another start
/// may have written the marker since.
fn clear_state(
    marker: &std::path::Path,
    old_marker: std::io::Result<Vec<u8>>,
    state_files: &[StateFile],
) -> Result<()> {
    // A first start has nothing to delete. Marking a deletion would only give
    // another first start time to save its key, for this one to delete.
    if is_not_found(&old_marker)
        && state_files
            .iter()
            .all(|(_, file)| is_not_found(&std::fs::symlink_metadata(file)))
    {
        return Ok(());
    }
    write_state_file(marker, ROTATING)?;
    let mut any_deleted = false;
    for (name, file) in state_files {
        match remove_state_file(name, file) {
            Ok(deleted) => any_deleted |= deleted,
            Err(error) => {
                if !any_deleted && let Err(undo) = restore_marker(marker, old_marker) {
                    tracing::warn!("cannot undo the start of a rotation: {undo:#}");
                }
                return Err(error);
            }
        }
    }
    remove_state_file("public mode marker", marker).map(drop)
}

fn is_not_found<T>(result: &std::io::Result<T>) -> bool {
    matches!(result, Err(error) if error.kind() == std::io::ErrorKind::NotFound)
}

fn restore_marker(marker: &std::path::Path, old: std::io::Result<Vec<u8>>) -> Result<()> {
    match old {
        Ok(content) => write_state_file(marker, &content),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(std::fs::remove_file(marker)?)
        }
        Err(error) => Err(error.into()),
    }
}

/// Returns whether there was a file to delete. Several nodes can start at once,
/// so a file another one removed is fine.
fn remove_state_file(name: &str, path: &std::path::Path) -> Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => {
            tracing::info!("Cleared {}", path.display());
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("remove the {name} {}", path.display())),
    }
}

/// Enter public mode, rotating a previously private node/mesh identity first.
/// Repeated public starts preserve identity. Owner credentials are not rotated.
pub fn mark_was_public() -> Result<()> {
    let home = identity_home_dir();
    let key_path = default_node_key_path()?;
    mark_was_public_at(&home, &key_path)
}

fn mark_was_public_at(home: &std::path::Path, active_key_path: &std::path::Path) -> Result<()> {
    enter_mode(
        &was_public_path_for(home, active_key_path),
        &identity_files(home, active_key_path),
        true,
    )
}

/// Returns true if the previous run was public, or if a rotation was cut short
/// (marker file exists). Either way a private start has to clear the identity.
pub fn was_previously_public() -> Result<bool> {
    Ok(was_public_path()?.exists())
}

#[cfg(test)]
fn was_previously_public_at(home: &std::path::Path, active_key_path: &std::path::Path) -> bool {
    was_public_path_for(home, active_key_path).exists()
}

/// Clear identity files (key, nostr.nsec, mesh-id, last-mesh, and the marker for
/// the active key) so the next start gets a completely fresh identity. Called
/// when crossing the public/private boundary in either direction. Owner
/// credentials and trust-store settings are deliberately preserved.
pub fn clear_public_identity() -> Result<()> {
    let home = identity_home_dir();
    let key_path = default_node_key_path()?;
    clear_public_identity_at(&home, &key_path)
}

fn clear_public_identity_at(
    home: &std::path::Path,
    active_key_path: &std::path::Path,
) -> Result<()> {
    let marker = was_public_path_for(home, active_key_path);
    clear_state(
        &marker,
        std::fs::read(&marker),
        &identity_files(home, active_key_path),
    )
}

/// The files that make up one identity, in the order a rotation deletes them.
fn identity_files(home: &std::path::Path, active_key_path: &std::path::Path) -> [StateFile; 6] {
    let state_dir = identity_state_dir_for(home, active_key_path);
    [
        // The active key may live outside ~/.mesh-llm when a second process uses
        // MESH_LLM_NODE_KEY_PATH. Rotate that key too; otherwise a public-to-private
        // transition claims to rotate identity and immediately reloads the old key.
        ("saved node key", active_key_path.to_path_buf()),
        ("saved Nostr key", state_dir.join("nostr.nsec")),
        ("saved mesh ID", state_dir.join("mesh-id")),
        ("saved last mesh", state_dir.join("last-mesh")),
        (
            "saved mesh membership",
            state_dir.join("mesh-adopted-membership.json"),
        ),
        (
            "saved mesh policy",
            state_dir.join("mesh-genesis-policy.json"),
        ),
    ]
}

/// Load secret key from ~/.mesh-llm/key, or create a new one and save it.
pub async fn load_or_create_key() -> Result<SecretKey> {
    let key_path = default_node_key_path()?;
    if key_path.exists() {
        let key = load_node_key_from_path(&key_path)?;
        tracing::info!("Loaded key from {}", key_path.display());
        return Ok(key);
    }

    let key = SecretKey::generate();
    save_node_key_to_path(&key_path, &key)?;
    tracing::info!("Generated new key, saved to {}", key_path.display());
    Ok(key)
}

pub fn default_node_key_path() -> Result<std::path::PathBuf> {
    #[cfg(any(test, feature = "test-support"))]
    if std::env::var_os("MESH_LLM_TEST_HOME").is_some()
        && std::env::var_os("MESH_LLM_NODE_KEY_PATH").is_none_or(|path| path.is_empty())
    {
        return Ok(identity_home_dir().join(".mesh-llm").join("key"));
    }
    absolute_key_path(mesh_llm_identity::default_node_key_path()?)
}

/// An identity's state is found by its key path, so one file has to give one
/// path however it was written.
fn absolute_key_path(path: std::path::PathBuf) -> Result<std::path::PathBuf> {
    if path.is_absolute() {
        return Ok(path);
    }
    Ok(std::env::current_dir()
        .context("resolve a relative node key path")?
        .join(path))
}

pub fn load_node_key_from_path(path: &std::path::Path) -> Result<SecretKey> {
    Ok(SecretKey::from_bytes(
        &mesh_llm_identity::load_node_key_bytes_from_path(path)?,
    ))
}

pub fn save_node_key_to_path(path: &std::path::Path, key: &SecretKey) -> Result<()> {
    mesh_llm_identity::save_node_key_bytes_to_path(path, &key.to_bytes())?;
    Ok(())
}

#[cfg(test)]
mod clear_identity_tests {
    use super::*;
    use serial_test::serial;
    use std::ffi::OsString;

    struct NodeKeyPathEnvGuard(Option<OsString>);

    impl NodeKeyPathEnvGuard {
        fn set(value: &str) -> Self {
            let previous = std::env::var_os("MESH_LLM_NODE_KEY_PATH");
            // SAFETY: this guard is used only by #[serial] tests and restores the prior value.
            unsafe { std::env::set_var("MESH_LLM_NODE_KEY_PATH", value) };
            Self(previous)
        }
    }

    impl Drop for NodeKeyPathEnvGuard {
        fn drop(&mut self) {
            match self.0.take() {
                Some(value) => {
                    // SAFETY: this guard is used only by #[serial] tests and restores the prior value.
                    unsafe { std::env::set_var("MESH_LLM_NODE_KEY_PATH", value) }
                }
                None => {
                    // SAFETY: this guard is used only by #[serial] tests and restores the prior value.
                    unsafe { std::env::remove_var("MESH_LLM_NODE_KEY_PATH") }
                }
            }
        }
    }

    #[test]
    fn public_transition_forgets_only_active_membership() {
        let root = tempfile::tempdir().expect("identity root");
        let home = root.path();
        let first = home.join("first.key");
        let second = home.join("second.key");
        for key in [&first, &second] {
            let dir = identity_state_dir_for(home, key);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("mesh-adopted-membership.json"), b"private").unwrap();
        }
        mark_was_public_at(home, &first).unwrap();
        assert!(
            !identity_state_dir_for(home, &first)
                .join("mesh-adopted-membership.json")
                .exists()
        );
        assert!(
            identity_state_dir_for(home, &second)
                .join("mesh-adopted-membership.json")
                .exists()
        );
    }

    #[test]
    fn both_mode_transitions_rotate_but_public_restarts_preserve_identity() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path();
        let key = home.join(".mesh-llm/key");
        let dir = identity_state_dir_for(home, &key);
        std::fs::create_dir_all(&dir).unwrap();
        let node_files = [
            "key",
            "nostr.nsec",
            "mesh-id",
            "last-mesh",
            "mesh-genesis-policy.json",
            "mesh-adopted-membership.json",
        ];
        std::fs::write(dir.join("owner-keystore.json"), b"owner").unwrap();
        for name in node_files {
            std::fs::write(dir.join(name), b"private").unwrap();
        }
        mark_was_public_at(home, &key).unwrap();
        for name in node_files {
            assert!(!dir.join(name).exists(), "private {name} survived");
        }
        for name in node_files {
            std::fs::write(dir.join(name), b"public").unwrap();
        }
        mark_was_public_at(home, &key).unwrap();
        for name in node_files {
            assert_eq!(std::fs::read(dir.join(name)).unwrap(), b"public");
        }
        clear_public_identity_at(home, &key).unwrap();
        for name in node_files {
            assert!(!dir.join(name).exists(), "public {name} survived");
        }
        assert!(!was_previously_public_at(home, &key));
        assert_eq!(
            std::fs::read(dir.join("owner-keystore.json")).unwrap(),
            b"owner"
        );
    }

    /// Another first start can mark the folder as public after this one has looked
    /// at the marker, and save its key there next.
    #[test]
    fn a_first_start_goes_by_the_marker_it_has_read() {
        let root = tempfile::tempdir().unwrap();
        let marker = root.path().join("was-public");
        std::fs::write(&marker, "1").unwrap();

        let no_marker = Err(std::io::ErrorKind::NotFound.into());
        let files = [("saved node key", root.path().join("key"))];
        clear_state(&marker, no_marker, &files).unwrap();

        assert_eq!(std::fs::read_to_string(&marker).ok().as_deref(), Some("1"));
    }

    #[test]
    fn custom_rotation_preserves_default_and_clears_owned_state() {
        let root = tempfile::tempdir().expect("temp identity root");
        let home = root.path().join("home");
        let state_dir = home.join(".mesh-llm");
        let custom_key = root.path().join("second-node.key");
        let custom_state_dir = identity_state_dir_for(&home, &custom_key);
        std::fs::create_dir_all(&state_dir).expect("create state dir");
        std::fs::create_dir_all(&custom_state_dir).expect("create custom state dir");
        std::fs::write(&custom_key, b"public custom key").expect("write custom key");
        for name in ["key", "nostr.nsec", "mesh-id", "last-mesh"] {
            std::fs::write(state_dir.join(name), b"public state").expect("write public state");
        }
        for name in ["nostr.nsec", "mesh-id", "last-mesh"] {
            std::fs::write(custom_state_dir.join(name), b"custom public state")
                .expect("write custom public state");
        }
        let marker = was_public_path_for(&home, &custom_key);
        std::fs::write(&marker, b"public state").expect("write public marker");

        clear_public_identity_at(&home, &custom_key).expect("clear public identity");

        assert!(!custom_key.exists());
        for name in ["key", "nostr.nsec", "mesh-id", "last-mesh"] {
            assert!(state_dir.join(name).exists(), "default {name} was removed");
        }
        for name in ["nostr.nsec", "mesh-id", "last-mesh"] {
            assert!(
                !custom_state_dir.join(name).exists(),
                "custom {name} was not removed"
            );
        }
        assert!(!marker.exists());
    }

    #[test]
    fn public_transition_preserves_the_other_custom_key_marker() {
        let root = tempfile::tempdir().expect("temp identity root");
        let home = root.path().join("home");
        let state_dir = home.join(".mesh-llm");
        let first_key = root.path().join("first-node.key");
        let second_key = root.path().join("second-node.key");
        std::fs::create_dir_all(&state_dir).expect("create state dir");
        std::fs::write(&first_key, b"first public key").expect("write first key");
        std::fs::write(&second_key, b"second private key").expect("write second key");

        mark_was_public_at(&home, &first_key).expect("mark first key public");

        assert!(was_previously_public_at(&home, &first_key));
        assert!(!was_previously_public_at(&home, &second_key));
        assert!(second_key.exists());

        // A later public run for the second process gets its own marker, and
        // clearing the first process must preserve it.
        mark_was_public_at(&home, &second_key).expect("mark second key public");
        assert!(was_previously_public_at(&home, &second_key));
        // Public startup generates the replacement key after the transition.
        std::fs::write(&second_key, b"second public key").expect("new second key");

        clear_public_identity_at(&home, &first_key).expect("clear first identity");
        assert!(!first_key.exists());
        assert!(second_key.exists());
        assert!(was_previously_public_at(&home, &second_key));
    }

    #[test]
    fn default_key_keeps_legacy_marker_mapping() {
        let root = tempfile::tempdir().expect("temp identity root");
        let home = root.path().join("home");
        let state_dir = home.join(".mesh-llm");
        let default_key = state_dir.join("key");
        std::fs::create_dir_all(&state_dir).expect("create state dir");
        std::fs::write(&default_key, b"default public key").expect("write default key");
        std::fs::write(state_dir.join("was-public"), b"public state").expect("write legacy marker");

        assert_eq!(
            was_public_path_for(&home, &default_key),
            state_dir.join("was-public")
        );
        assert!(was_previously_public_at(&home, &default_key));

        clear_public_identity_at(&home, &default_key).expect("clear default identity");
        assert!(!default_key.exists());
        assert!(!state_dir.join("was-public").exists());
    }

    #[test]
    #[serial]
    fn relative_custom_key_paths_resolve_before_use() {
        let _env = NodeKeyPathEnvGuard::set("relative-node.key");
        let expected = std::env::current_dir()
            .expect("current dir")
            .join("relative-node.key");

        assert_eq!(
            default_node_key_path().expect("resolve node key path"),
            expected
        );
        assert!(expected.is_absolute());
    }

    #[test]
    #[serial]
    fn a_custom_key_keeps_its_ownership_certificate_in_its_own_state() {
        let default_state = identity_home_dir().join(".mesh-llm");
        let default_key = default_state.join("key");
        let paths = [default_key, default_state.join("second.key")].map(|key| {
            let _env = NodeKeyPathEnvGuard::set(key.to_str().expect("UTF-8 home"));
            assert_eq!(
                node_ownership_path().unwrap().parent().unwrap(),
                identity_state_dir().unwrap()
            );
            node_ownership_path().unwrap()
        });
        assert_eq!(paths[0], default_state.join("node-ownership.json"));
        assert!(paths[1].starts_with(default_state.join("identities")));

        // A key named on its own gives the same place, whichever is active.
        let _env = NodeKeyPathEnvGuard::set("second.key");
        assert_eq!(
            node_ownership_path_for(&default_state.join("key")).unwrap(),
            paths[0]
        );
        assert_eq!(
            node_ownership_path_for(&default_state.join("second.key")).unwrap(),
            paths[1]
        );
        assert_eq!(
            node_ownership_path_for("second.key".as_ref()).unwrap(),
            node_ownership_path().unwrap()
        );
    }

    #[cfg(unix)]
    #[test]
    fn key_path_digest_preserves_non_utf8_path_bytes() {
        use std::os::unix::ffi::OsStringExt;

        let first =
            std::path::PathBuf::from(OsString::from_vec(vec![b'n', b'o', b'd', b'e', 0x80]));
        let second =
            std::path::PathBuf::from(OsString::from_vec(vec![b'n', b'o', b'd', b'e', 0x81]));

        assert_ne!(key_path_digest(&first), key_path_digest(&second));
    }
}
