//! What a start does with the identity saved on the account.

use super::auto_join::EnvVarGuard;
use super::*;
use crate::mesh::state_owner::StateOwner;
use crate::runtime::startup_identity::handle_public_identity_transition;
#[cfg(unix)]
use mesh_llm_membership::client_state::enter_client_mode;

/// Everything the saved identity owns, except its ownership certificate.
const SAVED_FILES: [&str; 7] = [
    "key",
    "nostr.nsec",
    "mesh-id",
    "last-mesh",
    "was-public",
    "mesh-adopted-membership.json",
    "mesh-genesis-policy.json",
];

/// A temporary home with the given files of a saved identity in it.
struct SavedIdentity {
    before: Vec<Option<Vec<u8>>>,
    dir: PathBuf,
    _env: [EnvVarGuard; 3],
    home: tempfile::TempDir,
}

impl SavedIdentity {
    fn with(files: &[&str]) -> Self {
        let home = tempfile::tempdir().expect("temp home");
        let env = [
            EnvVarGuard::set("MESH_LLM_TEST_HOME", home.path().to_str().expect("UTF-8")),
            EnvVarGuard::remove("MESH_LLM_NODE_KEY_PATH"),
            EnvVarGuard::remove("MESH_LLM_EPHEMERAL_KEY"),
        ];
        let dir = home.path().join(".mesh-llm");
        std::fs::create_dir_all(&dir).expect("state dir");
        for name in files {
            std::fs::write(dir.join(name), format!("saved {name}")).expect("plant saved state");
        }
        let mut saved = Self {
            before: Vec::new(),
            dir,
            _env: env,
            home,
        };
        saved.before = saved.read();
        saved
    }

    fn read(&self) -> Vec<Option<Vec<u8>>> {
        SAVED_FILES
            .map(|name| std::fs::read(self.dir.join(name)).ok())
            .into()
    }

    fn assert_untouched(&self, start: &str) {
        for ((name, before), after) in SAVED_FILES.iter().zip(&self.before).zip(self.read()) {
            assert_eq!(
                before.as_deref().map(String::from_utf8_lossy),
                after.as_deref().map(String::from_utf8_lossy),
                "{start} changed the saved {name}"
            );
        }
    }

    fn assert_rotated(&self) {
        for name in SAVED_FILES.iter().filter(|name| **name != "was-public") {
            assert!(!self.dir.join(name).exists(), "saved {name} survived");
        }
    }

    /// A real node on the key this environment and role choose.
    async fn start_node(&self, role: mesh::NodeRole) -> mesh::Node {
        let (node, _channels) = mesh::Node::start(
            role,
            mesh::RelayConfig {
                urls: &[],
                auths: &Default::default(),
                policy: mesh::RelayPolicy::Disabled,
            },
            mesh::QuicBindSelection {
                ip: Some(std::net::Ipv4Addr::LOCALHOST.into()),
                port: None,
            },
            Some(0.0),
            false,
            None,
            Some(&self.home.path().join("config.toml")),
            Default::default(),
        )
        .await
        .expect("node should start");
        node
    }
}

/// A folder that takes no new files, while the ones in it can still be changed.
/// Dropping this makes it an ordinary folder again.
#[cfg(unix)]
struct NoNewFiles<'a>(&'a std::path::Path);

#[cfg(unix)]
impl<'a> NoNewFiles<'a> {
    /// `None` if this user can create files there anyway, as root can.
    fn in_folder(dir: &'a std::path::Path) -> Option<Self> {
        let folder = Self(dir);
        folder.set_mode(0o500);
        let probe = dir.join("probe");
        if std::fs::write(&probe, "").is_ok() {
            std::fs::remove_file(probe).unwrap();
            eprintln!("skipped: this user can write to a read-only folder");
            return None;
        }
        Some(folder)
    }

    fn set_mode(&self, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(mode)).unwrap();
    }
}

#[cfg(unix)]
impl Drop for NoNewFiles<'_> {
    fn drop(&mut self) {
        self.set_mode(0o700);
    }
}

fn ephemeral_key() -> EnvVarGuard {
    EnvVarGuard::set("MESH_LLM_EPHEMERAL_KEY", "1")
}

fn start_options(client: bool, public: bool) -> RuntimeOptions {
    RuntimeOptions {
        client,
        auto: public,
        ..RuntimeOptions::default()
    }
}

#[test]
#[serial_test::serial]
fn a_public_client_leaves_a_private_saved_identity_alone() {
    let private = SAVED_FILES.map(|name| if name == "was-public" { "key" } else { name });
    let saved = SavedIdentity::with(&private);

    handle_public_identity_transition(&start_options(true, true)).expect("client start");
    saved.assert_untouched("a public client");

    // It is still private, so its own first public start rotates it.
    handle_public_identity_transition(&start_options(false, true)).expect("public start");
    saved.assert_rotated();
    assert!(saved.dir.join("was-public").exists());
}

#[test]
#[serial_test::serial]
fn a_private_throwaway_start_leaves_a_public_saved_identity_alone() {
    let saved = SavedIdentity::with(&SAVED_FILES);

    {
        let _key = ephemeral_key();
        handle_public_identity_transition(&start_options(false, false)).expect("ephemeral start");
    }
    saved.assert_untouched("a private ephemeral node");
    handle_public_identity_transition(&start_options(true, false)).expect("client start");
    saved.assert_untouched("a private client");

    // It is still public, so its own first private start rotates it.
    handle_public_identity_transition(&start_options(false, false)).expect("private start");
    saved.assert_rotated();
    assert!(!saved.dir.join("was-public").exists());
}

/// Whichever file a rotation stops at, and whichever mode the next start is in,
/// nothing of the old identity is left to mix with the new one. The key goes
/// first, so a rotation that stops there has not begun, and the old mode goes on.
#[test]
#[serial_test::serial]
fn the_next_start_finishes_a_rotation_that_was_cut_short() {
    let identity = &SAVED_FILES.map(|name| if name == "was-public" { "key" } else { name });
    for stopped_at in identity {
        for (to_public, next_public) in [(true, false), (true, true), (false, true), (false, false)]
        {
            let saved = SavedIdentity::with(if to_public { identity } else { &SAVED_FILES });
            // A folder in the place of a file stops the rotation there.
            let stop = saved.dir.join(stopped_at);
            std::fs::remove_file(&stop).unwrap();
            std::fs::create_dir(&stop).unwrap();
            handle_public_identity_transition(&start_options(false, to_public))
                .expect_err("the rotation should stop");
            std::fs::remove_dir(&stop).unwrap();
            std::fs::write(&stop, "saved").unwrap();

            let before = saved.read();
            handle_public_identity_transition(&start_options(false, next_public)).unwrap();
            if *stopped_at == "key" && next_public != to_public {
                assert_eq!(saved.read(), before);
            } else {
                saved.assert_rotated();
            }
            assert_eq!(saved.dir.join("was-public").exists(), next_public);
        }
    }
}

/// Two first starts can coincide. One that marks a deletion gives the other time
/// to save its key, and then deletes it.
#[test]
#[serial_test::serial]
fn a_first_start_has_nothing_to_delete() {
    let saved = SavedIdentity::with(&[]);
    // Even the mark of a deletion would create the folder again.
    std::fs::remove_dir(&saved.dir).unwrap();
    mesh::clear_public_identity().unwrap();
    assert!(!saved.dir.exists());

    for (client, marker) in [(false, "was-public"), (true, "client-was-public")] {
        handle_public_identity_transition(&start_options(client, true)).expect("first start");
        let content = std::fs::read_to_string(saved.dir.join(marker)).unwrap();
        assert_eq!(content, "1", "{marker}");
    }
}

/// A link to a missing file is still there, so this is not a first start.
#[cfg(unix)]
#[test]
#[serial_test::serial]
fn a_rotation_deletes_a_dangling_link() {
    let saved = SavedIdentity::with(&[]);
    let key = saved.dir.join("key");
    std::os::unix::fs::symlink("gone", &key).unwrap();
    handle_public_identity_transition(&start_options(false, true)).expect("public start");
    assert!(key.symlink_metadata().is_err(), "the link is still there");
}

/// The key can be in a folder of its own that this user cannot write to.
#[cfg(unix)]
#[test]
#[serial_test::serial]
fn a_key_that_cannot_be_deleted_leaves_the_old_mode_usable() {
    let mut broken = Vec::new();
    for (client, to_public) in [(false, true), (false, false), (true, true), (true, false)] {
        let saved = SavedIdentity::with(&[]);
        let keys = saved.home.path().join("keys");
        let key = keys.join("node.key");
        let _path = EnvVarGuard::set("MESH_LLM_NODE_KEY_PATH", key.to_str().unwrap());
        let membership = mesh_llm_membership::adopted_mesh_membership_path().unwrap();
        let state = membership.parent().unwrap();
        std::fs::create_dir(&keys).unwrap();
        std::fs::create_dir_all(state).unwrap();
        let start = |public| handle_public_identity_transition(&start_options(client, public));

        start(!to_public).expect("first start");
        let files: Vec<_> = SAVED_FILES[1..]
            .iter()
            .map(|name| state.join(name))
            .chain([key])
            .collect();
        for file in files.iter().filter(|file| !file.ends_with("was-public")) {
            std::fs::write(file, "old").unwrap();
        }
        let read = || {
            files
                .iter()
                .map(|f| std::fs::read(f).ok())
                .collect::<Vec<_>>()
        };
        let before = read();
        let Some(folder) = NoNewFiles::in_folder(&keys) else {
            return;
        };

        let refused = format!("{:#}", start(to_public).expect_err("the key stays"));
        if start(!to_public).is_err() || read() != before {
            broken.push((client, to_public));
            continue;
        }
        assert!(refused.contains("saved node key"), "{refused}");

        drop(folder);
        start(to_public).expect("crossing");
        assert_eq!(read().iter().flatten().count(), usize::from(to_public));
    }
    assert_eq!(broken, [], "old mode broken, as (client, to public)");
}

/// A refused crossing is under way only if a file is really gone, by it or by
/// an earlier one. A file that was never there does not count.
#[test]
#[serial_test::serial]
fn a_refused_crossing_stays_marked_only_if_a_file_is_gone() {
    let mut wrong = Vec::new();
    let node = (false, "was-public", ["key", "nostr.nsec"]);
    let client_files = ["client-last-mesh", "client-adopted-membership.json"];
    for (client, marker, files) in [node, (true, "client-was-public", client_files)] {
        for old in [None, Some("1"), Some("rotating")] {
            for first in ["blocked", "missing", "deleted"] {
                let saved = SavedIdentity::with(&[]);
                let [first_file, second_file] = files.map(|name| saved.dir.join(name));
                let marker = saved.dir.join(marker);
                if let Some(old) = old {
                    std::fs::write(&marker, old).unwrap();
                }
                // A folder in the place of a file cannot be deleted as one.
                std::fs::create_dir(second_file).unwrap();
                match first {
                    "blocked" => std::fs::create_dir(first_file).unwrap(),
                    "deleted" => std::fs::write(first_file, "old").unwrap(),
                    _ => {}
                }

                handle_public_identity_transition(&start_options(client, old.is_none()))
                    .expect_err("the crossing should be refused");
                let expected = if first == "deleted" {
                    Some("rotating")
                } else {
                    old
                };
                let found = std::fs::read_to_string(&marker).ok();
                if found.as_deref() != expected {
                    wrong.push((client, old, first, found));
                }
            }
        }
    }
    assert_eq!(
        wrong,
        [],
        "as (client, old marker, first file, marker found)"
    );
}

/// Then the deletion counts as begun, and the error is still the first one.
#[cfg(unix)]
#[test]
#[serial_test::serial]
fn a_marker_that_cannot_be_put_back_says_rotating() {
    use std::os::unix::fs::PermissionsExt;

    let saved = SavedIdentity::with(&["was-public"]);
    std::fs::create_dir(saved.dir.join("key")).unwrap();
    let marker = saved.dir.join("was-public");
    std::fs::set_permissions(&marker, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read(&marker).is_ok() {
        eprintln!("skipped: this user can read any file");
        return;
    }

    let refused = handle_public_identity_transition(&start_options(false, false));
    let refused = format!("{:#}", refused.expect_err("the key stays"));
    assert!(refused.contains("saved node key"), "{refused}");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "rotating");
}

/// A run that is killed while it saves leaves the old file or the new one.
#[cfg(unix)]
#[test]
#[serial_test::serial]
fn a_state_file_is_replaced_in_one_step_and_private() {
    use std::os::unix::fs::PermissionsExt;
    type Save = fn() -> anyhow::Result<()>;

    let saved = SavedIdentity::with(&[]);
    let old_file = saved.home.path().join("old");
    let saves: [(&str, &str, Save); 5] = [
        ("last-mesh", "", || mesh::save_last_mesh_id("new")),
        ("mesh-id", "", || {
            mesh::generate_mesh_id(None, None).map(drop)
        }),
        ("was-public", "rotating", mesh::mark_was_public),
        ("client-last-mesh", "", || {
            StateOwner::Client.save_last_mesh_id("new");
            Ok(())
        }),
        ("client-was-public", "rotating", || enter_client_mode(true)),
    ];
    for (name, old, save) in saves {
        let file = saved.dir.join(name);
        std::fs::write(&file, old).unwrap();
        // A second name for the old file shows whether it was written to.
        std::fs::hard_link(&file, &old_file).unwrap();
        save().unwrap();

        assert_eq!(std::fs::read_to_string(&old_file).unwrap(), old, "{name}");
        assert_ne!(std::fs::read_to_string(&file).unwrap(), old, "{name}");
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "{name}");
        std::fs::remove_file(&old_file).unwrap();
    }
}

/// A restart has all the files it needs, so a state folder that takes no new ones
/// does not stop it.
#[cfg(unix)]
#[tokio::test]
#[serial_test::serial]
async fn a_saved_node_restarts_when_its_state_folder_takes_no_new_files() {
    for public in [false, true] {
        let saved = SavedIdentity::with(&[]);
        let start = async || {
            handle_public_identity_transition(&start_options(false, public)).expect("same mode");
            let node = saved.start_node(mesh::NodeRole::Worker).await;
            // Default options, so that no start here looks for a public mesh.
            super::super::run_auto_start_new_mesh(&RuntimeOptions::default(), &node)
                .await
                .expect("start mesh");
            let identity = (node.id(), node.mesh_id().await);
            node.close_endpoint().await;
            identity
        };
        let first = start().await;
        let Some(_folder) = NoNewFiles::in_folder(&saved.dir) else {
            return;
        };
        assert_eq!(start().await, first);
    }
}

#[tokio::test]
#[serial_test::serial]
async fn a_throwaway_node_starts_an_unnamed_mesh_under_its_own_id() {
    let saved = SavedIdentity::with(&["mesh-id"]);
    let _key = ephemeral_key();
    let node = saved.start_node(mesh::NodeRole::Worker).await;

    super::super::run_auto_start_new_mesh(&RuntimeOptions::default(), &node)
        .await
        .expect("start mesh");

    assert_ne!(node.mesh_id().await.as_deref(), Some("saved mesh-id"));
    saved.assert_untouched("an ephemeral node");
    node.close_endpoint().await;
}

#[tokio::test]
#[serial_test::serial]
async fn a_throwaway_node_saves_no_mesh_id_of_its_own() {
    let saved = SavedIdentity::with(&[]);
    let _key = ephemeral_key();
    let node = saved.start_node(mesh::NodeRole::Worker).await;

    super::super::run_auto_start_new_mesh(&RuntimeOptions::default(), &node)
        .await
        .expect("start mesh");

    saved.assert_untouched("an ephemeral node");
    node.close_endpoint().await;
}

#[tokio::test]
#[serial_test::serial]
async fn a_throwaway_node_does_not_publish_with_the_saved_nostr_key() {
    let mut saved = SavedIdentity::with(&[]);
    let saved_node = saved.start_node(mesh::NodeRole::Worker).await;
    let saved_key = nostr::node_keys(&saved_node).expect("saved Nostr key");
    saved_node.close_endpoint().await;
    saved.before = saved.read();
    let _key = ephemeral_key();
    let node = saved.start_node(mesh::NodeRole::Worker).await;
    let options = RuntimeOptions {
        publish: true,
        mesh_name: Some("team".into()),
        ..RuntimeOptions::default()
    };

    super::super::run_auto_start_new_mesh(&options, &node)
        .await
        .expect("start mesh");

    // A named mesh's ID is derived from the key that publishes it.
    let under_saved_key =
        mesh::generate_mesh_id(Some("team"), Some(&saved_key.public_key().to_hex())).unwrap();
    assert_ne!(node.mesh_id().await, Some(under_saved_key));
    // Publishing, its watchdog and the shutdown each ask for the key again.
    let own_key = nostr::node_keys(&node).unwrap().public_key().to_hex();
    assert_eq!(
        node.mesh_id().await,
        Some(mesh::generate_mesh_id(Some("team"), Some(&own_key)).unwrap())
    );
    saved.assert_untouched("a publishing ephemeral node");
    node.close_endpoint().await;
}

#[tokio::test]
#[serial_test::serial]
async fn a_throwaway_node_neither_uses_nor_saves_a_genesis_policy() {
    let owner = crate::crypto::OwnerKeypair::generate();
    let strict = |mut node: mesh::Node| {
        node.owner_keypair = Some(owner.clone());
        node.local_mesh_requirements.require_signed_gossip = true;
        node
    };
    let mut saved = SavedIdentity::with(&[]);
    let persistent = strict(saved.start_node(mesh::NodeRole::Worker).await);
    let saved_mesh = persistent
        .initialize_mesh_identity_as_originator(None, None)
        .await
        .expect("the saved identity's strict mesh");
    persistent.close_endpoint().await;
    saved.before = saved.read();

    let _key = ephemeral_key();
    let throwaway = strict(saved.start_node(mesh::NodeRole::Worker).await);
    let own_mesh = throwaway
        .initialize_mesh_identity_as_originator(None, None)
        .await
        .expect("the throwaway node's strict mesh");
    assert_ne!(own_mesh, saved_mesh);
    saved.assert_untouched("a strict ephemeral node");
    throwaway.close_endpoint().await;
}

#[tokio::test]
#[serial_test::serial]
async fn a_client_leaves_the_saved_rejoin_preference_alone() {
    let saved = SavedIdentity::with(&["last-mesh"]);
    let node = saved.start_node(mesh::NodeRole::Client).await;
    node.set_mesh_id("client-mesh".into()).await;

    let saver = super::super::auto_join::save_last_mesh_id_after_join(
        node.clone(),
        node.subscribe_mesh_id_changes(),
        Duration::ZERO,
    );
    // It saves at once, then follows changes until the node stops.
    let _ = tokio::time::timeout(Duration::from_secs(1), saver).await;

    saved.assert_untouched("a client");
    assert_eq!(
        StateOwner::Client.load_last_mesh_id().as_deref(),
        Some("client-mesh")
    );
    node.close_endpoint().await;
}

/// The first public start after an upgrade finds no marker of the client's own.
#[cfg(unix)]
#[test]
#[serial_test::serial]
fn a_client_can_go_public_unmarked_only_with_no_mesh_to_forget() {
    let saved = SavedIdentity::with(&["was-public"]);
    let go_public = || {
        let _folder = NoNewFiles::in_folder(&saved.dir)?;
        Some(handle_public_identity_transition(&start_options(
            true, true,
        )))
    };
    let Some(first) = go_public() else {
        return;
    };
    first.expect("nothing to forget");

    let last_mesh = saved.dir.join("client-last-mesh");
    std::fs::write(&last_mesh, "private").unwrap();
    go_public().unwrap().expect_err("a private mesh is left");

    std::fs::write(saved.dir.join("client-was-public"), "1").unwrap();
    go_public().unwrap().expect("a restart in the same mode");
    assert!(last_mesh.exists());
}

/// What a client remembers follows the same rule as the saved identity: it
/// survives restarts on one side and is gone after crossing to the other.
#[test]
#[serial_test::serial]
fn a_client_forgets_its_mesh_when_it_crosses_between_public_and_private() {
    let saved = SavedIdentity::with(&SAVED_FILES);
    let client_files =
        ["client-last-mesh", "client-adopted-membership.json"].map(|name| saved.dir.join(name));

    for public in [true, false] {
        for file in &client_files {
            std::fs::write(file, "from the other side").expect("plant client state");
        }
        handle_public_identity_transition(&start_options(true, public)).expect("crossing");
        for file in &client_files {
            assert!(!file.exists(), "{} survived", file.display());
            std::fs::write(file, "from this side").expect("client state");
        }
        handle_public_identity_transition(&start_options(true, public)).expect("restart");
        for file in &client_files {
            assert!(file.exists(), "a restart cleared {}", file.display());
        }
    }
    saved.assert_untouched("a client that crossed");
}

#[test]
#[serial_test::serial]
fn the_key_a_run_starts_with_decides_whose_state_it_uses() {
    let saved = SavedIdentity::with(&[]);
    let owner = |role| StateOwner::for_role(&role);
    let adopted = |owner: StateOwner| owner.adopted_membership_path().unwrap();

    assert_eq!(owner(mesh::NodeRole::Worker), StateOwner::NodeKey);
    assert_eq!(owner(mesh::NodeRole::Client), StateOwner::Client);
    {
        let _path = EnvVarGuard::set("MESH_LLM_NODE_KEY_PATH", "/var/lib/buyer/node.key");
        assert_eq!(owner(mesh::NodeRole::Client), StateOwner::NodeKey);
        let _key = ephemeral_key();
        assert_eq!(owner(mesh::NodeRole::Client), StateOwner::Nobody);
        assert_eq!(owner(mesh::NodeRole::Worker), StateOwner::Nobody);
    }

    let file = |name| Some(saved.dir.join(name));
    assert_eq!(
        adopted(StateOwner::NodeKey),
        file("mesh-adopted-membership.json")
    );
    assert_eq!(
        adopted(StateOwner::Client),
        file("client-adopted-membership.json")
    );
    assert_eq!(adopted(StateOwner::Nobody), None);
}
