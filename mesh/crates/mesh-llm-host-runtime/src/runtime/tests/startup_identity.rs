//! What a start does with the identity saved on the account.

use super::auto_join::EnvVarGuard;
use super::*;
use crate::runtime::startup_identity::handle_public_identity_transition;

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
        Self {
            dir,
            _env: env,
            home,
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

fn start_options(client: bool, public: bool) -> RuntimeOptions {
    RuntimeOptions {
        client,
        auto: public,
        ..RuntimeOptions::default()
    }
}

/// Whichever file a rotation stops at, and whichever mode the next start is in,
/// nothing of the old identity is left to mix with the new one.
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

            handle_public_identity_transition(&start_options(false, next_public)).unwrap();
            saved.assert_rotated();
            assert_eq!(saved.dir.join("was-public").exists(), next_public);
        }
    }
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
    let saves: [(&str, &str, Save); 3] = [
        ("last-mesh", "", || mesh::save_last_mesh_id("new")),
        ("mesh-id", "", || {
            mesh::generate_mesh_id(None, None).map(drop)
        }),
        ("was-public", "rotating", mesh::mark_was_public),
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
