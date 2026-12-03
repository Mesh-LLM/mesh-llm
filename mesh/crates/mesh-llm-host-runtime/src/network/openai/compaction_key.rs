//! The key that seals this node's Responses compaction items.
//!
//! Skippy seals compaction items with a per-process key unless the front door
//! installs one. The ingress keeps it in `~/.mesh-llm`, so an item this node
//! issued still opens after a restart.

use std::{
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

const FILE_NAME: &str = "responses-compaction.key";

/// Install the node's persistent compaction key when this ingress stores
/// Responses. On failure items still work, but only until the process
/// restarts.
pub(crate) fn install_for(affinity: &crate::network::affinity::AffinityRouter) {
    if affinity.response_store().is_none() {
        return;
    }
    let path = key_path();
    match load_or_create(&path) {
        Ok(key) => {
            skippy_inference_api::responses::install_compaction_key(key);
        }
        Err(error) => tracing::warn!(
            path = %path.display(),
            "Responses compaction items will not survive a restart: {error}"
        ),
    }
}

fn key_path() -> PathBuf {
    crate::mesh::identity_home_dir()
        .join(".mesh-llm")
        .join(FILE_NAME)
}

fn load_or_create(path: &Path) -> io::Result<[u8; 32]> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    match options.open(path) {
        Ok(mut file) => {
            let key: [u8; 32] = rand::random();
            file.write_all(&key)?;
            file.sync_all()?;
            Ok(key)
        }
        // Another process may have created it first; use that one.
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => read_key(path),
        Err(error) => Err(error),
    }
}

fn read_key(path: &Path) -> io::Result<[u8; 32]> {
    let mut bytes = Vec::with_capacity(33);
    std::fs::File::open(path)?
        .take(33)
        .read_to_end(&mut bytes)?;
    bytes
        .try_into()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "key file is not 32 bytes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_is_created_once_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".mesh-llm").join(FILE_NAME);
        let created = load_or_create(&path).unwrap();
        assert_eq!(load_or_create(&path).unwrap(), created);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        std::fs::write(&path, b"short").unwrap();
        assert!(load_or_create(&path).is_err());
    }
}
