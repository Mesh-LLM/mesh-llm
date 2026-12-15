//! The record of plugins unattended setup has already installed in one plugin
//! store, so a member the operator later removes is never put back by a re-run
//! of `setup --yes` (install once per machine). A member that failed to
//! install is not recorded, so the next run retries it. Attended setup keeps
//! no record: it asks every time.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};

const OFFERED_FILE: &str = "offered-plugins.json";

/// The plugin names unattended setup has installed in this store. A missing
/// record is none. A record that cannot be read or parsed is an error, never
/// none: treating it as empty would put back plugins the operator removed and
/// then overwrite the history.
pub(crate) fn read_offered(store_root: &Path) -> Result<BTreeSet<String>> {
    let path = store_root.join(OFFERED_FILE);
    match std::fs::read(&path) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(BTreeSet::new()),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

/// Add `names` to the record, keeping what it already lists. The file is
/// replaced by rename so a crash never leaves a torn record.
pub(crate) fn record_offered(store_root: &Path, names: &[String]) -> Result<()> {
    if names.is_empty() {
        return Ok(());
    }
    let mut offered = read_offered(store_root)?;
    offered.extend(names.iter().cloned());
    std::fs::create_dir_all(store_root)
        .with_context(|| format!("create {}", store_root.display()))?;
    let path = store_root.join(OFFERED_FILE);
    let temp = store_root.join(format!("{OFFERED_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&temp, serde_json::to_vec(&offered)?)
        .with_context(|| format!("write {}", temp.display()))?;
    std::fs::rename(&temp, &path).with_context(|| format!("replace {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_store_has_offered_nothing() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_offered(dir.path()).unwrap().is_empty());
    }

    #[test]
    fn recorded_names_accumulate() {
        let dir = tempfile::tempdir().unwrap();
        record_offered(dir.path(), &["b".to_string()]).unwrap();
        record_offered(dir.path(), &["a".to_string(), "b".to_string()]).unwrap();
        let offered: Vec<String> = read_offered(dir.path()).unwrap().into_iter().collect();
        assert_eq!(offered, vec!["a", "b"]);
    }

    #[test]
    fn a_corrupt_record_is_an_error_and_is_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(OFFERED_FILE);
        std::fs::write(&path, b"{ not json").unwrap();
        assert!(read_offered(dir.path()).is_err());
        assert!(record_offered(dir.path(), &["a".to_string()]).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"{ not json");
    }

    #[test]
    fn an_unreadable_record_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        // A directory where the file belongs: readable only as an error.
        std::fs::create_dir(dir.path().join(OFFERED_FILE)).unwrap();
        assert!(read_offered(dir.path()).is_err());
    }
}
