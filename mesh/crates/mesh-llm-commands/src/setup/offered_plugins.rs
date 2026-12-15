//! The record of plugins unattended setup has already installed in one plugin
//! store, so a member the operator later removes is never put back by a re-run
//! of `setup --yes` (install once per machine). A member that failed to
//! install is not recorded, so the next run retries it. Attended setup keeps
//! no record: it asks every time.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};

const OFFERED_FILE: &str = "offered-plugins.json";

/// The plugin names unattended setup has installed in this store. A missing or
/// unreadable record counts as none: the next run installs again (plugins
/// already present are left alone) rather than warning forever about a file
/// only setup writes.
pub(crate) fn read_offered(store_root: &Path) -> BTreeSet<String> {
    std::fs::read(store_root.join(OFFERED_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

/// Add `names` to the record, keeping what it already lists. The file is
/// replaced by rename so a crash never leaves a torn record.
pub(crate) fn record_offered(store_root: &Path, names: &[String]) -> Result<()> {
    if names.is_empty() {
        return Ok(());
    }
    let mut offered = read_offered(store_root);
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
        assert!(read_offered(dir.path()).is_empty());
    }

    #[test]
    fn recorded_names_accumulate() {
        let dir = tempfile::tempdir().unwrap();
        record_offered(dir.path(), &["b".to_string()]).unwrap();
        record_offered(dir.path(), &["a".to_string(), "b".to_string()]).unwrap();
        let offered: Vec<String> = read_offered(dir.path()).into_iter().collect();
        assert_eq!(offered, vec!["a", "b"]);
    }

    #[test]
    fn a_corrupt_record_counts_as_none_and_is_repaired() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(OFFERED_FILE), b"{ not json").unwrap();
        assert!(read_offered(dir.path()).is_empty());
        record_offered(dir.path(), &["a".to_string()]).unwrap();
        assert!(read_offered(dir.path()).contains("a"));
    }
}
