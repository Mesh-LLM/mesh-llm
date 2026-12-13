//! The record of the default plugins `mesh-llm setup` has already offered in
//! one plugin store.
//!
//! A plugin is offered once: one the operator later removes is never put back
//! by setup. A plugin that failed to install is not recorded, so the next
//! setup retries it.

use anyhow::{Context, Result};

use crate::store::PluginStore;

const OFFERED_FILE: &str = "offered-plugins.json";

/// The plugins setup has offered in this store.
pub fn read_offered(store_root: &std::path::Path) -> Result<Vec<String>> {
    let path = store_root.join(OFFERED_FILE);
    match std::fs::read(&path) {
        // An unreadable record counts as none: the next setup offers again
        // (plugins already installed are left alone) instead of warning
        // forever about a file only setup writes.
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).unwrap_or_default()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

/// Record `names` as offered, together with what the record lists now under
/// the store's write lock: another setup run may have recorded more since this
/// one read it, and what it recorded is kept.
pub fn record_offered(store_root: &std::path::Path, names: &[String]) -> Result<()> {
    let _lock = PluginStore::new(store_root).try_lock_writes()?;
    for name in names {
        record_offered_under_lock(store_root, name)?;
    }
    Ok(())
}

/// Record one plugin the caller has just committed, in the same lock hold as
/// the commit, so no other writer can remove it before it is recorded.
pub(crate) fn record_offered_under_lock(store_root: &std::path::Path, name: &str) -> Result<()> {
    let mut offered = read_offered(store_root)?;
    if offered.iter().any(|offered| offered == name) {
        return Ok(());
    }
    offered.push(name.to_string());
    offered.sort();
    let path = store_root.join(OFFERED_FILE);
    // Write beside the record and rename over it, so a crash never leaves a
    // torn file.
    let temp = store_root.join(format!("{OFFERED_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&temp, serde_json::to_vec(&offered)?)
        .with_context(|| format!("write {}", temp.display()))?;
    std::fs::rename(&temp, &path).with_context(|| format!("replace {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_offered_in_a_fresh_store() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_offered(dir.path()).unwrap().is_empty());
    }

    #[test]
    fn offered_plugins_accumulate_and_stay_recorded() {
        let dir = tempfile::tempdir().unwrap();
        record_offered(dir.path(), &["b".to_string()]).unwrap();
        record_offered(dir.path(), &["a".to_string(), "b".to_string()]).unwrap();
        assert_eq!(read_offered(dir.path()).unwrap(), vec!["a", "b"]);
    }

    #[test]
    fn a_corrupt_record_counts_as_none_and_is_repaired() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(OFFERED_FILE), b"{ not json").unwrap();
        assert!(read_offered(dir.path()).unwrap().is_empty());
        record_offered(dir.path(), &["a".to_string()]).unwrap();
        assert_eq!(read_offered(dir.path()).unwrap(), vec!["a"]);
    }
}
