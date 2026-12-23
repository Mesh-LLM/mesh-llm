//! The record of what `mesh-llm setup` has offered in one plugin store, so a
//! plugin the operator removed or unchecked is not put back by a later
//! unattended run (install once per machine), and a member the set gains later
//! is announced rather than installed. A member whose install failed is
//! recorded as failed, so the next unattended run retries it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result};
use mesh_llm_plugin_manager::SetMemberStatus;
use serde::{Deserialize, Serialize};

const OFFERED_FILE: &str = "offered-plugins.json";

/// How an earlier offer ended for one plugin.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Standing {
    /// Installed, already present, or declined: setup does not offer it again.
    Done,
    /// The install failed: the next unattended run retries it.
    Failed,
}

pub(crate) type Record = BTreeMap<String, Standing>;

/// The record in this store. A missing file is an empty record. One that
/// cannot be read or parsed is an error, never empty: treating it as empty
/// would put back plugins the operator removed and then overwrite the history.
pub(crate) fn read_offered(store_root: &Path) -> Result<Record> {
    let path = store_root.join(OFFERED_FILE);
    match std::fs::read(&path) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Record::new()),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

/// Merge `entries` into the record. The file is replaced by rename so a crash
/// never leaves a torn record.
pub(crate) fn record_offered(store_root: &Path, entries: &[(String, Standing)]) -> Result<()> {
    update_record(store_root, |record| {
        record.extend(entries.iter().cloned());
        !entries.is_empty()
    })
}

/// An Esc at the picker is an offer on a machine with no record, so a later
/// `setup --yes` does not install the set, but it must not erase what the
/// record already says: a `failed` member stays failed and is retried.
pub(crate) fn record_unseen(store_root: &Path, entries: &[(String, Standing)]) -> Result<()> {
    update_record(store_root, |record| {
        let before = record.len();
        for (name, standing) in entries {
            record.entry(name.clone()).or_insert(*standing);
        }
        record.len() != before
    })
}

/// A plugin installed by hand (`plugins install`) after setup's install of it
/// failed is no longer failed: without this a later removal would be undone by
/// the next unattended run. A plugin with no entry, or already done, is left.
pub(crate) fn mark_installed(store_root: &Path, name: &str) -> Result<()> {
    update_record(store_root, |record| match record.get_mut(name) {
        Some(standing @ Standing::Failed) => {
            *standing = Standing::Done;
            true
        }
        _ => false,
    })
}

/// An install call that failed as a whole (for example one member's metadata
/// could not be read before anything installed) says nothing about members
/// already on record, so their standing stays. Selected members the record has
/// not seen are marked failed and retried; members the operator left
/// unchecked are declined, which is an explicit choice and overwrites.
pub(crate) fn record_errored_offer(
    store_root: &Path,
    selected: &[String],
    declined: &[String],
) -> Result<()> {
    update_record(store_root, |record| {
        let before = record.clone();
        for name in declined {
            record.insert(name.clone(), Standing::Done);
        }
        for name in selected {
            record.entry(name.clone()).or_insert(Standing::Failed);
        }
        *record != before
    })
}

/// How long a writer waits for another `mesh-llm` process that is editing the
/// record; the edit is a read, a merge and a small write, so this is generous.
const LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Read the record, let `change` edit it, and replace the file only when it
/// reports a change. The whole read, merge and replace holds an exclusive
/// advisory lock beside the record, so two overlapping setup or update runs
/// cannot lose each other's entries. The kernel releases the lock when the
/// process exits. A lock that cannot be taken in time is an error and the
/// record is left as it is.
fn update_record(store_root: &Path, change: impl FnOnce(&mut Record) -> bool) -> Result<()> {
    update_record_within(store_root, LOCK_WAIT, change)
}

fn update_record_within(
    store_root: &Path,
    wait: std::time::Duration,
    change: impl FnOnce(&mut Record) -> bool,
) -> Result<()> {
    std::fs::create_dir_all(store_root)
        .with_context(|| format!("create {}", store_root.display()))?;
    let _lock = RecordLock::acquire(store_root, wait)?;
    let mut record = read_offered(store_root)?;
    if !change(&mut record) {
        return Ok(());
    }
    let path = store_root.join(OFFERED_FILE);
    let temp = store_root.join(format!("{OFFERED_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&temp, serde_json::to_vec(&record)?)
        .with_context(|| format!("write {}", temp.display()))?;
    std::fs::rename(&temp, &path).with_context(|| format!("replace {}", path.display()))
}

/// Exclusive advisory lock on the record, released on drop.
struct RecordLock {
    file: std::fs::File,
}

impl RecordLock {
    fn acquire(store_root: &Path, wait: std::time::Duration) -> Result<Self> {
        let path = store_root.join(format!(".{OFFERED_FILE}.lock"));
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        let deadline = std::time::Instant::now() + wait;
        loop {
            match fs2::FileExt::try_lock_exclusive(&file) {
                Ok(()) => return Ok(Self { file }),
                Err(error) if is_contended(&error) && std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(error) if is_contended(&error) => anyhow::bail!(
                    "another mesh-llm process is updating the plugin offer record ({})",
                    path.display()
                ),
                Err(error) => {
                    return Err(error).with_context(|| format!("lock {}", path.display()));
                }
            }
        }
    }
}

/// Unix reports a held lock as `WouldBlock`; Windows as `ERROR_LOCK_VIOLATION`,
/// which has no `ErrorKind` and which `fs2` exposes as its contended error.
fn is_contended(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::WouldBlock
        || error.raw_os_error() == fs2::lock_contended_error().raw_os_error()
}

impl Drop for RecordLock {
    fn drop(&mut self) {
        let _ = fs2::FileExt::unlock(&self.file);
    }
}

/// What an unattended run does with the members the set offers now.
pub(crate) struct UnattendedPlan {
    /// Members to install: all of them on a machine setup has never offered
    /// on, afterwards only those whose earlier install failed.
    pub(crate) install: Vec<SetMemberStatus>,
    /// Members the set gained since the last offer: announced, not installed.
    pub(crate) announce: Vec<SetMemberStatus>,
}

pub(crate) fn plan_unattended(members: Vec<SetMemberStatus>, record: &Record) -> UnattendedPlan {
    let mut plan = UnattendedPlan {
        install: Vec::new(),
        announce: Vec::new(),
    };
    for member in members {
        match record.get(&member.name) {
            _ if record.is_empty() => plan.install.push(member),
            Some(Standing::Failed) => plan.install.push(member),
            Some(Standing::Done) => {}
            None => plan.announce.push(member),
        }
    }
    plan
}

/// The entries to record once an offer ended. `offered` is every member shown;
/// `selected` the ones installed; `failed` the selected ones that did not land
/// (or all of them when the install call itself errored). Declined and
/// announced members are done: setup does not offer them again.
pub(crate) fn offer_entries(
    offered: &[SetMemberStatus],
    selected: &BTreeSet<String>,
    failed: &dyn Fn(&str) -> bool,
) -> Vec<(String, Standing)> {
    offered
        .iter()
        .map(|member| {
            let standing = if selected.contains(&member.name) && failed(&member.name) {
                Standing::Failed
            } else {
                Standing::Done
            };
            (member.name.clone(), standing)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_llm_plugin_manager::MemberAvailability;

    fn member(name: &str) -> SetMemberStatus {
        SetMemberStatus {
            name: name.to_string(),
            description: String::new(),
            availability: MemberAvailability::Available,
        }
    }

    fn names(members: &[SetMemberStatus]) -> Vec<&str> {
        members.iter().map(|m| m.name.as_str()).collect()
    }

    #[test]
    fn a_fresh_store_installs_everything() {
        let plan = plan_unattended(vec![member("a"), member("b")], &Record::new());
        assert_eq!(names(&plan.install), vec!["a", "b"]);
        assert!(plan.announce.is_empty());
    }

    #[test]
    fn a_recorded_member_is_not_put_back_and_a_failed_one_is_retried() {
        let record = Record::from([("a".into(), Standing::Done), ("b".into(), Standing::Failed)]);
        let plan = plan_unattended(vec![member("a"), member("b")], &record);
        assert_eq!(names(&plan.install), vec!["b"]);
        assert!(plan.announce.is_empty());
    }

    #[test]
    fn a_member_the_set_gained_later_is_announced_not_installed() {
        let record = Record::from([("a".into(), Standing::Done)]);
        let plan = plan_unattended(vec![member("a"), member("new")], &record);
        assert!(plan.install.is_empty());
        assert_eq!(names(&plan.announce), vec!["new"]);
    }

    #[test]
    fn declined_members_are_done_and_failed_ones_are_not() {
        let offered = [member("a"), member("b"), member("c")];
        let selected: BTreeSet<String> = ["a".to_string(), "b".to_string()].into();
        let entries = offer_entries(&offered, &selected, &|name| name == "b");
        assert_eq!(
            entries,
            vec![
                ("a".into(), Standing::Done),
                ("b".into(), Standing::Failed),
                ("c".into(), Standing::Done),
            ]
        );
    }

    #[test]
    fn entries_accumulate_and_later_ones_replace_earlier() {
        let dir = tempfile::tempdir().unwrap();
        record_offered(dir.path(), &[("b".into(), Standing::Failed)]).unwrap();
        record_offered(
            dir.path(),
            &[("a".into(), Standing::Done), ("b".into(), Standing::Done)],
        )
        .unwrap();
        let record = read_offered(dir.path()).unwrap();
        assert_eq!(record["a"], Standing::Done);
        assert_eq!(record["b"], Standing::Done);
    }

    #[test]
    fn a_corrupt_record_is_an_error_and_is_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(OFFERED_FILE);
        std::fs::write(&path, b"{ not json").unwrap();
        assert!(read_offered(dir.path()).is_err());
        assert!(record_offered(dir.path(), &[("a".into(), Standing::Done)]).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"{ not json");
    }

    #[test]
    fn an_unreadable_record_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        // A directory where the file belongs: readable only as an error.
        std::fs::create_dir(dir.path().join(OFFERED_FILE)).unwrap();
        assert!(read_offered(dir.path()).is_err());
    }

    #[test]
    fn overlapping_writers_keep_every_entry() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().to_path_buf();
        let handles: Vec<_> = (0..16)
            .map(|n| {
                let path = path.clone();
                std::thread::spawn(move || {
                    let standing = if n % 2 == 0 {
                        Standing::Failed
                    } else {
                        Standing::Done
                    };
                    record_offered(&path, &[(format!("plugin-{n}"), standing)]).unwrap();
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        let record = read_offered(root.path()).unwrap();
        assert_eq!(record.len(), 16, "{record:?}");
        assert_eq!(record["plugin-0"], Standing::Failed);
        assert_eq!(record["plugin-1"], Standing::Done);
    }

    #[test]
    fn a_held_lock_times_out_without_touching_the_record() {
        let root = tempfile::tempdir().unwrap();
        record_offered(root.path(), &[("capsules".into(), Standing::Done)]).unwrap();
        let _held = RecordLock::acquire(root.path(), std::time::Duration::from_secs(1)).unwrap();
        let error = update_record_within(root.path(), std::time::Duration::from_millis(60), |r| {
            r.insert("other".into(), Standing::Failed);
            true
        })
        .unwrap_err();
        assert!(
            format!("{error:#}").contains("another mesh-llm process"),
            "{error:#}"
        );
        let record = read_offered(root.path()).unwrap();
        assert_eq!(record.len(), 1);
    }

    #[test]
    fn an_errored_offer_keeps_recorded_standings_and_honors_unchecked_members() {
        let root = tempfile::tempdir().unwrap();
        record_offered(
            root.path(),
            &[
                ("capsules".into(), Standing::Done),
                ("old".into(), Standing::Failed),
            ],
        )
        .unwrap();
        record_errored_offer(
            root.path(),
            &["capsules".into(), "fresh".into()],
            &["old".into()],
        )
        .unwrap();
        let record = read_offered(root.path()).unwrap();
        assert_eq!(record["capsules"], Standing::Done, "kept");
        assert_eq!(
            record["fresh"],
            Standing::Failed,
            "unseen selected is retried"
        );
        assert_eq!(record["old"], Standing::Done, "unchecked is a decline");
    }
}
