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

/// Read the record, let `change` edit it, and replace the file only when it
/// reports a change.
fn update_record(store_root: &Path, change: impl FnOnce(&mut Record) -> bool) -> Result<()> {
    let mut record = read_offered(store_root)?;
    if !change(&mut record) {
        return Ok(());
    }
    std::fs::create_dir_all(store_root)
        .with_context(|| format!("create {}", store_root.display()))?;
    let path = store_root.join(OFFERED_FILE);
    let temp = store_root.join(format!("{OFFERED_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&temp, serde_json::to_vec(&record)?)
        .with_context(|| format!("write {}", temp.display()))?;
    std::fs::rename(&temp, &path).with_context(|| format!("replace {}", path.display()))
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
}
