//! Catalog plugin sets: resolving what a named set means on this machine and
//! installing its members once.
//!
//! A set resolves against one catalog snapshot per operation. Installing a
//! set installs the members that are missing and then stops caring: it does
//! not subscribe the machine to future membership changes, and it never
//! updates, enables or re-enables a plugin that is already installed.
//! Design adapted from the catalog-sets design in Mesh-LLM/mesh-llm#2978.

use anyhow::{Context, Result};

use crate::{
    catalog::{CatalogEntry, PluginCatalog},
    install::{
        InstallOutcome, PluginInstallOptions, PluginProgressReporter, install_catalog_entry,
        install_catalog_entry_unless_offered,
    },
    store::PluginStore,
};

/// Whether one set member can be installed on this platform, and why not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemberAvailability {
    Available,
    Unavailable(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetMember {
    pub name: String,
    /// The release the catalog pins for this member, when it pins one.
    pub version: Option<String>,
    pub availability: MemberAvailability,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetResolution {
    pub name: String,
    pub description: String,
    pub members: Vec<SetMember>,
}

/// What installing a set did. Every member is attempted, so one failure never
/// hides the others; the caller decides what a partial result means.
#[derive(Debug, Default)]
pub struct SetInstallResult {
    pub installed: Vec<InstallOutcome>,
    /// `(member, reason)` for members that were attempted and failed.
    pub failed: Vec<(String, String)>,
    /// Members already installed, left exactly as they are.
    pub already_installed: Vec<String>,
    /// `(member, reason)` for members this platform cannot install: no catalog
    /// entry, release or checksum for it.
    pub unavailable: Vec<(String, String)>,
    /// Members another setup run offered while this one downloaded them:
    /// not installed here, and counted as offered.
    pub offered_elsewhere: Vec<String>,
}

const OFFERED_FILE: &str = "offered-sets.json";

/// What setup has already done with one set in this plugin store. A set is offered
/// once: a member the operator later removes is never put back by setup, and
/// members added to the set later are not installed by it either. A member
/// that failed is not recorded, so the next setup retries it.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SetOffer {
    /// True once an offer finished with no failed member: setup then leaves
    /// the set alone without reading the catalog.
    pub complete: bool,
    /// The set's membership when it was first offered. Later runs only
    /// retry members of this snapshot, so a member added to the set after the
    /// one offer is never installed by setup, even while a failed one retries.
    #[serde(default)]
    pub snapshot: Vec<String>,
    /// Members installed, already present, or unavailable here when offered.
    pub members: Vec<String>,
}

impl SetOffer {
    /// The offer after `result`: a member that landed, was already there or
    /// has no release here counts as offered; a failed one is not, so the
    /// next setup retries it, and the set is complete only when none failed.
    /// A snapshot member the set (`set_members`) no longer lists counts as
    /// offered: there is nothing left to offer for it.
    pub fn after(&self, set_members: &[String], result: &SetInstallResult) -> SetOffer {
        let mut members = self.members.clone();
        members.extend(result.installed.iter().map(|o| o.metadata.name.clone()));
        members.extend(result.already_installed.iter().cloned());
        members.extend(result.unavailable.iter().map(|(name, _)| name.clone()));
        members.extend(result.offered_elsewhere.iter().cloned());
        members.extend(
            self.snapshot
                .iter()
                .filter(|member| !set_members.contains(member))
                .cloned(),
        );
        members.sort();
        members.dedup();
        let snapshot = if self.snapshot.is_empty() {
            set_members.to_vec()
        } else {
            self.snapshot.clone()
        };
        SetOffer {
            complete: result.failed.is_empty(),
            snapshot,
            members,
        }
    }

    /// What two runs recorded, together: neither can take back what the
    /// other recorded. A member either recorded stays recorded and the first
    /// snapshot stays. The merge is complete when a run completed and every
    /// member of the kept snapshot is recorded: a run that read another
    /// snapshot cannot complete a member it never offered, which the next
    /// setup then retries.
    fn merged_with(self, other: SetOffer) -> SetOffer {
        let mut members = self.members;
        members.extend(other.members);
        members.sort();
        members.dedup();
        let snapshot = if self.snapshot.is_empty() {
            other.snapshot
        } else {
            self.snapshot
        };
        let snapshot_offered = snapshot.iter().all(|member| members.contains(member));
        SetOffer {
            complete: (self.complete || other.complete) && snapshot_offered,
            snapshot,
            members,
        }
    }
}

pub fn read_set_offer(store_root: &std::path::Path, set_name: &str) -> Result<SetOffer> {
    Ok(read_offers(store_root)?
        .remove(set_name)
        .unwrap_or_default())
}

/// The members the record lists as offered for `set_name`.
pub(crate) fn offered_members(store_root: &std::path::Path, set_name: &str) -> Result<Vec<String>> {
    Ok(read_set_offer(store_root, set_name)?.members)
}

/// Record `offer` for `set_name`, merged with the record as it is now under
/// the store's write lock: another setup run may have recorded more since
/// this one read it, and what it recorded is kept.
pub fn record_set_offer(
    store_root: &std::path::Path,
    set_name: &str,
    offer: SetOffer,
) -> Result<()> {
    let _lock = PluginStore::new(store_root).try_lock_writes()?;
    record_set_offer_under_lock(store_root, set_name, offer)
}

/// Record one successfully committed member before another writer can remove it.
pub(crate) fn record_offered_member_under_lock(
    store_root: &std::path::Path,
    set_name: &str,
    member: &str,
) -> Result<()> {
    record_set_offer_under_lock(
        store_root,
        set_name,
        SetOffer {
            members: vec![member.to_string()],
            ..SetOffer::default()
        },
    )
}

fn record_set_offer_under_lock(
    store_root: &std::path::Path,
    set_name: &str,
    offer: SetOffer,
) -> Result<()> {
    let mut offers = read_offers(store_root)?;
    let merged = match offers.remove(set_name) {
        Some(latest) => latest.merged_with(offer),
        None => offer,
    };
    offers.insert(set_name.to_string(), merged);
    let path = store_root.join(OFFERED_FILE);
    // Write beside the record and rename over it, so a crash never leaves a
    // torn file.
    let temp = store_root.join(format!("{OFFERED_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&temp, serde_json::to_vec(&offers)?)
        .with_context(|| format!("write {}", temp.display()))?;
    std::fs::rename(&temp, &path).with_context(|| format!("replace {}", path.display()))
}

fn read_offers(
    store_root: &std::path::Path,
) -> Result<std::collections::BTreeMap<String, SetOffer>> {
    let path = store_root.join(OFFERED_FILE);
    match std::fs::read(&path) {
        // An unreadable record counts as none: the next setup offers the set
        // again (members already installed are left alone) instead of warning
        // forever about a file only setup writes.
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).unwrap_or_default()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Default::default()),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

impl SetResolution {
    /// Keep only the members of the snapshot the set was first offered with.
    pub fn only_members(mut self, snapshot: &[String]) -> Self {
        self.members
            .retain(|member| snapshot.contains(&member.name));
        self
    }

    /// Drop the members setup already offered for this plugin store.
    pub fn without_members(mut self, offered: &[String]) -> Self {
        self.members
            .retain(|member| !offered.contains(&member.name));
        self
    }
}

/// Resolve `set_name` from one catalog snapshot for `target`. An unknown set
/// is an error, never an empty resolution.
pub fn resolve_set(catalog: &PluginCatalog, set_name: &str, target: &str) -> Result<SetResolution> {
    let set = catalog.find_set(set_name).with_context(|| {
        let known: Vec<&str> = catalog.sets().iter().map(|set| set.name.as_str()).collect();
        if known.is_empty() {
            format!(
                "the plugin catalog publishes no plugin set named '{set_name}' (it lists no sets)"
            )
        } else {
            format!(
                "the plugin catalog publishes no plugin set named '{set_name}'; available sets: {}",
                known.join(", ")
            )
        }
    })?;
    let members = set
        .plugins
        .iter()
        .map(|member| member_status(catalog.find_exact(member), member, target))
        .collect();
    Ok(SetResolution {
        name: set.name.clone(),
        description: set.description.clone(),
        members,
    })
}

fn member_status(entry: Option<&CatalogEntry>, name: &str, target: &str) -> SetMember {
    let Some(entry) = entry else {
        return SetMember {
            name: name.to_string(),
            version: None,
            availability: MemberAvailability::Unavailable("not in the plugin catalog".to_string()),
        };
    };
    let availability = match entry.pinned_release(target) {
        Ok(_) => MemberAvailability::Available,
        Err(error) => MemberAvailability::Unavailable(format!("{error:#}")),
    };
    SetMember {
        name: entry.name.clone(),
        version: entry.version.clone(),
        availability,
    }
}

/// Install the members of `resolution` that are available and not yet
/// installed, one at a time through `install_member`, which receives the
/// shared progress reporter. Retrying is safe: members that landed are
/// skipped as already installed.
pub async fn install_set_with<P>(
    resolution: &SetResolution,
    store: &PluginStore,
    progress: &mut P,
    mut install_member: impl AsyncFnMut(&str, &mut P) -> Result<InstallOutcome>,
) -> Result<SetInstallResult> {
    let mut result = SetInstallResult::default();
    for member in &resolution.members {
        // Installed first: a member installed from an archive has no catalog
        // pin, and is still installed. One member's unreadable record fails
        // that member only.
        match store.load_optional(&member.name) {
            Ok(Some(_)) => {
                result.already_installed.push(member.name.clone());
                continue;
            }
            Ok(None) => {}
            Err(error) => {
                result.failed.push((
                    member.name.clone(),
                    format!("cannot read its installed record: {error:#}"),
                ));
                continue;
            }
        }
        if let MemberAvailability::Unavailable(reason) = &member.availability {
            result
                .unavailable
                .push((member.name.clone(), reason.clone()));
            continue;
        }
        match install_member(&member.name, progress).await {
            // Installed by someone else while this member downloaded: theirs
            // is kept, as for a member that was already there.
            Ok(outcome) if !outcome.changed => {
                result.already_installed.push(member.name.clone());
            }
            Ok(outcome) => result.installed.push(outcome),
            Err(error) if error.is::<crate::install::OfferedMeanwhile>() => {
                result.offered_elsewhere.push(member.name.clone());
            }
            Err(error) => result
                .failed
                .push((member.name.clone(), format!("{error:#}"))),
        }
    }
    Ok(result)
}

/// Install a set from one catalog snapshot: every member is installed at the
/// release that snapshot pins. `respect_offer_record` is setup's: a member
/// the offer record lists by commit time is left out (see
/// [`install_catalog_entry_unless_offered`]); `plugins install --set` is an
/// explicit request and ignores the record.
pub async fn install_set(
    catalog: &PluginCatalog,
    set_name: &str,
    offer: &SetOffer,
    respect_offer_record: bool,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> Result<SetInstallResult> {
    let mut resolution = resolve_set(catalog, set_name, options.target.triple())?;
    if !offer.snapshot.is_empty() {
        resolution = resolution.only_members(&offer.snapshot);
    }
    let resolution = resolution.without_members(&offer.members);
    let store = PluginStore::new(&options.store_root);
    install_set_with(&resolution, &store, progress, async |name, progress| {
        let entry = catalog
            .find_exact(name)
            .with_context(|| format!("'{name}' is not in the plugin catalog"))?;
        if respect_offer_record {
            install_catalog_entry_unless_offered(entry, set_name, options, progress).await
        } else {
            install_catalog_entry(entry, options, progress).await
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::InstalledPluginMetadata;
    use anyhow::bail;
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        path::PathBuf,
        thread,
    };
    use tempfile::TempDir;

    const TARGET: &str = "x86_64-unknown-linux-gnu";
    const SHA: &str = "abababababababababababababababababababababababababababababababab";

    fn entry_line(name: &str, pinned: bool) -> String {
        let pin = if pinned {
            format!(r#","version":"v1.0.0","sha256":{{"{TARGET}":"{SHA}"}}"#)
        } else {
            String::new()
        };
        format!(
            r#"{{"name":"{name}","description":"{name} plugin","github_url":"https://github.com/acme/{name}","author_email":"dev@example.com","author_name":"Acme"{pin}}}"#
        )
    }

    fn catalog(entries: &[(&str, bool)], sets: &str) -> PluginCatalog {
        let body = entries
            .iter()
            .map(|(name, pinned)| entry_line(name, *pinned))
            .collect::<Vec<_>>()
            .join("\n");
        PluginCatalog::parse_jsonl(&body)
            .unwrap()
            .with_sets(PluginCatalog::parse_sets_jsonl(sets).unwrap())
            .unwrap()
    }

    const RECOMMENDED: &str =
        r#"{"name":"recommended","description":"Start here","plugins":["alpha","beta","gamma"]}"#;

    fn installed(name: &str) -> InstalledPluginMetadata {
        InstalledPluginMetadata {
            name: name.to_string(),
            source_repository: format!("https://github.com/acme/{name}"),
            installed_version: "v1.0.0".to_string(),
            target_triple: TARGET.to_string(),
            downloaded_asset_name: format!("{name}.tar.gz"),
            install_path: PathBuf::from("/nonexistent"),
            enabled: true,
            manifest: None,
            last_protocol_version: None,
            last_status: None,
            last_error: None,
            verified_sha256: None,
        }
    }

    #[test]
    fn resolving_reports_availability_per_member() {
        let catalog = catalog(
            &[("alpha", true), ("beta", false)],
            r#"{"name":"recommended","description":"d","plugins":["alpha","beta"]}"#,
        );
        let resolution = resolve_set(&catalog, "recommended", TARGET).unwrap();
        assert_eq!(
            resolution.members[0].availability,
            MemberAvailability::Available
        );
        assert!(matches!(
            &resolution.members[1].availability,
            MemberAvailability::Unavailable(reason) if reason.contains("pins no version")
        ));
        let other = resolve_set(&catalog, "recommended", "aarch64-apple-darwin").unwrap();
        assert!(matches!(
            &other.members[0].availability,
            MemberAvailability::Unavailable(reason) if reason.contains("no sha256")
        ));
    }

    #[test]
    fn an_unknown_set_is_an_error_naming_the_available_ones() {
        let catalog = catalog(
            &[("alpha", true)],
            r#"{"name":"recommended","description":"d","plugins":["alpha"]}"#,
        );
        let error = resolve_set(&catalog, "nope", TARGET)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("'nope'") && error.contains("recommended"),
            "{error}"
        );
        let none = PluginCatalog::parse_jsonl(&entry_line("alpha", true)).unwrap();
        let error = resolve_set(&none, "recommended", TARGET)
            .unwrap_err()
            .to_string();
        assert!(error.contains("lists no sets"), "{error}");
    }

    /// One member fails, one lands, one is unavailable: every member is still
    /// attempted, and a retry installs only the member that failed.
    #[tokio::test]
    async fn a_partial_install_reports_each_member_and_a_retry_skips_what_landed() {
        let catalog = catalog(
            &[("alpha", true), ("beta", true), ("gamma", false)],
            RECOMMENDED,
        );
        let resolution = resolve_set(&catalog, "recommended", TARGET).unwrap();
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let mut attempts = Vec::new();

        let first = install_set_with(&resolution, &store, &mut (), async |name, _| {
            attempts.push(name.to_string());
            if name == "beta" {
                bail!("download failed");
            }
            let metadata = installed(name);
            store.save(&metadata)?;
            Ok(InstallOutcome {
                metadata,
                changed: true,
            })
        })
        .await
        .unwrap();
        assert_eq!(attempts, ["alpha", "beta"]);
        assert_eq!(first.installed.len(), 1);
        assert_eq!(
            first.failed,
            [("beta".to_string(), "download failed".to_string())]
        );
        assert_eq!(first.unavailable.len(), 1);
        assert_eq!(first.unavailable[0].0, "gamma");

        let mut retried = Vec::new();
        let second = install_set_with(&resolution, &store, &mut (), async |name, _| {
            retried.push(name.to_string());
            let metadata = installed(name);
            store.save(&metadata)?;
            Ok(InstallOutcome {
                metadata,
                changed: true,
            })
        })
        .await
        .unwrap();
        assert_eq!(retried, ["beta"]);
        assert_eq!(second.already_installed, ["alpha"]);
    }

    /// A member installed from an archive has no catalog pin on this platform
    /// and is still reported as installed, not unavailable.
    #[tokio::test]
    async fn an_installed_member_without_a_pin_is_installed_not_unavailable() {
        let catalog = catalog(
            &[("alpha", false)],
            r#"{"name":"recommended","description":"d","plugins":["alpha"]}"#,
        );
        let resolution = resolve_set(&catalog, "recommended", TARGET).unwrap();
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        store.save(&installed("alpha")).unwrap();
        let result = install_set_with(&resolution, &store, &mut (), async |_, _| {
            panic!("an installed member is not installed again")
        })
        .await
        .unwrap();
        assert_eq!(result.already_installed, ["alpha"]);
        assert!(result.unavailable.is_empty());
    }

    /// A member another setup run offered while this one downloaded is not
    /// installed by this one and counts as offered.
    #[tokio::test]
    async fn a_member_offered_meanwhile_is_counted_as_offered() {
        let catalog = catalog(
            &[("alpha", true)],
            r#"{"name":"recommended","description":"d","plugins":["alpha"]}"#,
        );
        let resolution = resolve_set(&catalog, "recommended", TARGET).unwrap();
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let result = install_set_with(&resolution, &store, &mut (), async |_, _| {
            Err(crate::install::OfferedMeanwhile.into())
        })
        .await
        .unwrap();
        assert_eq!(result.offered_elsewhere, ["alpha"]);
        assert!(result.failed.is_empty());
        let offer = SetOffer::default().after(&["alpha".to_string()], &result);
        assert!(offer.complete && offer.members == ["alpha"]);
    }

    /// A corrupt installed record fails that member only; the rest of the set
    /// still installs.
    #[tokio::test]
    async fn an_unreadable_installed_record_does_not_stop_the_other_members() {
        let catalog = catalog(
            &[("alpha", true), ("beta", true)],
            r#"{"name":"recommended","description":"d","plugins":["alpha","beta"]}"#,
        );
        let resolution = resolve_set(&catalog, "recommended", TARGET).unwrap();
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        store.save(&installed("alpha")).unwrap();
        let record = std::fs::read_dir(temp.path())
            .unwrap()
            .flatten()
            .flat_map(|entry| std::fs::read_dir(entry.path()).unwrap().flatten())
            .map(|entry| entry.path())
            .find(|path| path.extension().is_some_and(|ext| ext == "json"))
            .expect("alpha's metadata file");
        std::fs::write(&record, "{not json").unwrap();

        let result = install_set_with(&resolution, &store, &mut (), async |name, _| {
            let metadata = installed(name);
            Ok(InstallOutcome {
                metadata,
                changed: true,
            })
        })
        .await
        .unwrap();
        assert_eq!(result.failed.len(), 1);
        assert_eq!(result.failed[0].0, "alpha");
        assert_eq!(result.installed.len(), 1);
        assert_eq!(result.installed[0].metadata.name, "beta");
    }

    #[test]
    fn a_set_offer_is_recorded_per_set_and_survives() {
        let temp = TempDir::new().unwrap();
        let root = temp.path().join("plugins");
        assert_eq!(
            read_set_offer(&root, "recommended").unwrap(),
            SetOffer::default()
        );
        let offer = SetOffer {
            complete: false,
            snapshot: vec!["alpha".to_string(), "beta".to_string()],
            members: vec!["alpha".to_string()],
        };
        record_set_offer(&root, "recommended", offer.clone()).unwrap();
        record_set_offer(
            &root,
            "extras",
            SetOffer {
                complete: true,
                snapshot: vec![],
                members: vec![],
            },
        )
        .unwrap();
        assert_eq!(read_set_offer(&root, "recommended").unwrap(), offer);
        assert!(read_set_offer(&root, "extras").unwrap().complete);
        assert_eq!(read_set_offer(&root, "other").unwrap(), SetOffer::default());
        // The record is a file in the store root, not a plugin.
        assert!(PluginStore::new(&root).list().unwrap().is_empty());
    }

    /// Two setup runs read the same record; the one that finished writes
    /// first, the slower partial one second. The record keeps both.
    #[test]
    fn a_slower_partial_run_cannot_take_back_a_completed_offer() {
        let temp = TempDir::new().unwrap();
        let snapshot = vec!["alpha".to_string(), "beta".to_string()];
        let completed = SetOffer {
            complete: true,
            snapshot: snapshot.clone(),
            members: snapshot.clone(),
        };
        record_set_offer(temp.path(), "recommended", completed.clone()).unwrap();
        record_set_offer(
            temp.path(),
            "recommended",
            SetOffer {
                complete: false,
                snapshot: snapshot.clone(),
                members: vec!["alpha".to_string()],
            },
        )
        .unwrap();
        assert_eq!(
            read_set_offer(temp.path(), "recommended").unwrap(),
            completed
        );
    }

    /// A member another run installed meanwhile is reported as already
    /// installed, not as installed by this run.
    #[tokio::test]
    async fn a_member_installed_meanwhile_counts_as_already_installed() {
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let resolution = resolve_set(
            &catalog(
                &[("alpha", true)],
                r#"{"name":"recommended","description":"d","plugins":["alpha"]}"#,
            ),
            "recommended",
            TARGET,
        )
        .unwrap();
        let result = install_set_with(&resolution, &store, &mut (), async |name, _| {
            Ok(InstallOutcome {
                metadata: installed(name),
                changed: false,
            })
        })
        .await
        .unwrap();
        assert_eq!(result.already_installed, ["alpha"]);
        assert!(result.installed.is_empty());
    }

    /// A run that read a different snapshot cannot complete a member of the
    /// kept snapshot it never offered; the next setup offers it and, once the
    /// set no longer lists it, counts it as offered.
    #[test]
    fn a_merged_offer_completes_only_when_its_snapshot_is_offered() {
        let temp = TempDir::new().unwrap();
        let both = vec!["alpha".to_string(), "beta".to_string()];
        // Run A offered both; beta failed.
        record_set_offer(
            temp.path(),
            "recommended",
            SetOffer {
                complete: false,
                snapshot: both.clone(),
                members: vec!["alpha".to_string()],
            },
        )
        .unwrap();
        // Run B read no record and saw the set as [alpha] only.
        record_set_offer(
            temp.path(),
            "recommended",
            SetOffer {
                complete: true,
                snapshot: vec!["alpha".to_string()],
                members: vec!["alpha".to_string()],
            },
        )
        .unwrap();
        let merged = read_set_offer(temp.path(), "recommended").unwrap();
        assert!(!merged.complete);
        assert_eq!(merged.snapshot, both);

        // The next setup sees the set as [alpha]: beta is no longer listed,
        // so it counts as offered and the set completes.
        let next = merged.after(&["alpha".to_string()], &SetInstallResult::default());
        assert!(next.complete);
        assert_eq!(next.members, both);
        // While the set still lists beta, a run that installs it completes it.
        let installed_beta = SetInstallResult {
            installed: vec![InstallOutcome {
                metadata: installed("beta"),
                changed: true,
            }],
            ..SetInstallResult::default()
        };
        let retried = merged.after(&both, &installed_beta);
        assert!(retried.complete);
        assert_eq!(retried.members, both);
    }

    /// A failed member is not offered, so the next setup retries it, and the
    /// set is complete only once nothing failed.
    #[test]
    fn a_failed_member_stays_unoffered_until_it_lands() {
        let mut result = SetInstallResult {
            already_installed: vec!["alpha".to_string()],
            unavailable: vec![("gamma".to_string(), "no release".to_string())],
            failed: vec![("beta".to_string(), "download failed".to_string())],
            ..SetInstallResult::default()
        };
        let set = ["alpha", "beta", "gamma"].map(String::from);
        let first = SetOffer::default().after(&set, &result);
        assert!(!first.complete);
        assert_eq!(first.members, ["alpha", "gamma"]);
        assert_eq!(first.snapshot, set);

        result.failed.clear();
        result.installed.push(InstallOutcome {
            metadata: installed("beta"),
            changed: true,
        });
        // The set gained `delta` since the first offer: the snapshot keeps it
        // out of the retry.
        let grown = ["alpha", "beta", "gamma", "delta"].map(String::from);
        let second = first.after(&grown, &result);
        assert!(second.complete);
        assert_eq!(second.members, ["alpha", "beta", "gamma"]);
        assert_eq!(second.snapshot, set);
    }

    /// A torn or corrupt record counts as none instead of wedging setup, and
    /// recording over it repairs it.
    #[test]
    fn a_corrupt_offer_record_counts_as_none_and_is_repaired() {
        let temp = TempDir::new().unwrap();
        std::fs::write(temp.path().join(OFFERED_FILE), "{torn").unwrap();
        assert_eq!(
            read_set_offer(temp.path(), "recommended").unwrap(),
            SetOffer::default()
        );
        let offer = SetOffer {
            complete: true,
            ..SetOffer::default()
        };
        record_set_offer(temp.path(), "recommended", offer.clone()).unwrap();
        assert_eq!(read_set_offer(temp.path(), "recommended").unwrap(), offer);
    }

    #[test]
    fn a_resolution_keeps_only_the_snapshot_members_that_are_not_offered() {
        let catalog = catalog(
            &[("alpha", true), ("beta", true), ("gamma", true)],
            r#"{"name":"recommended","description":"d","plugins":["alpha","beta","gamma"]}"#,
        );
        let resolution = resolve_set(&catalog, "recommended", TARGET)
            .unwrap()
            .only_members(&["alpha".to_string(), "beta".to_string()])
            .without_members(&["alpha".to_string()]);
        let names: Vec<&str> = resolution.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["beta"]);
    }

    #[test]
    fn offered_members_are_dropped_from_a_resolution() {
        let catalog = catalog(
            &[("alpha", true), ("beta", true)],
            r#"{"name":"recommended","description":"d","plugins":["alpha","beta"]}"#,
        );
        let resolution = resolve_set(&catalog, "recommended", TARGET)
            .unwrap()
            .without_members(&["alpha".to_string()]);
        assert_eq!(resolution.members.len(), 1);
        assert_eq!(resolution.members[0].name, "beta");
    }

    #[tokio::test]
    async fn a_set_install_never_touches_an_installed_member() {
        let catalog = catalog(
            &[("alpha", true)],
            r#"{"name":"recommended","description":"d","plugins":["alpha"]}"#,
        );
        let resolution = resolve_set(&catalog, "recommended", TARGET).unwrap();
        let temp = TempDir::new().unwrap();
        let store = PluginStore::new(temp.path());
        let mut disabled = installed("alpha");
        disabled.enabled = false;
        store.save(&disabled).unwrap();
        let result = install_set_with(
            &resolution,
            &store,
            &mut (),
            async |_, _| -> Result<InstallOutcome> {
                panic!("an installed member must not be reinstalled")
            },
        )
        .await
        .unwrap();
        assert!(result.installed.is_empty() && result.failed.is_empty());
        assert!(!store.load("alpha").unwrap().enabled);
    }

    /// Serve `routes` (path -> body) from a local server so catalog fetches
    /// never reach the network; unlisted paths answer 404.
    fn serve(routes: &'static [(&'static str, &'static str)]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                reader.read_line(&mut request_line).unwrap();
                let mut header = String::new();
                while reader.read_line(&mut header).is_ok() && header.trim() != "" {
                    header.clear();
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_string();
                let found = routes.iter().find(|(route, _)| *route == path);
                let (status, body) = match found {
                    Some((_, body)) => ("200 OK", *body),
                    None => ("404 Not Found", ""),
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = reader.read(&mut [0u8; 0]);
            }
        });
        base
    }

    const PLUGINS: &str = r#"{"name":"alpha","description":"A","github_url":"https://github.com/acme/alpha","author_email":"d@example.com","author_name":"Acme"}"#;

    #[tokio::test]
    async fn fetching_reads_plugins_and_sets_from_the_catalog_location() {
        let base = serve(&[
            ("/plugins.jsonl", PLUGINS),
            (
                "/plugin-sets.jsonl",
                r#"{"name":"recommended","description":"d","plugins":["alpha"]}"#,
            ),
        ]);
        let plugins_url = format!("{base}/plugins.jsonl");
        let sets_url = crate::catalog::sets_url_for(&plugins_url);
        let (catalog, problem) = PluginCatalog::fetch_with_sets(
            // Loopback fixture: an inherited HTTP_PROXY must not take it.
            &reqwest::Client::builder().no_proxy().build().unwrap(),
            &plugins_url,
            sets_url.as_deref(),
        )
        .await
        .unwrap();
        assert_eq!(problem, None);
        assert_eq!(catalog.find_set("recommended").unwrap().plugins, ["alpha"]);
    }

    /// A missing or broken sets file leaves a usable plugin catalog with no
    /// sets and says why; it never fails the plugin catalog read.
    #[tokio::test]
    async fn a_broken_sets_file_leaves_the_plugin_catalog_readable() {
        let base = serve(&[("/plugins.jsonl", PLUGINS)]);
        let plugins_url = format!("{base}/plugins.jsonl");
        let sets_url = crate::catalog::sets_url_for(&plugins_url);
        let (catalog, problem) = PluginCatalog::fetch_with_sets(
            // Loopback fixture: an inherited HTTP_PROXY must not take it.
            &reqwest::Client::builder().no_proxy().build().unwrap(),
            &plugins_url,
            sets_url.as_deref(),
        )
        .await
        .unwrap();
        assert!(catalog.find_exact("alpha").is_some());
        assert!(catalog.sets().is_empty());
        assert!(problem.unwrap().contains("404"));
    }
}
