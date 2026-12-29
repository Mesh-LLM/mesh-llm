//! The catalog plugin-set surface shared by `plugins sets`, `setup`, and
//! `update`: fetching one catalog snapshot per operation, rendering sets for
//! humans, offering the recommended set when attended, and installing a set
//! with per-plugin results.
//!
//! Machine-readable output never sees any of this rendering; set operations
//! today are human-facing commands.

use std::io::{IsTerminal, Write};

use anyhow::Result;
use mesh_llm_plugin_manager::{
    MemberAvailability, PluginCatalog, PluginInstallOptions, PluginProgressEvent,
    PluginProgressReporter, SetInstallResult,
};

use crate::plugin::CliPluginProgress;

/// The catalog set setup and update offer by name.
pub const RECOMMENDED_SET: &str = "recommended";

pub use mesh_llm_plugin_manager::upgrade_gate::fetch_catalog;

/// An operator is attended only on an interactive terminal without
/// `--no-interactive`; automation and missing input must never be prompted.
pub fn attended(no_interactive: bool) -> bool {
    !no_interactive && std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

/// Render `mesh-llm plugins sets list`.
pub fn render_sets_list(catalog: &PluginCatalog) -> Vec<String> {
    let mut lines = vec!["ℹ️  Plugin sets".to_string()];
    if catalog.sets().is_empty() {
        lines.push("ℹ️  The catalog publishes no plugin sets.".to_string());
    }
    lines.push("NAME\tDESCRIPTION".to_string());
    for set in catalog.sets() {
        lines.push(format!("{}\t{}", set.name, set.description));
    }
    lines
}

/// Render `mesh-llm plugins sets show NAME`, including per-member platform
/// availability. Returns `Err` for an unknown set so the caller can fail
/// with guidance.
pub fn render_set_show(
    catalog: &PluginCatalog,
    name: &str,
    target: &str,
    host_version: &str,
) -> Result<Vec<String>> {
    let resolution = mesh_llm_plugin_manager::resolve_set(catalog, name, target, host_version)?;
    let mut lines = vec![format!(
        "ℹ️  Set: {} — {}",
        resolution.name, resolution.description
    )];
    if resolution.members.is_empty() {
        lines.push("ℹ️  This set is empty.".to_string());
    }
    lines.push("NAME\tDESCRIPTION\tAVAILABILITY".to_string());
    for member in &resolution.members {
        lines.push(format!(
            "{}\t{}\t{}",
            member.name,
            member.description,
            match &member.availability {
                MemberAvailability::Available => "Available".to_string(),
                MemberAvailability::Unavailable(reason) => reason.clone(),
            }
        ));
    }
    let installable = resolution
        .members
        .iter()
        .any(|member| member.availability == MemberAvailability::Available);
    if installable {
        lines.push(format!(
            "Install this set:\n  mesh-llm plugins sets install {name}"
        ));
    } else {
        lines.push("ℹ️  No members of this set can be installed on this platform.".to_string());
    }
    Ok(lines)
}

/// Describe an attended offer's set and eligible members. Skip the prompt
/// when the set is absent or nothing supports this target and host.
pub fn offer_lines(
    catalog: &PluginCatalog,
    set_name: &str,
    target: &str,
    host_version: &str,
) -> Option<Vec<String>> {
    let resolution =
        mesh_llm_plugin_manager::resolve_set(catalog, set_name, target, host_version).ok()?;
    let members: Vec<_> = resolution
        .members
        .iter()
        .filter(|member| member.availability == MemberAvailability::Available)
        .map(|member| format!("  {}  {}", member.name, member.description))
        .collect();
    if members.is_empty() {
        return None;
    }
    Some(vec![
        format!("ℹ️  {set_name} plugin set — {}", resolution.description),
        members.join("\n"),
    ])
}

/// Install the named set against one catalog snapshot, with the CLI progress
/// rendering and the summary line an explicit `plugins sets install NAME`
/// prints. Fails (returns Err) when any member could not be installed, after
/// reporting every per-plugin result.
pub async fn install_set_command(
    catalog: &PluginCatalog,
    set_name: &str,
    options: &PluginInstallOptions,
) -> Result<SetInstallResult> {
    let mut err = mesh_llm_events::console_err();
    if let Some(lines) = offer_lines(
        catalog,
        set_name,
        options.target.triple(),
        &options.host_version,
    ) {
        for line in lines {
            let _ = writeln!(err, "{line}");
        }
    }
    let _ = writeln!(err, "ℹ️  Installing plugin set: {set_name}");
    crate::plugin::migrate_legacy_records_best_effort(&options.store_root);
    let result = mesh_llm_plugin_manager::install_named_set(
        catalog,
        set_name,
        options.target.triple(),
        &options.host_version,
        options,
        &mut VerifyingPluginProgress::default(),
    )
    .await;
    // Record before propagating a failed call: a plugin that was `done` must
    // not stay `done` when the install that was meant to refresh it errored.
    record_explicit_install(catalog, set_name, options, &result);
    let result = result?;
    report_set_result(&result);
    if !result.is_complete() {
        let mut err = mesh_llm_events::console_err();
        for (name, reason) in &result.failed {
            let _ = writeln!(err, "❌ Could not install {name}: {reason}");
        }
        anyhow::bail!(
            "plugin set '{}' installed {} of {} members; retry with mesh-llm plugins sets install {set_name}",
            set_name,
            result.installed_count(),
            result.installed_count() + result.failed.len()
        );
    }
    Ok(result)
}

/// What a set installation prints when it finishes, per outcome.
pub fn report_set_result(result: &SetInstallResult) {
    let mut err = mesh_llm_events::console_err();
    for (name, reason) in &result.skipped {
        let _ = writeln!(err, "ℹ️  {name} skipped: {reason}");
    }
    if result.failed.is_empty() {
        let _ = writeln!(
            err,
            "✅ Set installation complete: {} installed.",
            result.installed_count()
        );
    }
}

/// The plugin progress rendering for set installs: the CLI spinner/gauge
/// plus the verification line each verified download prints.
#[derive(Default)]
pub struct VerifyingPluginProgress {
    inner: CliPluginProgress,
}

impl PluginProgressReporter for VerifyingPluginProgress {
    fn report(&mut self, event: PluginProgressEvent) {
        match event {
            PluginProgressEvent::DownloadFinished { asset } => {
                self.inner.report(PluginProgressEvent::DownloadFinished {
                    asset: asset.clone(),
                });
                let mut err = mesh_llm_events::console_err();
                let _ = writeln!(err, "✅ Archive verified.");
            }
            PluginProgressEvent::Warning { message } => {
                let mut err = mesh_llm_events::console_err();
                let _ = writeln!(err, "⚠️  {message}");
            }
            other => self.inner.report(other),
        }
    }
}

/// What optional plugin installation should do, decided before it runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptionalPluginPlan {
    /// Install this catalog set without prompting (explicit `--plugin-set`).
    InstallSet(String),
    /// Offer this set in a pre-checked picker when attended.
    Offer(String),
    /// Disclose this set, then install it without a picker. Only setup builds
    /// it, for an unattended run; `optional_plugin_plan` never returns it, so
    /// `mesh-llm update` keeps installing nothing new unattended.
    InstallRecommended(String),
    /// Skip optional plugin installation and say so.
    Skip(Option<String>),
}

/// Decide the optional-plugin plan for setup and update from the explicit
/// flags and the environment. `--skip-plugin-install` (or its deprecated
/// alias, or the legacy `MESH_LLM_NO_DEFAULT_PLUGINS` setting) skips optional
/// installation only; required repairs are never suppressed.
pub fn optional_plugin_plan(
    plugin_set: Option<&str>,
    skip_plugin_install: bool,
    legacy_no_default_plugins: bool,
    attended: bool,
) -> OptionalPluginPlan {
    if let Some(name) = plugin_set {
        return OptionalPluginPlan::InstallSet(name.to_string());
    }
    if skip_plugin_install || legacy_no_default_plugins {
        return OptionalPluginPlan::Skip(Some("Optional plugin installation skipped.".to_string()));
    }
    if !attended {
        return OptionalPluginPlan::Skip(None);
    }
    OptionalPluginPlan::Offer(RECOMMENDED_SET.to_string())
}

/// What the optional-plugin phase did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionalPluginResult {
    /// Nothing optional was installed: skipped, declined, or nothing to do.
    Skipped,
    /// Every eligible member landed.
    Installed(usize),
    /// Some members landed, some could not; a retry is guided.
    Incomplete(usize),
}

/// Windows finishes the host install after this process exits, so it cannot
/// reach the normal optional phase. Never silently discard a selected set.
pub fn handoff_optional_plugin_lines(plan: &OptionalPluginPlan) -> Vec<String> {
    let (name, action) = match plan {
        OptionalPluginPlan::InstallSet(name) => (name, "was not installed"),
        OptionalPluginPlan::Offer(name) => (name, "was not offered"),
        OptionalPluginPlan::InstallRecommended(name) => (name, "was not installed"),
        OptionalPluginPlan::Skip(_) => return Vec::new(),
    };
    vec![
        format!(
            "⚠️  Optional plugin set '{name}' {action}; the Windows host installer must finish first."
        ),
        format!("After the installer finishes: mesh-llm plugins sets install {name}"),
    ]
}

/// Run the optional-plugin phase of setup/update after the core work
/// succeeded. Optional failure never fails the host result: it warns, gives
/// retry guidance, and reports the installation as incomplete. `prompt`
/// answers "install set NAME?" for an attended offer; an explicit
/// `--plugin-set` selection never asks it.
pub async fn run_optional_plugin_phase(
    plan: &OptionalPluginPlan,
    host_version: &str,
) -> Result<OptionalPluginResult> {
    let mut err = mesh_llm_events::console_err();
    match plan {
        OptionalPluginPlan::Skip(reason) => {
            if let Some(reason) = reason {
                let _ = writeln!(err, "ℹ️  {reason}");
            } else {
                let _ = writeln!(err, "ℹ️  No optional plugin set selected.");
            }
            Ok(OptionalPluginResult::Skipped)
        }
        OptionalPluginPlan::InstallSet(name)
        | OptionalPluginPlan::Offer(name)
        | OptionalPluginPlan::InstallRecommended(name) => {
            let mut options = match PluginInstallOptions::from_env() {
                Ok(options) => options,
                Err(error) => {
                    // No usable plugin store on this machine (for example an
                    // unsupported platform): an incomplete optional install,
                    // never a failed core setup or upgrade.
                    let _ = writeln!(
                        err,
                        "⚠️  Optional plugin installation needs a plugin store ({error:#}). \
                         Optional plugin installation incomplete."
                    );
                    let _ = writeln!(err, "ℹ️  Retry: mesh-llm plugins sets install {name}");
                    return Ok(OptionalPluginResult::Incomplete(0));
                }
            };
            // An update may already have replaced the executable on disk; this
            // process still contains the old release's build information.
            options.host_version = host_version.to_string();
            let catalog = match fetch_catalog(&options).await {
                Ok(catalog) => catalog,
                Err(error) => {
                    let _ = writeln!(
                        err,
                        "⚠️  Could not read the plugin catalog ({error:#}). Optional plugin \
                         installation incomplete."
                    );
                    let _ = writeln!(err, "ℹ️  Retry: mesh-llm plugins sets install {name}");
                    return Ok(OptionalPluginResult::Incomplete(0));
                }
            };
            if matches!(
                plan,
                OptionalPluginPlan::Offer(_) | OptionalPluginPlan::InstallRecommended(_)
            ) {
                let members = match offered_members(&catalog, name, &options, host_version) {
                    Ok(members) => members,
                    Err(error) => {
                        let _ = writeln!(err, "⚠️  {error:#}");
                        let _ = writeln!(err, "ℹ️  Retry: mesh-llm plugins sets install {name}");
                        return Ok(OptionalPluginResult::Incomplete(0));
                    }
                };
                if members.is_empty() {
                    let _ = writeln!(
                        err,
                        "ℹ️  No members of plugin set '{name}' can be installed for this platform \
                         and host; nothing to offer."
                    );
                    return Ok(OptionalPluginResult::Skipped);
                }
                let choice = match choose_members(plan, members, name, &options.store_root) {
                    Ok(choice) => choice,
                    Err(done) => return Ok(done),
                };
                if choice.selected.is_empty() {
                    let _ = writeln!(err, "ℹ️  No plugins kept; nothing installed.");
                    if choice.aborted {
                        record_unseen_offer(&options.store_root, &choice.offered);
                    } else {
                        record_offer(&options.store_root, &choice.offered, &choice.selected, None);
                    }
                    return Ok(OptionalPluginResult::Skipped);
                }
                let result =
                    install_set_quiet_selected(&catalog, name, &choice.selected, &options).await;
                record_offer(
                    &options.store_root,
                    &choice.offered,
                    &choice.selected,
                    Some(&result),
                );
                record_unseen_offer(&options.store_root, &choice.announced);
                return Ok(report_optional_set_result(name, result));
            }
            let _ = writeln!(err, "ℹ️  Installing plugin set: {name}");
            let result = install_set_quiet(&catalog, name, &options).await;
            record_explicit_install(&catalog, name, &options, &result);
            Ok(report_optional_set_result(name, result))
        }
    }
}

/// Unattended: install once per machine. Members setup offered before are not
/// put back, a failed one is retried, and a member the set gained since is
/// announced, not installed. Returns the members to install and the ones
/// announced; `None` when the record cannot be read: installing then could put
/// back a plugin the operator removed, so setup leaves it alone.
fn unattended_members(
    members: Vec<mesh_llm_plugin_manager::SetMemberStatus>,
    name: &str,
    store_root: &std::path::Path,
) -> Option<UnattendedMembers> {
    let mut err = mesh_llm_events::console_err();
    let record = match crate::setup::offered_plugins::read_offered(store_root) {
        Ok(record) => record,
        Err(error) => {
            let _ = writeln!(
                err,
                "⚠️  Skipping the unattended plugin install: {error:#}. Delete that file to let \
                 setup install again, or run `mesh-llm plugins sets install {name}`."
            );
            return None;
        }
    };
    let plan = crate::setup::offered_plugins::plan_unattended(members, &record);
    if !plan.announce.is_empty() {
        let added: Vec<&str> = plan.announce.iter().map(|m| m.name.as_str()).collect();
        let _ = writeln!(
            err,
            "ℹ️  The '{name}' set has new plugins since setup last offered it: {}. Install \
             them with `mesh-llm plugins install {}`.",
            added.join(", "),
            added.join(" ")
        );
    }
    if plan.install.is_empty() && plan.announce.is_empty() {
        let _ = writeln!(
            err,
            "ℹ️  Setup already offered the '{name}' plugins on this machine; nothing new to \
             install. `mesh-llm plugins sets install {name}` adds any you removed."
        );
    }
    Some((plan.install, plan.announce))
}

/// The members an unattended run installs, and the ones it only announces.
type UnattendedMembers = (
    Vec<mesh_llm_plugin_manager::SetMemberStatus>,
    Vec<mesh_llm_plugin_manager::SetMemberStatus>,
);

/// Remember what this offer did so a later unattended run leaves removed or
/// declined plugins alone. `result` is `None` when nothing was installed.
fn record_offer(
    store_root: &std::path::Path,
    offered: &[mesh_llm_plugin_manager::SetMemberStatus],
    selected: &std::collections::BTreeSet<String>,
    result: Option<&Result<SetInstallResult>>,
) {
    if offered.is_empty() {
        return;
    }
    let recorded = if matches!(result, Some(Err(_))) {
        // The call failed as a whole: keep standings already on record.
        let (picked, declined): (Vec<_>, Vec<_>) = offered
            .iter()
            .map(|member| member.name.clone())
            .partition(|name| selected.contains(name));
        crate::setup::offered_plugins::record_errored_offer(store_root, &picked, &declined)
    } else {
        let failed = |name: &str| match result {
            Some(Ok(result)) => result.failed.iter().any(|(failed, _)| failed == name),
            _ => false,
        };
        let entries = crate::setup::offered_plugins::offer_entries(offered, selected, &failed);
        crate::setup::offered_plugins::record_offered(store_root, &entries)
    };
    if let Err(error) = recorded {
        let _ = writeln!(
            mesh_llm_events::console_err(),
            "⚠️  Could not record the offered plugins ({error:#}); a later `setup --yes` may \
             offer them again."
        );
    }
}

/// Record an Esc: members the record has not seen are done (the machine has
/// been offered the set), every standing already recorded stays as it is.
fn record_unseen_offer(
    store_root: &std::path::Path,
    offered: &[mesh_llm_plugin_manager::SetMemberStatus],
) {
    let entries: Vec<_> = offered
        .iter()
        .map(|member| {
            (
                member.name.clone(),
                crate::setup::offered_plugins::Standing::Done,
            )
        })
        .collect();
    if let Err(error) = crate::setup::offered_plugins::record_unseen(store_root, &entries) {
        let _ = writeln!(
            mesh_llm_events::console_err(),
            "⚠️  Could not record the offered plugins ({error:#}); a later `setup --yes` may \
             offer them again."
        );
    }
}

/// What an offer decided: the members to install, and every member whose
/// standing in the record this run changes.
struct Choice {
    selected: std::collections::BTreeSet<String>,
    offered: Vec<mesh_llm_plugin_manager::SetMemberStatus>,
    /// Esc at the picker: counts as the offer, but changes no standing the
    /// record already holds.
    aborted: bool,
    /// Members only announced: recorded done when the record has not seen
    /// them, never over a standing another process wrote since the plan.
    announced: Vec<mesh_llm_plugin_manager::SetMemberStatus>,
}

/// Decide what an offer installs. An unattended run, and a terminal that
/// cannot run the picker, share one path (`auto_scope`): the record decides
/// what is installed, retried or announced. The real picker lets the person
/// see the list and choose. `Err` carries the phase result when nothing is left
/// to install or the record cannot be read.
fn choose_members(
    plan: &OptionalPluginPlan,
    members: Vec<mesh_llm_plugin_manager::SetMemberStatus>,
    name: &str,
    store_root: &std::path::Path,
) -> std::result::Result<Choice, OptionalPluginResult> {
    let mut err = mesh_llm_events::console_err();
    let auto =
        |members, note, err: &mut dyn Write| auto_scope(members, name, store_root, note, err);
    if matches!(plan, OptionalPluginPlan::InstallRecommended(_)) {
        return auto(members, AutoNote::Unattended, &mut err);
    }
    let rows = crate::setup::plugin_disclosure::plugin_rows(&members);
    let mut aborted = false;
    let checks =
        match crate::setup::picker::multi_select(crate::setup::picker::PICKER_MESSAGE, &rows) {
            crate::setup::picker::PickerOutcome::Kept(checks) => checks,
            crate::setup::picker::PickerOutcome::Aborted => {
                aborted = true;
                vec![false; rows.len()]
            }
            // No picker here: a terminal's limits are not a decline, but nobody
            // can answer either, so it follows the unattended rules.
            crate::setup::picker::PickerOutcome::Unavailable => {
                return auto(members, AutoNote::NoPicker, &mut err);
            }
        };
    let _ = writeln!(
        err,
        "{}",
        crate::setup::plugin_disclosure::render_record(&members, &checks)
    );
    let selected = members
        .iter()
        .zip(&checks)
        .filter(|(_, kept)| **kept)
        .map(|(member, _)| member.name.clone())
        .collect();
    Ok(Choice {
        selected,
        offered: members,
        aborted,
        announced: Vec::new(),
    })
}

/// Why nobody is asked, for the line printed after the disclosure.
#[derive(Clone, Copy)]
enum AutoNote {
    Unattended,
    NoPicker,
}

/// The one code path for an offer nobody answers: install once per machine.
/// Members setup offered before are not put back, a failed one is retried and
/// a member the set gained since is announced, not installed. When the record
/// cannot be read nothing is installed and nothing is written.
fn auto_scope(
    members: Vec<mesh_llm_plugin_manager::SetMemberStatus>,
    name: &str,
    store_root: &std::path::Path,
    note: AutoNote,
    err: &mut dyn Write,
) -> std::result::Result<Choice, OptionalPluginResult> {
    let Some((install, announce)) = unattended_members(members, name, store_root) else {
        return Err(OptionalPluginResult::Incomplete(0));
    };
    if install.is_empty() {
        record_unseen_offer(store_root, &announce);
        return Err(OptionalPluginResult::Skipped);
    }
    let _ = writeln!(err, "{}", crate::setup::plugin_disclosure::render(&install));
    let _ = writeln!(
        err,
        "{}",
        match note {
            AutoNote::Unattended => "ℹ️  Setup is unattended; installing these plugins now.",
            AutoNote::NoPicker => {
                "ℹ️  No picker in this terminal; installing what setup recommends."
            }
        }
    );
    Ok(Choice {
        selected: install.iter().map(|member| member.name.clone()).collect(),
        offered: install,
        aborted: false,
        announced: announce,
    })
}

/// Record an explicit set install (`--plugin-set`, `plugins sets install`) so a
/// plugin it installed and the operator later removes is not put back by an
/// unattended setup. The record never blocks an explicit install.
fn record_explicit_install(
    catalog: &PluginCatalog,
    name: &str,
    options: &PluginInstallOptions,
    result: &Result<SetInstallResult>,
) {
    let Ok(members) = offered_members(catalog, name, options, &options.host_version) else {
        return;
    };
    let all: std::collections::BTreeSet<String> = members.iter().map(|m| m.name.clone()).collect();
    record_offer(&options.store_root, &members, &all, Some(result));
}

/// The installable members of the set setup is about to offer, resolved
/// against the same catalog snapshot the install will use.
fn offered_members(
    catalog: &PluginCatalog,
    name: &str,
    options: &PluginInstallOptions,
    host_version: &str,
) -> Result<Vec<mesh_llm_plugin_manager::SetMemberStatus>> {
    let resolution =
        mesh_llm_plugin_manager::resolve_set(catalog, name, options.target.triple(), host_version)?;
    Ok(crate::setup::plugin_disclosure::installable(
        &resolution.members,
    ))
}

/// Core setup/update has already succeeded: even an invalid optional
/// selection must be reported without discarding that result or its summary.
fn report_optional_set_result(
    name: &str,
    result: Result<SetInstallResult>,
) -> OptionalPluginResult {
    let mut err = mesh_llm_events::console_err();
    match result {
        Ok(result) => {
            for (skipped_name, reason) in &result.skipped {
                let _ = writeln!(err, "ℹ️  {skipped_name} skipped: {reason}");
            }
            if result.failed.is_empty() {
                if result.installed_count() == 0 {
                    let _ = writeln!(err, "ℹ️  No member of this set needed installing.");
                    OptionalPluginResult::Skipped
                } else {
                    let _ = writeln!(
                        err,
                        "✅ Plugin set installed: {} installed.",
                        result.installed_count()
                    );
                    OptionalPluginResult::Installed(result.installed_count())
                }
            } else {
                for (failed_name, reason) in &result.failed {
                    let _ = writeln!(
                        err,
                        "⚠️  Could not install {failed_name}: {reason}. Optional plugin \
                         installation incomplete."
                    );
                }
                let _ = writeln!(err, "ℹ️  Retry: mesh-llm plugins sets install {name}");
                OptionalPluginResult::Incomplete(result.installed_count())
            }
        }
        Err(error) => {
            let _ = writeln!(
                err,
                "⚠️  {error:#}. Optional plugin installation incomplete."
            );
            let _ = writeln!(err, "ℹ️  Retry: mesh-llm plugins sets install {name}");
            OptionalPluginResult::Incomplete(0)
        }
    }
}

/// Install a set without the command's own summary lines; per-member progress
/// still renders.
async fn install_set_quiet(
    catalog: &PluginCatalog,
    name: &str,
    options: &PluginInstallOptions,
) -> Result<SetInstallResult> {
    mesh_llm_plugin_manager::install_named_set(
        catalog,
        name,
        options.target.triple(),
        &options.host_version,
        options,
        &mut VerifyingPluginProgress::default(),
    )
    .await
}

/// The same quiet install, limited to the members an attended operator kept.
async fn install_set_quiet_selected(
    catalog: &PluginCatalog,
    name: &str,
    only: &std::collections::BTreeSet<String>,
    options: &PluginInstallOptions,
) -> Result<SetInstallResult> {
    mesh_llm_plugin_manager::install_named_set_selected(
        catalog,
        name,
        options.target.triple(),
        &options.host_version,
        Some(only),
        options,
        &mut VerifyingPluginProgress::default(),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENTRIES: &str = r#"{"name":"capsules","description":"Audit and provenance records","github_url":"https://github.com/Mesh-LLM/capsules","author_email":"m@meshllm.cloud","author_name":"Mesh LLM","version":"v0.1.0","sha256":{"x86_64-unknown-linux-gnu":"abababababababababababababababababababababababababababababababab"}}
"#;

    const SETS: &str = r#"{"name":"recommended","description":"Recommended plugins for MeshLLM","plugins":["capsules"]}"#;

    fn catalog() -> PluginCatalog {
        PluginCatalog::parse_jsonl(ENTRIES)
            .unwrap()
            .with_sets(vec![
                PluginCatalog::parse_set_json(SETS, "recommended").unwrap(),
            ])
            .unwrap()
    }

    #[test]
    fn sets_list_renders_one_row_per_set() {
        let lines = render_sets_list(&catalog());
        assert_eq!(lines[0], "ℹ️  Plugin sets");
        assert_eq!(lines[1], "NAME\tDESCRIPTION");
        assert_eq!(lines[2], "recommended\tRecommended plugins for MeshLLM");
    }

    #[test]
    fn sets_show_renders_availability_and_the_install_command() {
        let lines = render_set_show(
            &catalog(),
            "recommended",
            "x86_64-unknown-linux-gnu",
            "0.90.0",
        )
        .unwrap();
        assert!(lines[0].contains("Set: recommended"), "{lines:?}");
        assert!(lines[1].starts_with("NAME\tDESCRIPTION"), "{lines:?}");
        assert!(lines[2].contains("capsules"), "{lines:?}");
        assert!(
            lines
                .last()
                .unwrap()
                .contains("plugins sets install recommended"),
            "{lines:?}"
        );

        let error = render_set_show(&catalog(), "missing", "x86_64-unknown-linux-gnu", "0.90.0")
            .unwrap_err();
        assert!(format!("{error:#}").contains("Unknown plugin set 'missing'"));
    }

    #[test]
    fn the_offer_names_the_set_description_and_eligible_members() {
        let lines = offer_lines(
            &catalog(),
            "recommended",
            "x86_64-unknown-linux-gnu",
            "0.90.0",
        )
        .unwrap();
        assert_eq!(
            lines[0],
            "ℹ️  recommended plugin set — Recommended plugins for MeshLLM"
        );
        assert!(lines[1].contains("capsules"), "{lines:?}");
        assert!(offer_lines(&catalog(), "missing", "x86_64-unknown-linux-gnu", "0.90.0").is_none());
    }

    #[test]
    fn sets_with_no_platform_or_host_compatible_members_are_not_offered() {
        assert!(offer_lines(&catalog(), "recommended", "aarch64-apple-darwin", "0.90.0").is_none());
        let entries = ENTRIES.replace(
            "\"author_name\":\"Mesh LLM\"",
            "\"author_name\":\"Mesh LLM\",\"compatibility\":{\"max\":\"0.89.0\"}",
        );
        let catalog = PluginCatalog::parse_jsonl(&entries)
            .unwrap()
            .with_sets(vec![
                PluginCatalog::parse_set_json(SETS, "recommended").unwrap(),
            ])
            .unwrap();
        assert!(
            offer_lines(
                &catalog,
                "recommended",
                "x86_64-unknown-linux-gnu",
                "0.90.0"
            )
            .is_none()
        );
        assert!(
            offer_lines(
                &catalog,
                "recommended",
                "x86_64-unknown-linux-gnu",
                "0.89.0"
            )
            .is_some()
        );
    }

    #[test]
    fn an_empty_set_is_not_offered() {
        let catalog = PluginCatalog::parse_jsonl(ENTRIES)
            .unwrap()
            .with_sets(vec![
                PluginCatalog::parse_set_json(
                    r#"{"name":"empty","description":"Nothing here","plugins":[]}"#,
                    "empty",
                )
                .unwrap(),
            ])
            .unwrap();
        assert!(offer_lines(&catalog, "empty", "x86_64-unknown-linux-gnu", "0.90.0").is_none());
    }

    #[tokio::test]
    async fn an_unrelated_corrupt_record_does_not_block_set_installation() {
        use mesh_llm_plugin_manager::{InstalledPluginMetadata, PluginStore, PluginTarget};

        let root = tempfile::tempdir().unwrap();
        let options = PluginInstallOptions {
            store_root: root.path().join("store"),
            install_root: root.path().join("installed"),
            catalog_url: "unused".into(),
            target: PluginTarget::from_os_arch("linux", "x86_64").unwrap(),
            host_version: "0.90.0".into(),
        };
        let store = PluginStore::new(&options.store_root);
        let installed = InstalledPluginMetadata {
            name: "capsules".into(),
            source_repository: "https://github.com/Mesh-LLM/capsules".into(),
            installed_version: "v0.2.0".into(),
            target_triple: options.target.triple().into(),
            downloaded_asset_name: "capsules.tar.gz".into(),
            install_path: options.install_root.join("capsules"),
            enabled: false,
            default_managed: false,
            host_compatibility: None,
            allowed_surfaces: Some(Vec::new()),
            manifest: None,
            last_protocol_version: None,
            last_status: None,
            last_error: None,
            verified_sha256: None,
        };
        store.save(&installed).unwrap();
        let corrupt = options.store_root.join("broken/plugin-install.json");
        std::fs::create_dir_all(corrupt.parent().unwrap()).unwrap();
        std::fs::write(&corrupt, b"invalid metadata").unwrap();
        assert!(store.migrate_legacy_defaults().is_err());

        let result = install_set_command(&catalog(), "recommended", &options)
            .await
            .unwrap();

        assert!(result.is_complete());
        assert_eq!(result.installed_count(), 0);
        assert_eq!(result.skipped.len(), 1);
        assert!(result.skipped[0].1.contains("disabled"));
        assert_eq!(store.load("capsules").unwrap(), installed);
        assert_eq!(std::fs::read(corrupt).unwrap(), b"invalid metadata");
    }

    #[tokio::test]
    async fn an_unknown_optional_set_is_incomplete_but_the_standalone_command_fails() {
        let root = tempfile::tempdir().unwrap();
        let options = PluginInstallOptions {
            store_root: root.path().join("store"),
            install_root: root.path().join("installed"),
            catalog_url: "unused".into(),
            target: mesh_llm_plugin_manager::PluginTarget::from_os_arch("linux", "x86_64").unwrap(),
            host_version: "0.90.0".into(),
        };
        let error = install_set_command(&catalog(), "missing", &options)
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("Unknown plugin set 'missing'"));
        assert_eq!(
            report_optional_set_result("missing", Err(error)),
            OptionalPluginResult::Incomplete(0)
        );
    }

    #[test]
    fn windows_handoff_reports_selected_sets_and_the_post_installer_command() {
        let explicit =
            handoff_optional_plugin_lines(&OptionalPluginPlan::InstallSet("extra".into()));
        assert!(explicit[0].contains("'extra' was not installed"));
        assert_eq!(
            explicit[1],
            "After the installer finishes: mesh-llm plugins sets install extra"
        );
        let offer = handoff_optional_plugin_lines(&OptionalPluginPlan::Offer("recommended".into()));
        assert!(offer[0].contains("was not offered"));
        assert!(offer[1].ends_with("mesh-llm plugins sets install recommended"));
        let unattended = handoff_optional_plugin_lines(&OptionalPluginPlan::InstallRecommended(
            "recommended".into(),
        ));
        assert!(unattended[0].contains("'recommended' was not installed"));
        assert!(unattended[1].ends_with("mesh-llm plugins sets install recommended"));
        assert!(handoff_optional_plugin_lines(&OptionalPluginPlan::Skip(None)).is_empty());
    }

    #[test]
    fn explicit_selection_wins_and_unattended_defaults_to_no_optional_plugins() {
        assert_eq!(
            optional_plugin_plan(Some("extra"), false, false, false),
            OptionalPluginPlan::InstallSet("extra".into())
        );
        assert_eq!(
            optional_plugin_plan(Some("recommended"), true, false, true),
            OptionalPluginPlan::InstallSet("recommended".into()),
            "an explicit set with --skip-plugin-install is rejected at parse time"
        );
        assert_eq!(
            optional_plugin_plan(None, true, false, true),
            OptionalPluginPlan::Skip(Some("Optional plugin installation skipped.".into()))
        );
        assert_eq!(
            optional_plugin_plan(None, false, true, false),
            OptionalPluginPlan::Skip(Some("Optional plugin installation skipped.".into())),
            "the legacy environment default skips optional installation"
        );
        assert_eq!(
            optional_plugin_plan(None, false, false, false),
            OptionalPluginPlan::Skip(None),
            "unattended installs no optional plugin by default"
        );
        assert_eq!(
            optional_plugin_plan(None, false, false, true),
            OptionalPluginPlan::Offer(RECOMMENDED_SET.into())
        );
    }

    #[test]
    fn the_shared_plan_never_installs_unattended_so_update_installs_nothing_new() {
        for (set, skip, legacy, attended) in [
            (None, false, false, false),
            (None, false, false, true),
            (None, true, false, false),
            (None, false, true, true),
            (Some("extra"), false, false, false),
        ] {
            assert!(
                !matches!(
                    optional_plugin_plan(set, skip, legacy, attended),
                    OptionalPluginPlan::InstallRecommended(_)
                ),
                "set={set:?} skip={skip} legacy={legacy} attended={attended}"
            );
        }
    }

    #[test]
    fn auto_scope_discloses_once_and_installs_every_member_on_a_fresh_store() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        assert_eq!(members.len(), 1);
        let mut out = Vec::new();
        let choice = auto_scope(
            members,
            "recommended",
            root.path(),
            AutoNote::Unattended,
            &mut out,
        )
        .unwrap_or_else(|_| panic!("a fresh store installs"));
        let text = String::from_utf8(out).unwrap();
        assert_eq!(choice.selected, selected(&["capsules"]));
        assert_eq!(text.matches("Recommended plugins").count(), 1, "{text}");
        assert!(text.contains("--skip-plugin-install"), "{text}");
        assert!(text.contains("installing these plugins now"), "{text}");
        assert!(!text.contains("No picker"), "{text}");
    }

    fn options_in(root: &std::path::Path) -> PluginInstallOptions {
        PluginInstallOptions {
            store_root: root.to_path_buf(),
            install_root: "unused".into(),
            catalog_url: "unused".into(),
            target: mesh_llm_plugin_manager::PluginTarget::from_os_arch("linux", "x86_64").unwrap(),
            host_version: "0.90.0".into(),
        }
    }

    fn recommended_members(
        root: &std::path::Path,
    ) -> Vec<mesh_llm_plugin_manager::SetMemberStatus> {
        offered_members(&catalog(), "recommended", &options_in(root), "0.90.0").unwrap()
    }

    /// The names an unattended run would (install, announce).
    fn plan_names(
        members: Vec<mesh_llm_plugin_manager::SetMemberStatus>,
        root: &std::path::Path,
    ) -> (Vec<String>, Vec<String>) {
        let (install, announce) = unattended_members(members, "recommended", root).unwrap();
        let names = |v: Vec<mesh_llm_plugin_manager::SetMemberStatus>| {
            v.into_iter().map(|m| m.name).collect::<Vec<_>>()
        };
        (names(install), names(announce))
    }

    fn selected(names: &[&str]) -> std::collections::BTreeSet<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn landed() -> Result<SetInstallResult> {
        Ok(SetInstallResult {
            installed: Vec::new(),
            failed: Vec::new(),
            skipped: Vec::new(),
        })
    }

    fn extra_member(
        members: &[mesh_llm_plugin_manager::SetMemberStatus],
    ) -> mesh_llm_plugin_manager::SetMemberStatus {
        let mut extra = members[0].clone();
        extra.name = "later".into();
        extra
    }

    #[test]
    fn an_unattended_rerun_after_a_removal_does_not_reinstall_the_member() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        let (install, _) = plan_names(members.clone(), root.path());
        assert_eq!(install, vec!["capsules"], "nothing recorded: install all");
        record_offer(
            root.path(),
            &members,
            &selected(&["capsules"]),
            Some(&landed()),
        );
        // The operator removes `capsules`; the re-run still has the record.
        assert_eq!(plan_names(members, root.path()), (vec![], vec![]));
    }

    #[test]
    fn an_attended_offer_is_recorded_so_unattended_setup_leaves_removed_and_unchecked_alone() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        // Attended: the operator unchecked everything (or installed and later
        // removed it); either way the offer is on record.
        record_offer(root.path(), &members, &selected(&[]), None);
        assert_eq!(plan_names(members, root.path()), (vec![], vec![]));
    }

    #[test]
    fn a_failed_member_is_retried_and_an_errored_install_call_marks_every_selected_member() {
        let members = recommended_members(tempfile::tempdir().unwrap().path());
        let failed = Ok(SetInstallResult {
            installed: Vec::new(),
            failed: vec![("capsules".into(), "download failed".into())],
            skipped: Vec::new(),
        });
        let root = tempfile::tempdir().unwrap();
        record_offer(
            root.path(),
            &members,
            &selected(&["capsules"]),
            Some(&failed),
        );
        assert_eq!(plan_names(members.clone(), root.path()).0, vec!["capsules"]);

        // The whole install call erroring marks the selected members failed
        // in a fresh record, and a member that was not selected done.
        let fresh = tempfile::tempdir().unwrap();
        let mut both = members.clone();
        both.push(extra_member(&members));
        record_offer(
            fresh.path(),
            &both,
            &selected(&["capsules"]),
            Some(&Err(anyhow::anyhow!("catalog unreachable"))),
        );
        let record = crate::setup::offered_plugins::read_offered(fresh.path()).unwrap();
        assert_eq!(
            record["capsules"],
            crate::setup::offered_plugins::Standing::Failed
        );
        assert_eq!(
            record["later"],
            crate::setup::offered_plugins::Standing::Done
        );
    }

    #[test]
    fn a_member_that_joins_or_gains_a_build_later_is_announced_once_not_installed() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        record_offer(
            root.path(),
            &members,
            &selected(&["capsules"]),
            Some(&landed()),
        );
        let mut later = members.clone();
        later.push(extra_member(&members));
        assert_eq!(
            plan_names(later.clone(), root.path()),
            (vec![], vec!["later".to_string()])
        );
        // The announcement is recorded, so it is made once.
        let announced = vec![extra_member(&members)];
        record_unseen_offer(root.path(), &announced);
        assert_eq!(plan_names(later, root.path()), (vec![], vec![]));
    }

    #[test]
    fn a_rerun_with_nothing_to_install_or_announce_writes_nothing() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        record_offer(
            root.path(),
            &members,
            &selected(&["capsules"]),
            Some(&Ok(SetInstallResult {
                installed: Vec::new(),
                failed: vec![("capsules".into(), "download failed".into())],
                skipped: Vec::new(),
            })),
        );
        // A run that offers nothing must not turn another process's `failed`
        // into `done`: an empty offer is a no-op.
        record_offer(root.path(), &[], &selected(&[]), None);
        assert_eq!(plan_names(members, root.path()).0, vec!["capsules"]);
    }

    #[test]
    fn an_explicit_install_is_recorded_so_unattended_setup_does_not_put_a_removed_plugin_back() {
        let root = tempfile::tempdir().unwrap();
        let options = options_in(root.path());
        // `--plugin-set recommended` or `plugins sets install recommended`.
        record_explicit_install(&catalog(), "recommended", &options, &landed());
        // The operator removes `capsules`; `setup --yes` finds it on record.
        let members = recommended_members(root.path());
        assert_eq!(plan_names(members, root.path()), (vec![], vec![]));
    }

    #[test]
    fn an_explicit_install_that_failed_is_retried_and_one_retried_by_hand_is_done() {
        let root = tempfile::tempdir().unwrap();
        let options = options_in(root.path());
        let failed = Ok(SetInstallResult {
            installed: Vec::new(),
            failed: vec![("capsules".into(), "download failed".into())],
            skipped: Vec::new(),
        });
        record_explicit_install(&catalog(), "recommended", &options, &failed);
        let members = recommended_members(root.path());
        assert_eq!(plan_names(members.clone(), root.path()).0, vec!["capsules"]);
        // The printed retry command succeeds; the plugin is later removed.
        record_explicit_install(&catalog(), "recommended", &options, &landed());
        assert_eq!(plan_names(members, root.path()), (vec![], vec![]));
    }

    #[test]
    fn a_terminal_without_a_picker_uses_the_same_scope_as_unattended_after_a_removal() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        let mut out = Vec::new();
        let first = auto_scope(
            members.clone(),
            "recommended",
            root.path(),
            AutoNote::NoPicker,
            &mut out,
        )
        .unwrap_or_else(|_| panic!("a fresh store installs"));
        assert_eq!(first.selected, selected(&["capsules"]));
        assert!(String::from_utf8(out).unwrap().contains("No picker"));
        record_offer(root.path(), &members, &first.selected, Some(&landed()));
        // The operator removes `capsules`; the re-run installs nothing and
        // prints no install line.
        let mut out = Vec::new();
        let rerun = auto_scope(
            members,
            "recommended",
            root.path(),
            AutoNote::NoPicker,
            &mut out,
        );
        assert!(matches!(rerun, Err(OptionalPluginResult::Skipped)));
        assert!(!String::from_utf8(out).unwrap().contains("No picker"));
    }

    #[test]
    fn an_unreadable_record_is_incomplete_for_auto_scope_and_is_not_written() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("offered-plugins.json");
        std::fs::write(&file, b"{ not json").unwrap();
        let members = recommended_members(root.path());
        let rerun = auto_scope(
            members,
            "recommended",
            root.path(),
            AutoNote::NoPicker,
            &mut Vec::new(),
        );
        assert!(matches!(rerun, Err(OptionalPluginResult::Incomplete(0))));
        assert_eq!(std::fs::read(&file).unwrap(), b"{ not json");
    }

    #[test]
    fn an_explicit_install_call_that_errors_leaves_done_alone_and_marks_unseen_members_failed() {
        let root = tempfile::tempdir().unwrap();
        let options = options_in(root.path());
        record_explicit_install(&catalog(), "recommended", &options, &landed());
        let members = recommended_members(root.path());
        let broken = || Err(anyhow::anyhow!("install metadata unreadable"));
        // A whole-call failure says nothing about what is on record.
        record_explicit_install(&catalog(), "recommended", &options, &broken());
        assert_eq!(plan_names(members.clone(), root.path()), (vec![], vec![]));
        // On a store that has seen nothing the members are retried.
        let fresh = tempfile::tempdir().unwrap();
        record_explicit_install(
            &catalog(),
            "recommended",
            &options_in(fresh.path()),
            &broken(),
        );
        assert_eq!(plan_names(members, fresh.path()).0, vec!["capsules"]);
    }

    #[test]
    fn esc_keeps_a_failed_member_failed_and_still_counts_as_the_offer_on_a_fresh_machine() {
        let members = recommended_members(tempfile::tempdir().unwrap().path());
        // A fresh machine: Esc is the offer, so `setup --yes` installs nothing.
        let fresh = tempfile::tempdir().unwrap();
        record_unseen_offer(fresh.path(), &members);
        assert_eq!(plan_names(members.clone(), fresh.path()), (vec![], vec![]));
        // An install failed earlier: Esc leaves it failed, so it is retried.
        let failed = tempfile::tempdir().unwrap();
        let broken = Ok(SetInstallResult {
            installed: Vec::new(),
            failed: vec![("capsules".into(), "download failed".into())],
            skipped: Vec::new(),
        });
        record_offer(
            failed.path(),
            &members,
            &selected(&["capsules"]),
            Some(&broken),
        );
        record_unseen_offer(failed.path(), &members);
        assert_eq!(plan_names(members, failed.path()).0, vec!["capsules"]);
    }

    #[test]
    fn a_failed_member_installed_by_hand_and_then_removed_stays_removed() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        let broken = Ok(SetInstallResult {
            installed: Vec::new(),
            failed: vec![("capsules".into(), "download failed".into())],
            skipped: Vec::new(),
        });
        record_offer(
            root.path(),
            &members,
            &selected(&["capsules"]),
            Some(&broken),
        );
        // `plugins install capsules` lands; the operator deletes it later.
        crate::setup::offered_plugins::mark_installed(root.path(), "capsules").unwrap();
        assert_eq!(plan_names(members.clone(), root.path()), (vec![], vec![]));
        // A plugin nobody installed since is still retried.
        let untouched = tempfile::tempdir().unwrap();
        record_offer(
            untouched.path(),
            &members,
            &selected(&["capsules"]),
            Some(&broken),
        );
        crate::setup::offered_plugins::mark_installed(untouched.path(), "other").unwrap();
        assert_eq!(plan_names(members, untouched.path()).0, vec!["capsules"]);
    }

    #[test]
    fn an_attended_install_that_errors_as_a_whole_keeps_done_and_honors_unchecked() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        let mut both = members.clone();
        both.push(extra_member(&members));
        // capsules installed earlier and recorded done; `later` is new.
        record_offer(
            root.path(),
            &members,
            &selected(&["capsules"]),
            Some(&landed()),
        );
        // The operator keeps capsules checked and unchecks `later`, then the
        // whole install call errors while planning.
        let broken = Err(anyhow::anyhow!("install metadata unreadable"));
        record_offer(root.path(), &both, &selected(&["capsules"]), Some(&broken));
        // capsules stays done (a later removal stays removed); later is declined.
        let record = crate::setup::offered_plugins::read_offered(root.path()).unwrap();
        assert_eq!(
            record["capsules"],
            crate::setup::offered_plugins::Standing::Done
        );
        assert_eq!(
            record["later"],
            crate::setup::offered_plugins::Standing::Done
        );
        assert_eq!(plan_names(both, root.path()), (vec![], vec![]));
    }

    #[test]
    fn an_announcement_never_overwrites_a_standing_another_process_recorded_since_the_plan() {
        let root = tempfile::tempdir().unwrap();
        let members = recommended_members(root.path());
        let later = vec![extra_member(&members)];
        record_offer(
            root.path(),
            &members,
            &selected(&["capsules"]),
            Some(&landed()),
        );
        // This run planned to announce `later`; before it writes, another
        // process installs it by hand, fails, and records `failed`.
        let broken = Ok(SetInstallResult {
            installed: Vec::new(),
            failed: vec![("later".into(), "download failed".into())],
            skipped: Vec::new(),
        });
        record_offer(root.path(), &later, &selected(&["later"]), Some(&broken));
        record_unseen_offer(root.path(), &later);
        let mut with_later = members.clone();
        with_later.push(extra_member(&members));
        assert_eq!(plan_names(with_later, root.path()).0, vec!["later"]);
    }

    #[test]
    fn an_unreadable_record_stops_the_unattended_install() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("offered-plugins.json"), b"{ not json").unwrap();
        let members = recommended_members(root.path());
        assert!(unattended_members(members, "recommended", root.path()).is_none());
    }
}
