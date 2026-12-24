use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Result;

use mesh_llm_host_runtime::command_support::config::{ensure_explicit_config_exists, load_config};
use mesh_llm_host_runtime::command_support::discovery::{self, nostr};
use mesh_llm_system::backend;

pub(crate) struct DiscoverOptions {
    pub(crate) name: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) min_vram_gb: Option<f64>,
    pub(crate) region: Option<String>,
    pub(crate) auto_join: bool,
    pub(crate) relays: Vec<String>,
    pub(crate) config_path: Option<std::path::PathBuf>,
    pub(crate) discovery_mode: mesh_llm_cli::MeshDiscoveryMode,
    pub(crate) supplied_join_tokens: Vec<String>,
}

impl DiscoverOptions {
    fn filter(&self) -> nostr::MeshFilter {
        nostr::MeshFilter {
            name: self.name.clone(),
            model: self.model.clone(),
            min_vram_gb: self.min_vram_gb,
            region: self.region.clone(),
        }
    }
}

pub(crate) async fn run_discover(options: DiscoverOptions) -> Result<()> {
    let filter = options.filter();

    match options.discovery_mode {
        mesh_llm_cli::MeshDiscoveryMode::Nostr => {
            let relays = discover_relays(options.relays, options.config_path.as_deref())?;
            run_nostr_discover(filter, options.auto_join, relays).await
        }
        mesh_llm_cli::MeshDiscoveryMode::Mdns => {
            run_lan_discover(filter, options.auto_join, options.supplied_join_tokens).await
        }
    }
}

/// The Nostr relays to search. `--relay` wins without reading the config.
/// A missing default config falls back to the built-in relays, but a config
/// named with `--config` or `MESH_LLM_CONFIG` that does not exist is an
/// error: discovery would otherwise search the built-in relays when the file
/// name has a typo.
fn discover_relays(
    cli_relays: Vec<String>,
    config_path: Option<&std::path::Path>,
) -> Result<Vec<String>> {
    discovery::discover_relays(cli_relays, || {
        ensure_explicit_config_exists(config_path)?;
        load_config(config_path)
    })
}

/// Runs the Nostr discovery flow: lists matching meshes and joins when a
/// name filter or `--auto` asks for one.
async fn run_nostr_discover(
    filter: nostr::MeshFilter,
    auto_join: bool,
    relays: Vec<String>,
) -> Result<()> {
    let mut err = mesh_llm_events::console_err();
    writeln!(err, "🔍 Searching Nostr relays for mesh-llm meshes...")?;
    let (meshes, health) = nostr::discover_with_health(&relays, &filter, None).await?;
    if health.relays_answered < health.relays_queried {
        // "No meshes found" reads very differently when the round never
        // heard from most relays; say which state it was.
        writeln!(
            err,
            "ℹ️  {} of {} Nostr relay(s) answered",
            health.relays_answered, health.relays_queried
        )?;
    }

    if !health.any_relay_answered() {
        // A round where no relay spoke is not an observation about the
        // mesh plane — it is an observation about reachability. Report
        // it as a failure so scripts can tell a genuine "no meshes"
        // (some relay answered) from an unreachable discovery plane.
        anyhow::bail!(
            "no Nostr relay answered (0 of {}); check network or relay URLs",
            health.relays_queried
        );
    }

    if meshes.is_empty() && !health.any_query_completed() {
        // Interrupted or limit-truncated results cannot prove absence.
        anyhow::bail!(
            "Nostr search incomplete: no relay completed an untruncated query ({} of {} answered); try again",
            health.relays_answered,
            health.relays_queried
        );
    }

    let mut err = mesh_llm_events::console_err();
    if meshes.is_empty() {
        writeln!(err, "No meshes found.")?;
        if filter.name.is_some()
            || filter.model.is_some()
            || filter.min_vram_gb.is_some()
            || filter.region.is_some()
        {
            writeln!(err, "Try broader filters or check relays.")?;
        }
        return Ok(());
    }

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let last_mesh_id = discovery::load_last_mesh_id();
    let listings: Vec<&nostr::DiscoveredMesh> = meshes.iter().collect();
    let ranked = nostr::rank_meshes(&listings, last_mesh_id.as_deref());
    writeln!(err, "Found {} mesh(es):\n", ranked.len())?;
    for (i, ranked_mesh) in ranked.iter().enumerate() {
        let mesh = &ranked_mesh.listings[0];
        let age = now.saturating_sub(mesh.published_at);
        let freshness = if age < 120 {
            "fresh"
        } else if age < 300 {
            "ok"
        } else {
            "stale"
        };
        let capacity = if mesh.listing.max_clients > 0 {
            format!(
                "{}/{} clients",
                mesh.listing.client_count, mesh.listing.max_clients
            )
        } else {
            format!("{} clients", mesh.listing.client_count)
        };
        let publishers = match ranked_mesh.listings.len() {
            1 => String::new(),
            n => format!(", {n} publishers"),
        };
        writeln!(
            err,
            "  [{}] {} (score: {}, {}, {}{})",
            i + 1,
            mesh,
            ranked_mesh.score,
            freshness,
            capacity,
            publishers
        )?;
        let token = &mesh.listing.invite_token;
        let display_token = if token.len() > 40 {
            format!("{}...{}", &token[..20], &token[token.len() - 12..])
        } else {
            token.clone()
        };
        if !mesh.listing.on_disk.is_empty() {
            writeln!(err, "      on disk: {}", mesh.listing.on_disk.join(", "))?;
        }
        writeln!(err, "      token: {}", display_token)?;
        writeln!(err)?;
    }

    if auto_join {
        let best = ranked
            .iter()
            .find_map(nostr::RankedMesh::available_publisher)
            .ok_or_else(|| {
                anyhow::anyhow!("all discovered publishers are at capacity; try again later")
            })?;
        writeln!(err, "Auto-joining best match: {}", best)?;
        writeln!(err, "\nRun:")?;
        writeln!(err, "  mesh-llm serve --join {}", best.listing.invite_token)?;
        let mut out = mesh_llm_events::machine_out();
        writeln!(out, "{}", best.listing.invite_token)?;
    } else {
        writeln!(err, "To join a mesh:")?;
        writeln!(err, "  mesh-llm serve --join <token>")?;
        writeln!(
            err,
            "  mesh-llm serve --discover=<name>  # join by mesh name"
        )?;
        writeln!(
            err,
            "  mesh-llm client --discover=<name> # join as client by mesh name"
        )?;
    }

    Ok(())
}

/// Runs the LAN (mDNS) discovery flow: lists local meshes and joins when a
/// name filter, a supplied token, or `--auto` asks for one.
async fn run_lan_discover(
    filter: nostr::MeshFilter,
    auto_join: bool,
    supplied_join_tokens: Vec<String>,
) -> Result<()> {
    let supplied_join_token = supplied_join_tokens.first().map(String::as_str);
    let mut err = mesh_llm_events::console_err();
    writeln!(
        err,
        "Searching local LAN for mesh-llm meshes via {}...",
        discovery::LAN_SERVICE_TYPE
    )?;
    let meshes = discovery::discover_lan(
        &filter,
        supplied_join_token,
        std::time::Duration::from_secs(5),
    )
    .await?;

    let mut err = mesh_llm_events::console_err();
    if meshes.is_empty() {
        writeln!(err, "No LAN meshes found.")?;
        if supplied_join_token.is_none() {
            writeln!(
                err,
                "mDNS advertisements do not include reusable invite tokens."
            )?;
            writeln!(
                err,
                "Pass --join <token> to verify a LAN advertisement by token fingerprint."
            )?;
        }
        return Ok(());
    }

    writeln!(err, "Found {} LAN mesh(es):\n", meshes.len())?;
    for (i, mesh) in meshes.iter().enumerate() {
        let vram_gb = mesh.listing.total_vram_bytes as f64 / 1e9;
        let models = if mesh.listing.serving.is_empty() {
            "(no models loaded)".to_string()
        } else {
            mesh.listing.serving.join(", ")
        };
        let join_state = if mesh.joinable_with_supplied_token {
            "token fingerprint matched"
        } else {
            "requires supplied token"
        };
        writeln!(
            err,
            "  [{}] {}  {} node(s), {:.0}GB capacity  serving: {}",
            i + 1,
            mesh.listing.name.as_deref().unwrap_or("(unnamed)"),
            mesh.listing.node_count,
            vram_gb,
            models
        )?;
        writeln!(
            err,
            "      instance: {}  host: {}:{}  {}",
            mesh.instance_name, mesh.host, mesh.port, join_state
        )?;
        if let Some(version) = &mesh.published_version {
            writeln!(err, "      version: {version}")?;
        }
        if !mesh.listing.on_disk.is_empty() {
            writeln!(err, "      on disk: {}", mesh.listing.on_disk.join(", "))?;
        }
        writeln!(err)?;
    }

    if auto_join {
        if let Some(token) = meshes.iter().find_map(|mesh| mesh.join_token()) {
            let mut out = mesh_llm_events::machine_out();
            writeln!(out, "{token}")?;
        } else {
            writeln!(err, "No LAN mesh matched the supplied token fingerprint.")?;
            writeln!(
                err,
                "mDNS intentionally does not advertise raw invite tokens."
            )?;
        }
    } else {
        writeln!(err, "To join a LAN mesh:")?;
        writeln!(err, "  mesh-llm serve --join <token>")?;
        writeln!(
            err,
            "  mesh-llm serve --join <token> discover --mesh-discovery-mode mdns --auto"
        )?;
    }

    Ok(())
}

/// Stop all mesh-llm instances tracked in the runtime root.
pub(crate) fn run_stop() -> Result<()> {
    let mut err = mesh_llm_events::console_err();
    run_stop_with_root(
        discovery::runtime_root(),
        mesh_llm_commands::uninstall::end_background_service_for_root,
        &mut err,
    )
}

/// `end_service` is the Windows background service step, given the root
/// `stop` targets.
fn run_stop_with_root(
    root: Result<PathBuf>,
    end_service: impl FnOnce(&Path) -> mesh_llm_commands::uninstall::BackgroundServiceStop,
    err: &mut impl Write,
) -> Result<()> {
    const CLIENT_COVERAGE_NOTE: &str =
        "Note: mesh-llm client processes are not covered by this command and keep running.";
    let root = match root {
        Ok(root) => root,
        Err(_) => {
            writeln!(err, "Nothing running.")?;
            writeln!(err, "{CLIENT_COVERAGE_NOTE}")?;
            return Ok(());
        }
    };

    let mut tally = StopTally::default();
    // First, so the service host cannot restart the node stopped below. Only
    // when its node uses this runtime root (see `end_background_service_for_root`).
    writeln_some(err, tally.record_service(end_service(&root)))?;
    let targets = discovery::collect_runtime_stop_targets(&root)?;
    for target in targets {
        let outcome = backend::terminate_process_blocking(
            target.pid,
            &target.expected_comm,
            target.expected_start_time,
        );
        writeln_some(err, tally.record(target.pid, &target.label, outcome))?;
    }
    let (lines, stopped) = tally.finish();
    let written = lines.iter().try_for_each(|line| writeln!(err, "{line}"));
    // A process that would not stop is the failure to report, even when the
    // summary could not be written.
    stopped?;
    written?;
    // A plain client never registers a runtime instance, so this command
    // cannot see it; say so in the closing output, since a bare
    // "Nothing running." would be false while a client still serves
    // (issue #2352, papercut 1).
    writeln!(err, "{CLIENT_COVERAGE_NOTE}")?;
    Ok(())
}

fn writeln_some(err: &mut impl Write, line: Option<String>) -> std::io::Result<()> {
    match line {
        Some(line) => writeln!(err, "{line}"),
        None => Ok(()),
    }
}

/// What `mesh-llm stop` says about each owner, counted for the closing lines.
#[derive(Default)]
struct StopTally {
    stopped: u32,
    failed: u32,
    /// Records of nodes that were not running when checked, said once at the
    /// end (stale before the command, or a service child the service's stop
    /// ended first):
    /// a machine that ran many nodes keeps one per run, and a line for each
    /// buried the one that mattered.
    already_stopped: u32,
}

impl StopTally {
    fn record(
        &mut self,
        pid: u32,
        label: &str,
        outcome: backend::TerminationOutcome,
    ) -> Option<String> {
        Some(match outcome {
            backend::TerminationOutcome::Graceful => {
                self.stopped += 1;
                format!("  Terminated owner pid={pid} gracefully ({label})")
            }
            backend::TerminationOutcome::Killed => {
                self.stopped += 1;
                format!("  Force-killed owner pid={pid} ({label})")
            }
            backend::TerminationOutcome::NotRunning => {
                self.already_stopped += 1;
                return None;
            }
            // A stale record whose id another process now holds: nothing of
            // ours runs there, but say so, since a node whose start time
            // drifted past the tolerance would otherwise vanish silently.
            backend::TerminationOutcome::NotOurs => {
                format!("  pid={pid} now belongs to another process, left alone ({label})")
            }
            backend::TerminationOutcome::Failed => {
                self.failed += 1;
                format!("  Could not stop owner pid={pid} ({label})")
            }
        })
    }

    /// The line for the Windows background service, when there was one.
    fn record_service(
        &mut self,
        stop: mesh_llm_commands::uninstall::BackgroundServiceStop,
    ) -> Option<String> {
        use mesh_llm_commands::uninstall::BackgroundServiceStop;
        match stop {
            BackgroundServiceStop::NotRunning => None,
            BackgroundServiceStop::LeftRunning(service_root) => Some(format!(
                "  Left the background service running: its node uses the runtime root {}; end it \
                 with `schtasks -End -TN mesh-llm`",
                service_root.display()
            )),
            BackgroundServiceStop::Ended => {
                self.stopped += 1;
                Some(
                    "  Ended the background service (scheduled task mesh-llm); it starts again \
                     at your next logon"
                        .to_string(),
                )
            }
            BackgroundServiceStop::StillRunning(warnings) => {
                self.failed += 1;
                let detail = if warnings.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", warnings.join("; "))
                };
                Some(format!(
                    "  Could not end the background service{detail}; end it with \
                     `schtasks -End -TN mesh-llm`"
                ))
            }
        }
    }

    /// The closing lines, and an error while an owner that would not stop is
    /// still running. The count of records left by stopped nodes is printed
    /// either way; "Nothing running." only when nothing failed, since it would
    /// be false then.
    fn finish(self) -> (Vec<String>, Result<()>) {
        let mut lines = Vec::new();
        match self.already_stopped {
            0 => {}
            1 => lines.push("  1 record of a node that was not running when checked".to_string()),
            count => lines.push(format!(
                "  {count} records of nodes that were not running when checked"
            )),
        }
        if self.failed > 0 {
            let error =
                anyhow::anyhow!("{} mesh-llm process(es) could not be stopped", self.failed);
            return (lines, Err(error));
        }
        if self.stopped == 0 {
            lines.push("Nothing running.".to_string());
        }
        (lines, Ok(()))
    }
}

#[cfg(test)]
mod stop_tests {
    use super::*;
    use backend::TerminationOutcome;

    /// The closing lines of a stop where every owner stopped.
    fn finished(tally: StopTally) -> Vec<String> {
        let (lines, stopped) = tally.finish();
        stopped.expect("exit 0");
        lines
    }

    #[test]
    fn unavailable_runtime_root_has_the_same_coverage_as_an_empty_root() {
        let root = tempfile::tempdir().unwrap();
        let mut empty = Vec::new();
        run_stop_with_root(
            Ok(root.path().to_owned()),
            |_| mesh_llm_commands::uninstall::BackgroundServiceStop::NotRunning,
            &mut empty,
        )
        .unwrap();
        let mut unavailable = Vec::new();

        run_stop_with_root(
            Err(anyhow::anyhow!("no runtime root")),
            |_| panic!("no root, no service step"),
            &mut unavailable,
        )
        .unwrap();

        assert_eq!(unavailable, empty);
    }

    #[test]
    fn a_service_left_running_for_another_root_is_said_and_not_counted() {
        let root = tempfile::tempdir().unwrap();
        let service_root = tempfile::tempdir().unwrap();
        let mut out = Vec::new();

        run_stop_with_root(
            Ok(root.path().to_owned()),
            |asked| {
                assert_eq!(asked, root.path());
                mesh_llm_commands::uninstall::BackgroundServiceStop::LeftRunning(
                    service_root.path().to_owned(),
                )
            },
            &mut out,
        )
        .unwrap();

        let out = String::from_utf8(out).unwrap();
        assert!(
            out.contains(&format!(
                "its node uses the runtime root {}; end it with `schtasks -End -TN mesh-llm`",
                service_root.path().display()
            )),
            "{out}"
        );
        assert!(out.contains("Nothing running."), "{out}");
    }

    #[test]
    fn an_owner_that_would_not_stop_is_reported_and_fails_the_command() {
        let mut tally = StopTally::default();

        assert_eq!(
            tally
                .record(7, "mesh-llm", TerminationOutcome::Failed)
                .as_deref(),
            Some("  Could not stop owner pid=7 (mesh-llm)")
        );
        assert_eq!(
            tally
                .record(8, "mesh-llm", TerminationOutcome::Killed)
                .as_deref(),
            Some("  Force-killed owner pid=8 (mesh-llm)")
        );
        tally.record(9, "mesh-llm", TerminationOutcome::NotRunning);
        let (lines, stopped) = tally.finish();
        let error = stopped.expect_err("an owner is still running");
        assert_eq!(
            error.to_string(),
            "1 mesh-llm process(es) could not be stopped"
        );
        // The records of stopped nodes are still counted, but nothing claims
        // that nothing runs.
        assert_eq!(
            lines,
            ["  1 record of a node that was not running when checked"]
        );
    }

    #[test]
    fn a_record_naming_another_process_is_reported_and_nothing_runs() {
        let mut tally = StopTally::default();

        assert_eq!(
            tally
                .record(7, "mesh-llm", TerminationOutcome::NotOurs)
                .as_deref(),
            Some("  pid=7 now belongs to another process, left alone (mesh-llm)")
        );
        assert_eq!(finished(tally), ["Nothing running."]);
    }

    #[test]
    fn stopped_owners_replace_the_nothing_running_line() {
        let mut tally = StopTally::default();

        tally.record(7, "mesh-llm", TerminationOutcome::Graceful);

        assert!(finished(tally).is_empty());
        assert_eq!(finished(StopTally::default()), ["Nothing running."]);
    }

    #[test]
    fn records_of_already_stopped_nodes_are_counted_in_one_line() {
        let mut tally = StopTally::default();
        for pid in [7, 8, 9] {
            assert_eq!(
                tally.record(pid, "mesh-llm", TerminationOutcome::NotRunning),
                None
            );
        }
        assert_eq!(
            finished(tally),
            [
                "  3 records of nodes that were not running when checked",
                "Nothing running."
            ]
        );

        let mut tally = StopTally::default();
        tally.record(7, "mesh-llm", TerminationOutcome::NotRunning);
        tally.record(8, "mesh-llm", TerminationOutcome::Graceful);
        assert_eq!(
            finished(tally),
            ["  1 record of a node that was not running when checked"]
        );
    }

    #[test]
    fn the_background_service_counts_like_an_owner() {
        use mesh_llm_commands::uninstall::BackgroundServiceStop;

        let mut tally = StopTally::default();
        assert_eq!(
            tally.record_service(BackgroundServiceStop::NotRunning),
            None
        );
        assert_eq!(finished(tally), ["Nothing running."]);

        let mut tally = StopTally::default();
        let ended = tally
            .record_service(BackgroundServiceStop::Ended)
            .expect("an ended service is reported");
        assert!(ended.contains("Ended the background service"));
        assert!(finished(tally).is_empty());

        let mut tally = StopTally::default();
        let still = tally
            .record_service(BackgroundServiceStop::StillRunning(vec![
                "access denied".to_string(),
            ]))
            .expect("a service still running is reported");
        assert!(still.contains("(access denied)"));
        assert!(still.contains("schtasks -End -TN mesh-llm"));
        tally.finish().1.expect_err("the service is still running");
    }
}

#[cfg(test)]
mod relay_tests {
    use super::*;

    #[test]
    fn a_missing_explicit_config_is_an_error_unless_relays_are_named() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("privat.toml");

        let error = discover_relays(Vec::new(), Some(&missing)).unwrap_err();
        let chain = format!("{error:#}");
        assert!(chain.contains("does not exist"), "{chain}");
        assert!(chain.contains("privat.toml"), "{chain}");

        let named = vec!["wss://named.example".to_string()];
        assert_eq!(
            discover_relays(named.clone(), Some(&missing)).unwrap(),
            named
        );
    }

    #[test]
    fn a_missing_mesh_llm_config_file_is_an_error() {
        let missing = std::env::temp_dir().join("mesh-llm-3306-no-such-discover-config.toml");
        if !mesh_llm_config::env_override_in_child_for_test(
            concat!(
                module_path!(),
                "::a_missing_mesh_llm_config_file_is_an_error"
            ),
            "MESH_LLM_CONFIG",
            &missing.to_string_lossy(),
        ) {
            return;
        }
        let error = discover_relays(Vec::new(), None).unwrap_err();
        let chain = format!("{error:#}");
        assert!(
            chain.contains("no-such-discover-config.toml (from MESH_LLM_CONFIG) does not exist"),
            "{chain}"
        );
    }

    #[test]
    fn an_existing_explicit_config_supplies_its_relays() {
        let directory = tempfile::tempdir().unwrap();
        let config = directory.path().join("private.toml");
        std::fs::write(
            &config,
            "[network]\nnostr_relays = ['wss://private.example']\n",
        )
        .unwrap();
        assert_eq!(
            discover_relays(Vec::new(), Some(&config)).unwrap(),
            ["wss://private.example"]
        );
    }
}
