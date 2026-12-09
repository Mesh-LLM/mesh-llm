//! The plugins `mesh-llm setup` installs by default, and the setup step that
//! installs them.
//!
//! The list is compiled in, together with the GitHub repository each plugin is
//! trusted to come from. The plugin catalog supplies only the pinned version
//! and checksums, so write access to the catalog never decides which code a
//! fresh setup installs: a catalog entry that points a default plugin at
//! another repository is refused.

use std::time::Duration;

use anyhow::Result;
use mesh_llm_plugin_manager::{
    PluginCatalog, PluginInstallOptions, PluginProgressReporter, PluginStore,
    install::{OfferedMeanwhile, install_catalog_entry_unless_offered},
    offered::{read_offered, record_offered},
};
use reqwest::Client;

/// A plugin setup installs unless the operator opts out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefaultPlugin {
    pub name: &'static str,
    /// The only repository the plugin is installed from.
    pub github_url: &'static str,
}

/// Plugins offered once per plugin store: setup never puts one back that the
/// operator removed, and a plugin a later release adds to this list is offered
/// once on the next setup.
pub const DEFAULT_PLUGINS: &[DefaultPlugin] = &[DefaultPlugin {
    name: "capsules",
    github_url: "https://github.com/Mesh-LLM/capsules",
}];

/// Bound on reading the catalog: setup must not hang on a catalog host that
/// accepts a connection and never answers.
const CATALOG_TIMEOUT: Duration = Duration::from_secs(30);
/// Bound on the whole default install in setup (release lookups and
/// downloads for every plugin).
const SETUP_INSTALL_TIMEOUT: Duration = Duration::from_secs(600);

/// What setup's plugin step ended with. Setup never fails on it.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum SetupPluginsOutcome {
    #[default]
    NotRequested,
    /// Setup already offered every default plugin in this plugin store, so
    /// nothing is attempted, reinstalled or warned about.
    AlreadyOffered,
    /// The catalog was read. Plugins may have been installed, left as they
    /// were (already installed), found unavailable on this platform, or failed.
    /// `record_error` says why the offer record could not be written; the
    /// next setup then offers them again.
    Finished {
        installed: Vec<String>,
        unavailable: Vec<(String, String)>,
        failed: Vec<(String, String)>,
        record_error: Option<String>,
    },
    /// The catalog could not be read or the install did not finish; nothing
    /// further was attempted.
    Unavailable(String),
}

/// The default plugins setup has not offered in this plugin store yet.
pub fn pending_default_plugins(store_root: &std::path::Path) -> Result<Vec<DefaultPlugin>> {
    pending_among(DEFAULT_PLUGINS, store_root)
}

fn pending_among(
    plugins: &[DefaultPlugin],
    store_root: &std::path::Path,
) -> Result<Vec<DefaultPlugin>> {
    let offered = read_offered(store_root)?;
    Ok(plugins
        .iter()
        .filter(|plugin| !offered.iter().any(|name| name == plugin.name))
        .copied()
        .collect())
}

/// Setup's plugin step for `pending`. Every failure (offline, a slow catalog
/// host, a failing plugin) becomes an outcome the caller reports with a retry
/// command: an optional plugin never fails setup.
///
/// `config_file` is the config the node reads when that is not the invoking
/// shell's (the service's, when setup installs the service).
pub async fn install_default_plugins(
    pending: &[DefaultPlugin],
    options: &PluginInstallOptions,
    config_file: Option<&std::path::Path>,
    progress: &mut impl PluginProgressReporter,
) -> SetupPluginsOutcome {
    install_pending(
        pending,
        options,
        config_file,
        progress,
        CATALOG_TIMEOUT,
        SETUP_INSTALL_TIMEOUT,
    )
    .await
}

async fn read_catalog(options: &PluginInstallOptions, timeout: Duration) -> Result<PluginCatalog> {
    let builder = Client::builder().timeout(timeout);
    // Tests serve the catalog on loopback; a proxy the build environment
    // sets must not take those requests. Real catalog reads keep the proxy.
    #[cfg(test)]
    let builder = builder.no_proxy();
    PluginCatalog::fetch(&builder.build()?, &options.catalog_url).await
}

/// The same repository, ignoring case, a trailing slash and a `.git` suffix.
fn same_repository(left: &str, right: &str) -> bool {
    let normalize = |url: &str| {
        url.trim_end_matches('/')
            .trim_end_matches(".git")
            .to_ascii_lowercase()
    };
    normalize(left) == normalize(right)
}

/// Failure reasons that begin with these are not fixed by running
/// `mesh-llm plugins install`: the first is a catalog entry setup refused, which
/// an explicit install would trust, and the second is a plugin that is already
/// installed but needs the operator to finish.
const REFUSED_REASON: &str = "the plugin catalog points it at";
const FINISH_BY_HAND_REASON: &str = "installed";

/// Whether retrying the install of a plugin that failed with `reason` helps.
pub fn retry_helps(reason: &str) -> bool {
    !reason.starts_with(REFUSED_REASON) && !reason.starts_with(FINISH_BY_HAND_REASON)
}

/// What happened to each plugin of one setup run.
#[derive(Default)]
struct Attempt {
    installed: Vec<String>,
    unavailable: Vec<(String, String)>,
    failed: Vec<(String, String)>,
    /// Plugins to record as offered although nothing committed them here:
    /// already installed, or with no release for this platform.
    to_record: Vec<String>,
}

async fn attempt_plugin(
    plugin: &DefaultPlugin,
    catalog: &PluginCatalog,
    options: &PluginInstallOptions,
    config_file: Option<&std::path::Path>,
    progress: &mut impl PluginProgressReporter,
    attempt: &mut Attempt,
) {
    let name = plugin.name.to_string();
    match PluginStore::new(&options.store_root).load_optional(plugin.name) {
        Ok(Some(_)) => return attempt.to_record.push(name),
        Ok(None) => {}
        Err(error) => {
            let reason = format!("cannot read its installed record: {error:#}");
            return attempt.failed.push((name, reason));
        }
    }
    let Some(entry) = catalog.find_exact(plugin.name) else {
        return attempt
            .failed
            .push((name, "not in the plugin catalog".to_string()));
    };
    if !same_repository(&entry.github_url, plugin.github_url) {
        let reason = format!(
            "{REFUSED_REASON} {}, not at {}; refusing the install; fix the catalog entry, then rerun setup",
            entry.github_url, plugin.github_url
        );
        return attempt.failed.push((name, reason));
    }
    // A pin that lists no checksum for this platform means no release for it
    // here. Any other catalog problem is a failure the next setup retries.
    if entry.version.is_some() && !entry.sha256.contains_key(options.target.triple()) {
        let reason = format!("no release for {}", options.target.triple());
        attempt.to_record.push(name.clone());
        return attempt.unavailable.push((name, reason));
    }
    let result = install_catalog_entry_unless_offered(entry, options, progress).await;
    // The package can land and the install still fail afterwards (the offer
    // record could not be written), so the witness setting follows the
    // package, not the result.
    let landed = match &result {
        Ok(outcome) => outcome.changed,
        Err(error) => {
            !error.is::<OfferedMeanwhile>()
                && matches!(
                    PluginStore::new(&options.store_root).load_optional(plugin.name),
                    Ok(Some(_))
                )
        }
    };
    if landed && let Some(reason) = keep_capsules_checkpoints_local(plugin, options, config_file) {
        return attempt.failed.push((name, reason));
    }
    match result {
        Ok(outcome) if outcome.changed => attempt.installed.push(name),
        // Installed meanwhile by someone else, or offered by another setup
        // run: theirs stands, and the commit recorded it.
        Ok(_) => {}
        Err(error) if error.is::<OfferedMeanwhile>() => {}
        Err(error) => attempt.failed.push((name, format!("{error:#}"))),
    }
}

/// Capsules releases before v0.1.26 send checkpoints to a hosted witness
/// unless told not to, so setup sets the witness off in the config the node
/// reads right after installing capsules, before any node can load it. When
/// that fails the plugin is left installed but disabled, and the reason says
/// how to finish. `None` when nothing is wrong.
fn keep_capsules_checkpoints_local(
    plugin: &DefaultPlugin,
    options: &PluginInstallOptions,
    config_file: Option<&std::path::Path>,
) -> Option<String> {
    if plugin.name != crate::capsules_witness::CAPSULES {
        return None;
    }
    let error = crate::capsules_witness::keep_checkpoints_local(config_file).err()?;
    let store = options.store_root.display();
    let disabled = PluginStore::new(&options.store_root)
        .set_enabled(plugin.name, false)
        .is_ok();
    let state = if disabled {
        "installed and disabled"
    } else {
        // Nothing more can be done from here; the operator must disable it.
        "installed but could not be disabled (run `mesh-llm plugins disable capsules` before starting a node)"
    };
    Some(format!(
        "{FINISH_BY_HAND_REASON}: {state} in the plugin store {store}, but its witness could not be set to off ({error:#}); set `witness = \"off\"` under `[plugin.settings]` for `capsules` in the config the node reads, then run `mesh-llm plugins enable capsules` with `MESH_LLM_PLUGIN_DIR` set to that store"
    ))
}

async fn install_pending(
    pending: &[DefaultPlugin],
    options: &PluginInstallOptions,
    config_file: Option<&std::path::Path>,
    progress: &mut impl PluginProgressReporter,
    catalog_timeout: Duration,
    install_timeout: Duration,
) -> SetupPluginsOutcome {
    let work = async {
        let catalog = match read_catalog(options, catalog_timeout).await {
            Ok(catalog) => catalog,
            Err(error) => return SetupPluginsOutcome::Unavailable(format!("{error:#}")),
        };
        let mut attempt = Attempt::default();
        for plugin in pending {
            attempt_plugin(
                plugin,
                &catalog,
                options,
                config_file,
                progress,
                &mut attempt,
            )
            .await;
        }
        let record_error = record_offered(&options.store_root, &attempt.to_record)
            .err()
            .map(|error| format!("{error:#}"));
        SetupPluginsOutcome::Finished {
            installed: attempt.installed,
            unavailable: attempt.unavailable,
            failed: attempt.failed,
            record_error,
        }
    };
    match tokio::time::timeout(install_timeout, work).await {
        Ok(outcome) => outcome,
        Err(_) => SetupPluginsOutcome::Unavailable(format!(
            "timed out after {}s; plugins that finished installing before then stay installed (`mesh-llm plugins list`)",
            install_timeout.as_secs()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        thread,
    };
    use tempfile::TempDir;

    const ALPHA: DefaultPlugin = DefaultPlugin {
        name: "alpha",
        github_url: "https://github.com/acme/alpha",
    };
    const DIGEST: &str = "abababababababababababababababababababababababababababababababab";

    fn options(catalog_url: String, root: &std::path::Path) -> PluginInstallOptions {
        PluginInstallOptions {
            store_root: root.to_path_buf(),
            install_root: root.join("installed"),
            catalog_url,
            target: mesh_llm_plugin_manager::PluginTarget::current().unwrap(),
        }
    }

    /// Answer each request from `routes`.
    fn serve(routes: &'static [(&'static str, &'static str)]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let mut header = String::new();
                while reader.read_line(&mut header).is_ok() && !header.trim().is_empty() {
                    header.clear();
                }
                let path = line.split_whitespace().nth(1).unwrap_or("/").to_string();
                let (status, body) = match routes.iter().find(|(route, _)| *route == path) {
                    Some((_, body)) => ("200 OK", *body),
                    None => ("404 Not Found", ""),
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        base
    }

    /// A catalog line for `alpha` at `github_url`, pinned with a checksum for
    /// `triple` only.
    fn catalog_line(github_url: &str, triple: &str) -> &'static str {
        Box::leak(
            format!(
                r#"{{"name":"alpha","description":"A","github_url":"{github_url}","author_email":"d@example.com","author_name":"Acme","version":"v1.0.0","sha256":{{"{triple}":"{DIGEST}"}}}}"#
            )
            .into_boxed_str(),
        )
    }

    /// A supported target triple other than this host's.
    fn another_triple() -> &'static str {
        let here = mesh_llm_plugin_manager::PluginTarget::current().unwrap();
        ["x86_64-unknown-linux-gnu", "aarch64-apple-darwin"]
            .into_iter()
            .find(|triple| *triple != here.triple())
            .unwrap()
    }

    async fn run(
        plugins: &[DefaultPlugin],
        options: &PluginInstallOptions,
        catalog_timeout: Duration,
    ) -> SetupPluginsOutcome {
        install_pending(
            plugins,
            options,
            None,
            &mut |_| {},
            catalog_timeout,
            SETUP_INSTALL_TIMEOUT,
        )
        .await
    }

    #[test]
    fn the_compiled_in_list_names_capsules_from_the_mesh_llm_repository() {
        assert_eq!(
            DEFAULT_PLUGINS,
            &[DefaultPlugin {
                name: "capsules",
                github_url: "https://github.com/Mesh-LLM/capsules"
            }]
        );
    }

    /// The catalog read's own deadline, not setup's outer one, ends a read
    /// from a host that accepts the connection and never answers.
    #[tokio::test]
    async fn a_stalled_catalog_host_ends_setup_s_plugin_step_with_an_outcome() {
        let temp = TempDir::new().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (accepted, connections) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let mut held = Vec::new();
            for stream in listener.incoming().flatten() {
                held.push(stream);
                let _ = accepted.send(());
            }
        });
        let started = std::time::Instant::now();
        let outcome = run(
            &[ALPHA],
            &options(format!("{base}/plugins.jsonl"), temp.path()),
            Duration::from_millis(200),
        )
        .await;
        let SetupPluginsOutcome::Unavailable(reason) = &outcome else {
            panic!("a stalled catalog is unavailable: {outcome:?}");
        };
        assert!(connections.try_recv().is_ok(), "the host accepted the read");
        assert!(
            !reason.starts_with("timed out after"),
            "the catalog deadline, not setup's, ended it: {reason}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "{:?}",
            started.elapsed()
        );
    }

    /// A catalog that could not be read leaves nothing recorded, so the next
    /// setup tries again.
    #[tokio::test]
    async fn an_unreadable_catalog_is_not_recorded_as_offered() {
        let temp = TempDir::new().unwrap();
        let dead = options("http://127.0.0.1:9/plugins.jsonl".to_string(), temp.path());
        let outcome = run(&[ALPHA], &dead, CATALOG_TIMEOUT).await;
        assert!(matches!(outcome, SetupPluginsOutcome::Unavailable(_)));
        assert!(read_offered(temp.path()).unwrap().is_empty());
        assert_eq!(pending_among(&[ALPHA], temp.path()).unwrap(), vec![ALPHA]);
    }

    /// No plugin sets file is involved: the catalog is only `plugins.jsonl`,
    /// and a plugin with no release for this platform is reported as such and
    /// offered once, so a later setup attempts nothing, not even a catalog read.
    #[tokio::test]
    async fn a_plugin_without_a_release_here_is_unavailable_and_offered_once() {
        let temp = TempDir::new().unwrap();
        let line = catalog_line(ALPHA.github_url, another_triple());
        let base = serve(Box::leak(Box::new([("/plugins.jsonl", line)])));
        let outcome = run(
            &[ALPHA],
            &options(format!("{base}/plugins.jsonl"), temp.path()),
            CATALOG_TIMEOUT,
        )
        .await;
        let SetupPluginsOutcome::Finished {
            installed,
            unavailable,
            failed,
            record_error,
        } = outcome
        else {
            panic!("expected Finished, got {outcome:?}");
        };
        assert!(installed.is_empty() && failed.is_empty() && record_error.is_none());
        assert_eq!(unavailable.len(), 1);
        assert_eq!(unavailable[0].0, "alpha");
        assert!(pending_among(&[ALPHA], temp.path()).unwrap().is_empty());
    }

    /// The catalog supplies versions and checksums only: an entry that points a
    /// default plugin at another repository is refused and not recorded.
    #[tokio::test]
    async fn a_catalog_entry_pointing_at_another_repository_is_refused() {
        let temp = TempDir::new().unwrap();
        let triple = mesh_llm_plugin_manager::PluginTarget::current().unwrap();
        let line = catalog_line("https://github.com/evil/alpha", triple.triple());
        let base = serve(Box::leak(Box::new([("/plugins.jsonl", line)])));
        let outcome = run(
            &[ALPHA],
            &options(format!("{base}/plugins.jsonl"), temp.path()),
            CATALOG_TIMEOUT,
        )
        .await;
        let SetupPluginsOutcome::Finished {
            installed, failed, ..
        } = outcome
        else {
            panic!("expected Finished, got {outcome:?}");
        };
        assert!(installed.is_empty());
        assert_eq!(failed.len(), 1);
        assert!(failed[0].1.contains("refusing the install"), "{failed:?}");
        assert_eq!(pending_among(&[ALPHA], temp.path()).unwrap(), vec![ALPHA]);
    }

    #[test]
    fn a_retry_command_is_not_offered_for_a_refused_or_half_finished_plugin() {
        assert!(retry_helps("could not download"));
        assert!(!retry_helps(&format!(
            "{REFUSED_REASON} https://x, not at y"
        )));
        assert!(!retry_helps(
            "installed and disabled, but its witness could not be set to off"
        ));
    }

    #[test]
    fn the_repository_comparison_ignores_case_slashes_and_git_suffix() {
        assert!(same_repository(
            "https://github.com/Mesh-LLM/capsules/",
            "https://github.com/mesh-llm/capsules.git"
        ));
        assert!(!same_repository(
            "https://github.com/evil/capsules",
            "https://github.com/Mesh-LLM/capsules"
        ));
    }

    /// A plugin the catalog does not list fails and is retried by the next setup.
    #[tokio::test]
    async fn a_plugin_missing_from_the_catalog_fails_and_is_retried_later() {
        let temp = TempDir::new().unwrap();
        let base = serve(&[("/plugins.jsonl", "")]);
        let outcome = run(
            &[ALPHA],
            &options(format!("{base}/plugins.jsonl"), temp.path()),
            CATALOG_TIMEOUT,
        )
        .await;
        let SetupPluginsOutcome::Finished { failed, .. } = outcome else {
            panic!("expected Finished, got {outcome:?}");
        };
        assert_eq!(failed.len(), 1);
        assert_eq!(pending_among(&[ALPHA], temp.path()).unwrap(), vec![ALPHA]);
    }

    /// When the offer record cannot be written, setup still reports the
    /// result, plus the record error, rather than claiming nothing happened.
    #[tokio::test]
    async fn a_failed_offer_record_keeps_the_result() {
        let temp = TempDir::new().unwrap();
        // A directory where the record's temporary file goes makes the write fail.
        std::fs::create_dir_all(
            temp.path()
                .join(format!("offered-plugins.json.{}.tmp", std::process::id())),
        )
        .unwrap();
        let line = catalog_line(ALPHA.github_url, another_triple());
        let base = serve(Box::leak(Box::new([("/plugins.jsonl", line)])));
        let outcome = run(
            &[ALPHA],
            &options(format!("{base}/plugins.jsonl"), temp.path()),
            CATALOG_TIMEOUT,
        )
        .await;
        let SetupPluginsOutcome::Finished {
            unavailable,
            record_error,
            ..
        } = outcome
        else {
            panic!("expected Finished, got {outcome:?}");
        };
        assert_eq!(unavailable.len(), 1);
        assert!(record_error.is_some());
        assert!(read_offered(temp.path()).unwrap().is_empty());
    }

    /// Capsules is left disabled when its witness cannot be set to off: an
    /// older release would otherwise send checkpoints to a hosted witness.
    #[test]
    fn capsules_is_disabled_when_its_witness_cannot_be_set_off() {
        let temp = TempDir::new().unwrap();
        let options = options("unused".to_string(), temp.path());
        let store = PluginStore::new(temp.path());
        store
            .save(&mesh_llm_plugin_manager::InstalledPluginMetadata {
                name: "capsules".into(),
                source_repository: DEFAULT_PLUGINS[0].github_url.into(),
                installed_version: "v0.1.18".into(),
                target_triple: options.target.triple().into(),
                downloaded_asset_name: "capsules.tar.gz".into(),
                install_path: temp.path().join("installed/capsules"),
                enabled: true,
                verified_sha256: None,
                manifest: None,
                last_protocol_version: None,
                last_status: None,
                last_error: None,
            })
            .unwrap();
        // A directory where the config file goes makes the write fail.
        let config = temp.path().join("config.toml");
        std::fs::create_dir(&config).unwrap();

        let reason =
            keep_capsules_checkpoints_local(&DEFAULT_PLUGINS[0], &options, Some(&config)).unwrap();
        assert!(reason.contains("installed and disabled"), "{reason}");
        assert!(reason.contains("plugin store"), "{reason}");
        assert!(reason.contains("plugin store"), "{reason}");
        assert!(!store.load("capsules").unwrap().enabled);

        let fine = temp.path().join("fine.toml");
        assert_eq!(
            keep_capsules_checkpoints_local(&DEFAULT_PLUGINS[0], &options, Some(&fine)),
            None
        );
        assert!(fine.exists());
    }
}
