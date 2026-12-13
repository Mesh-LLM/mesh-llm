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
    /// The oldest release setup installs.
    pub min_version: &'static str,
    /// Why setup does not install a release below `min_version`, for the one
    /// plugin that needs it said (capsules' v0.1.24 and v0.1.25 send signed
    /// checkpoints to Action State's hosted witness unless the operator turns
    /// that off, and setup installs without asking, so it waits for a catalog
    /// pin whose default is off instead of changing the plugin's settings).
    /// `None` states only the floor, so a message never lends one plugin's
    /// reason to another.
    pub min_version_reason: Option<&'static str>,
    /// One-line description shown by setup's disclosure block.
    /// Compiled in, so catalog write access cannot change what setup tells
    /// the operator about the code it installs.
    pub description: &'static str,
}

/// Plugins offered once per plugin store: setup never puts one back that the
/// operator removed, and a plugin a later release adds to this list is offered
/// once on the next setup.
pub const DEFAULT_PLUGINS: &[DefaultPlugin] = &[
    DefaultPlugin {
        name: "capsules",
        github_url: "https://github.com/Mesh-LLM/capsules",
        min_version: "v0.1.26",
        min_version_reason: Some(
            "v0.1.24 and v0.1.25 send checkpoints to a hosted witness by default",
        ),
        description: "Keeps a signed, digest-only record of each request this node serves, on the node's own disk.",
    },
    DefaultPlugin {
        name: "openai-endpoint",
        github_url: "https://github.com/Mesh-LLM/openai-endpoint-plugin",
        min_version: "v0.3.0",
        // Nothing plugin-specific to say: setup has simply never accepted an
        // older pin, so stating a floor is enough.
        min_version_reason: None,
        description: "Routes mesh-llm inference to an external OpenAI-compatible endpoint such as llama.cpp, vLLM, TGI, Ollama, or Lemonade Server.",
    },
];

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
    /// The operator saw the disclosure and kept nothing, in attended setup:
    /// they unchecked every plugin or aborted the picker. The names are what
    /// was offered, so the summary can point at the install command.
    Skipped(Vec<String>),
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

/// The default plugins still pending in at least one of `store_roots`.
///
/// Setup installs into one store, but the service question that picks it runs
/// after the plugin recommendation, so the recommendation has to consider
/// every store the install might choose: a plugin offered in the invoking
/// shell's store but never in the service's is still owed to the service. A
/// plugin *every* candidate store already offered stays out, so setup still
/// does not put back what the operator removed.
pub fn pending_default_plugins_across(
    store_roots: &[&std::path::Path],
) -> Result<Vec<DefaultPlugin>> {
    let offered = store_roots
        .iter()
        .map(|root| read_offered(root))
        .collect::<Result<Vec<_>>>()?;
    Ok(DEFAULT_PLUGINS
        .iter()
        .filter(|plugin| {
            offered
                .iter()
                .any(|names| !names.iter().any(|name| name == plugin.name))
        })
        .copied()
        .collect())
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
pub async fn install_default_plugins(
    pending: &[DefaultPlugin],
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> SetupPluginsOutcome {
    install_pending(
        pending,
        options,
        progress,
        CATALOG_TIMEOUT,
        SETUP_INSTALL_TIMEOUT,
    )
    .await
}

/// The bounded catalog read for setup's disclosure flow, which
/// shows the concrete pin before downloading anything.
pub async fn read_setup_catalog(options: &PluginInstallOptions) -> Result<PluginCatalog> {
    read_catalog(options, CATALOG_TIMEOUT).await
}

/// Install `pending` from a catalog the caller already read. Same outcomes and
/// bounds as [`install_default_plugins`]; the 600 s budget covers the installs
/// only, because the catalog read already happened.
pub async fn install_default_plugins_from_catalog(
    pending: &[DefaultPlugin],
    catalog: &PluginCatalog,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> SetupPluginsOutcome {
    install_from_catalog(pending, catalog, options, progress).await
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

/// A failure that begins with this is a catalog entry setup refused. Running
/// `mesh-llm plugins install` would not fix it: an explicit install trusts the
/// same entry.
const REFUSED_REASON: &str = "the plugin catalog points it at";
/// A failure that begins with this left the package installed but could not
/// record the offer: an explicit install would replace the package without
/// recording it, so the operator fixes the write problem and reruns setup.
const UNRECORDED_REASON: &str = "installed, but setup could not record it as offered";

/// Whether retrying the install of a plugin that failed with `reason` helps.
pub fn retry_helps(reason: &str) -> bool {
    !reason.starts_with(REFUSED_REASON) && !reason.starts_with(UNRECORDED_REASON)
}

/// Whether release tag `version` (such as `v0.1.26`) is `minimum` or newer,
/// comparing the dotted numbers. A version that is not dotted numbers (a
/// prerelease, say) is not at least anything: setup waits for a plain release.
fn at_least(version: &str, minimum: &str) -> bool {
    fn parts(version: &str) -> Option<Vec<u64>> {
        version
            .strip_prefix('v')
            .unwrap_or(version)
            .split('.')
            .map(|part| {
                // `u64::parse` also takes a leading `+`.
                part.bytes()
                    .all(|byte| byte.is_ascii_digit())
                    .then(|| part.parse().ok())
                    .flatten()
            })
            .collect()
    }
    match (parts(version), parts(minimum)) {
        // `v1` is not a release of `v0.1.26`'s kind: the same number of parts.
        (Some(version), Some(minimum)) => version.len() >= minimum.len() && version >= minimum,
        _ => false,
    }
}

/// The message for a catalog pin below a plugin's `min_version`, carrying the
/// plugin's own reason when it has one and only the floor when it does not, so
/// one plugin's explanation never appears under another's name.
fn below_minimum_reason(plugin: &DefaultPlugin, version: &str) -> String {
    let why = match plugin.min_version_reason {
        Some(reason) => format!(" ({reason})"),
        None => String::new(),
    };
    format!(
        "the plugin catalog pins {version}, older than {}{why}; setup installs it once the catalog pins a newer release",
        plugin.min_version
    )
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
    // Not recorded as offered: a later setup installs it once the catalog pins
    // a release setup accepts.
    if let Some(version) = entry.version.as_deref()
        && !at_least(version, plugin.min_version)
    {
        let reason = below_minimum_reason(plugin, version);
        return attempt.unavailable.push((name, reason));
    }
    // A pin that lists no checksum for this platform means no release for it
    // here. Any other catalog problem is a failure the next setup retries.
    if entry.version.is_some() && !entry.sha256.contains_key(options.target.triple()) {
        let reason = format!("no release for {}", options.target.triple());
        attempt.to_record.push(name.clone());
        return attempt.unavailable.push((name, reason));
    }
    match install_catalog_entry_unless_offered(entry, options, progress).await {
        Ok(outcome) if outcome.changed => attempt.installed.push(name),
        // Installed meanwhile by someone else, or offered by another setup
        // run: theirs stands, and the commit recorded it.
        Ok(_) => {}
        Err(error) if error.is::<OfferedMeanwhile>() => {}
        Err(error) => {
            // The package may have landed before the offer record failed.
            let landed = matches!(
                PluginStore::new(&options.store_root).load_optional(plugin.name),
                Ok(Some(_))
            );
            let reason = if landed {
                format!("{UNRECORDED_REASON} ({error:#}); fix the write problem, then rerun setup")
            } else {
                format!("{error:#}")
            };
            attempt.failed.push((name, reason));
        }
    }
}

async fn install_pending(
    pending: &[DefaultPlugin],
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
    catalog_timeout: Duration,
    install_timeout: Duration,
) -> SetupPluginsOutcome {
    let work = async {
        let catalog = match read_catalog(options, catalog_timeout).await {
            Ok(catalog) => catalog,
            Err(error) => return SetupPluginsOutcome::Unavailable(format!("{error:#}")),
        };
        attempt_all(pending, &catalog, options, progress).await
    };
    match tokio::time::timeout(install_timeout, work).await {
        Ok(outcome) => outcome,
        Err(_) => SetupPluginsOutcome::Unavailable(format!(
            "timed out after {}s; plugins that finished installing before then stay installed (`mesh-llm plugins list`)",
            install_timeout.as_secs()
        )),
    }
}

/// Attempt every pending plugin against an already-read catalog and record
/// the offers. No timeout of its own: callers wrap it.
async fn attempt_all(
    pending: &[DefaultPlugin],
    catalog: &PluginCatalog,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> SetupPluginsOutcome {
    let mut attempt = Attempt::default();
    for plugin in pending {
        attempt_plugin(plugin, catalog, options, progress, &mut attempt).await;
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
}

async fn install_from_catalog(
    pending: &[DefaultPlugin],
    catalog: &PluginCatalog,
    options: &PluginInstallOptions,
    progress: &mut impl PluginProgressReporter,
) -> SetupPluginsOutcome {
    let work = attempt_all(pending, catalog, options, progress);
    match tokio::time::timeout(SETUP_INSTALL_TIMEOUT, work).await {
        Ok(outcome) => outcome,
        Err(_) => SetupPluginsOutcome::Unavailable(format!(
            "timed out after {}s; plugins that finished installing before then stay installed (`mesh-llm plugins list`)",
            SETUP_INSTALL_TIMEOUT.as_secs()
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
        min_version: "v1.0.0",
        min_version_reason: Some("only v1.0.0 and newer are trusted"),
        description: "A test plugin.",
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
        catalog_line_at("v1.0.0", github_url, triple)
    }

    fn catalog_line_at(version: &str, github_url: &str, triple: &str) -> &'static str {
        Box::leak(
            format!(
                r#"{{"name":"alpha","description":"A","github_url":"{github_url}","author_email":"d@example.com","author_name":"Acme","version":"{version}","sha256":{{"{triple}":"{DIGEST}"}}}}"#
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
            &[
                DefaultPlugin {
                    name: "capsules",
                    github_url: "https://github.com/Mesh-LLM/capsules",
                    min_version: "v0.1.26",
                    min_version_reason: Some(
                        "v0.1.24 and v0.1.25 send checkpoints to a hosted witness by default",
                    ),
                    description: "Keeps a signed, digest-only record of each request this node serves, on the node's own disk.",
                },
                DefaultPlugin {
                    name: "openai-endpoint",
                    github_url: "https://github.com/Mesh-LLM/openai-endpoint-plugin",
                    min_version: "v0.3.0",
                    min_version_reason: None,
                    description: "Routes mesh-llm inference to an external OpenAI-compatible endpoint such as llama.cpp, vLLM, TGI, Ollama, or Lemonade Server.",
                },
            ]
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
    fn a_retry_command_is_not_offered_for_a_refused_catalog_entry() {
        assert!(retry_helps("could not download"));
        assert!(!retry_helps(&format!("{UNRECORDED_REASON} (disk full)")));
        assert!(!retry_helps(&format!(
            "{REFUSED_REASON} https://x, not at y"
        )));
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

    /// A pin below the minimum explains itself with that plugin's own reason,
    /// and a plugin without one never borrows capsules' witness sentence.
    #[test]
    fn a_below_minimum_pin_states_only_that_plugin_s_own_reason() {
        let capsules = below_minimum_reason(&DEFAULT_PLUGINS[0], "v0.1.18");
        assert!(capsules.contains("hosted witness"), "{capsules}");

        let endpoint = below_minimum_reason(&DEFAULT_PLUGINS[1], "v0.2.0");
        assert!(endpoint.contains("older than v0.3.0"), "{endpoint}");
        assert!(
            !endpoint.contains("witness"),
            "openai-endpoint must not inherit capsules' witness reason: {endpoint}"
        );
    }

    /// The recommendation considers every store the install might pick, so a
    /// plugin offered in the invoking store is still offered when the service
    /// store has never seen it — and stays out only when both stores have.
    #[test]
    fn a_plugin_pending_in_either_candidate_store_is_offered() {
        let invoking = TempDir::new().unwrap();
        let service = TempDir::new().unwrap();
        record_offered(invoking.path(), &["capsules".to_string()]).unwrap();
        record_offered(service.path(), &["openai-endpoint".to_string()]).unwrap();

        assert_eq!(
            pending_default_plugins_across(&[invoking.path(), service.path()]).unwrap(),
            DEFAULT_PLUGINS.to_vec(),
            "each plugin is still pending in one of the two stores"
        );

        record_offered(invoking.path(), &["openai-endpoint".to_string()]).unwrap();
        record_offered(service.path(), &["capsules".to_string()]).unwrap();
        assert!(
            pending_default_plugins_across(&[invoking.path(), service.path()])
                .unwrap()
                .is_empty(),
            "offered in every candidate store: nothing to recommend"
        );
    }

    #[test]
    fn a_release_is_compared_by_its_dotted_numbers() {
        assert!(at_least("v0.1.26", "v0.1.26"));
        assert!(at_least("v0.1.27", "v0.1.26"));
        assert!(at_least("v0.2.0", "v0.1.26"));
        assert!(at_least("v0.10.0", "v0.9.30"));
        assert!(!at_least("v0.1.18", "v0.1.26"));
        assert!(!at_least("v0.1.9", "v0.1.26"));
        // Not plain dotted numbers: setup waits for a plain release.
        assert!(!at_least("v0.2.0-rc.1", "v0.1.26"));
        assert!(!at_least("latest", "v0.1.26"));
        assert!(!at_least("v1", "v0.1.26"));
        assert!(!at_least("v0.1.+26", "v0.1.26"));
        assert!(!at_least("v0.1.", "v0.1.26"));
    }

    /// Setup installs without asking, so a pin older than the plugin's
    /// privacy-safe default release is not installed, and not recorded as
    /// offered: a later setup installs it once the catalog pins a newer one.
    #[tokio::test]
    async fn a_pin_older_than_the_minimum_release_is_not_installed_or_recorded() {
        let temp = TempDir::new().unwrap();
        let triple = mesh_llm_plugin_manager::PluginTarget::current().unwrap();
        let line = catalog_line_at("v0.9.0", ALPHA.github_url, triple.triple());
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
            ..
        } = outcome
        else {
            panic!("expected Finished, got {outcome:?}");
        };
        assert!(installed.is_empty() && failed.is_empty());
        assert_eq!(unavailable.len(), 1);
        assert!(
            unavailable[0].1.contains("older than v1.0.0"),
            "{unavailable:?}"
        );
        assert_eq!(pending_among(&[ALPHA], temp.path()).unwrap(), vec![ALPHA]);
    }
}
