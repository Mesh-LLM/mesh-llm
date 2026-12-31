use std::ffi::OsStr;

use anyhow::{Result, bail};

use crate::{DnsFallbackMode, LifecycleLogParserMode, MeshConfig, RuntimeConfig};

pub const MESH_LLM_LIFECYCLE_LOG_PARSER_ENV: &str = "MESH_LLM_LIFECYCLE_LOG_PARSER";
pub const MESH_LLM_CONFIG_ENV: &str = "MESH_LLM_CONFIG";
/// Overrides `updates.check`: `1` turns the release checks off, `0` on.
pub const MESH_LLM_NO_UPDATE_CHECK_ENV: &str = "MESH_LLM_NO_UPDATE_CHECK";
/// Overrides `runtime.native_runtime.download`: `1` turns runtime downloads
/// at startup off, `0` on.
pub const MESH_LLM_NO_RUNTIME_DOWNLOAD_ENV: &str = "MESH_LLM_NO_RUNTIME_DOWNLOAD";
/// Overrides `network.dns_fallback`: accepts `never`, `if-system-empty`, or `deferred`.
pub const MESH_LLM_DNS_FALLBACK_ENV: &str = "MESH_LLM_DNS_FALLBACK";
/// Overrides `network.port_mapping`: `1` turns port mapping off, `0` on.
pub const MESH_LLM_NO_PORT_MAPPING_ENV: &str = "MESH_LLM_NO_PORT_MAPPING";
/// Hidden, undocumented, TEST-ONLY gate -- see [`benchmark_tune_trial_enabled`].
pub const MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV: &str = "MESH_LLM_BENCHMARK_TUNE_TRIAL";
/// Hidden, undocumented, TEST-ONLY selector -- see [`event_system_trial_mode`].
pub const MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV: &str = "MESH_LLM_EVENT_SYSTEM_TRIAL_MODE";

/// Every `MESH_LLM_*` environment variable this crate owns: both true
/// `MeshConfig` overrides applied by [`apply_env_overrides`] and hidden
/// test-only gates such as [`benchmark_tune_trial_enabled`]. Every name
/// listed here must be read ONLY through this crate -- see
/// `mesh/crates/mesh-llm-host-runtime/src/plugin/config.rs`'s
/// `config_override_env_names_owner_totality_is_unchanged` tripwire, which
/// pins this list so a new override can never silently bypass the
/// plugin-aware production wrapper the way `MESH_LLM_LIFECYCLE_LOG_PARSER`
/// once did.
pub const CONFIG_OVERRIDE_ENV_NAMES: &[&str] = &[
    MESH_LLM_CONFIG_ENV,
    MESH_LLM_LIFECYCLE_LOG_PARSER_ENV,
    MESH_LLM_NO_UPDATE_CHECK_ENV,
    MESH_LLM_NO_RUNTIME_DOWNLOAD_ENV,
    MESH_LLM_DNS_FALLBACK_ENV,
    MESH_LLM_NO_PORT_MAPPING_ENV,
    MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV,
    MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV,
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConfigValueSource {
    Env,
    Config,
    #[default]
    Default,
}

impl ConfigValueSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Env => "env",
            Self::Config => "config",
            Self::Default => "default",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LifecycleLogParserSelection {
    pub mode: LifecycleLogParserMode,
    pub source: ConfigValueSource,
}

pub fn resolve_lifecycle_log_parser_override(
    configured: LifecycleLogParserMode,
    configured_source: ConfigValueSource,
    environment: Option<&OsStr>,
) -> Result<LifecycleLogParserSelection> {
    let Some(environment) = environment else {
        return Ok(LifecycleLogParserSelection {
            mode: configured,
            source: configured_source,
        });
    };
    let Some(environment) = environment.to_str() else {
        bail!("invalid {MESH_LLM_LIFECYCLE_LOG_PARSER_ENV}; expected auto, enabled, or disabled");
    };
    let mode = environment.parse().map_err(|_| {
        anyhow::anyhow!(
            "invalid {MESH_LLM_LIFECYCLE_LOG_PARSER_ENV}; expected auto, enabled, or disabled"
        )
    })?;
    Ok(LifecycleLogParserSelection {
        mode,
        source: ConfigValueSource::Env,
    })
}

impl RuntimeConfig {
    /// The parser mode in effect: [`MESH_LLM_LIFECYCLE_LOG_PARSER_ENV`] if it
    /// was set, otherwise `lifecycle_log_parser`.
    pub fn lifecycle_log_parser_selection(&self) -> LifecycleLogParserSelection {
        match self.lifecycle_log_parser_override {
            Some(mode) => LifecycleLogParserSelection {
                mode,
                source: ConfigValueSource::Env,
            },
            None => LifecycleLogParserSelection {
                mode: self.lifecycle_log_parser,
                source: self.lifecycle_log_parser_source,
            },
        }
    }
}

pub(crate) fn config_path_override() -> Option<std::path::PathBuf> {
    resolve_config_path_override(std::env::var_os(MESH_LLM_CONFIG_ENV))
}

/// An empty value (what a systemd `Environment=MESH_LLM_CONFIG=` line sets)
/// means no override, so the default config file still loads.
fn resolve_config_path_override(
    environment: Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    environment
        .filter(|path| !path.is_empty())
        .map(std::path::PathBuf::from)
}

/// Applies every declared `MESH_LLM_*` config environment override to
/// `config` in place. This is the SINGLE typed entry point every config
/// loader — including plugin-aware wrappers outside this crate — must call
/// so environment overrides take effect consistently. An invalid override
/// value is a hard `Err`, never a silent fallback to the configured/default
/// value.
pub fn apply_env_overrides(config: &mut MeshConfig) -> Result<()> {
    let environment = std::env::var_os(MESH_LLM_LIFECYCLE_LOG_PARSER_ENV);
    if environment.is_some() {
        let selection = resolve_lifecycle_log_parser_override(
            config.runtime.lifecycle_log_parser,
            config.runtime.lifecycle_log_parser_source,
            environment.as_deref(),
        )?;
        config.runtime.lifecycle_log_parser_override = Some(selection.mode);
    }
    if let Some(check) =
        resolve_no_update_check_override(std::env::var_os(MESH_LLM_NO_UPDATE_CHECK_ENV).as_deref())?
    {
        config.updates.check_override = Some(check);
    }
    if let Some(download) = resolve_no_runtime_download_override(
        std::env::var_os(MESH_LLM_NO_RUNTIME_DOWNLOAD_ENV).as_deref(),
    )? {
        config.runtime.native_runtime.download_override = Some(download);
    }
    if let Some(dns_fallback) =
        resolve_dns_fallback_override(std::env::var_os(MESH_LLM_DNS_FALLBACK_ENV).as_deref())?
    {
        config.network.dns_fallback_override = Some(dns_fallback);
    }
    if let Some(port_mapping) =
        resolve_no_port_mapping_override(std::env::var_os(MESH_LLM_NO_PORT_MAPPING_ENV).as_deref())?
    {
        config.network.port_mapping_override = Some(port_mapping);
    }
    Ok(())
}

/// The `network.dns_fallback` value [`MESH_LLM_DNS_FALLBACK_ENV`] sets, if any.
/// Accepts `never`, `if-system-empty`, or `deferred`.
pub fn resolve_dns_fallback_override(
    environment: Option<&OsStr>,
) -> Result<Option<DnsFallbackMode>> {
    let Some(environment) = environment else {
        return Ok(None);
    };
    match environment.to_str() {
        Some("never") => Ok(Some(DnsFallbackMode::Never)),
        Some("if-system-empty") => Ok(Some(DnsFallbackMode::IfSystemEmpty)),
        Some("deferred") => Ok(Some(DnsFallbackMode::Deferred)),
        _ => bail!(
            "{} must be 'never', 'if-system-empty', or 'deferred', got {:?}",
            MESH_LLM_DNS_FALLBACK_ENV,
            environment
        ),
    }
}

/// The `updates.check` value [`MESH_LLM_NO_UPDATE_CHECK_ENV`] sets, if any.
/// Only `1` and `0` are accepted.
pub fn resolve_no_update_check_override(environment: Option<&OsStr>) -> Result<Option<bool>> {
    resolve_no_override(MESH_LLM_NO_UPDATE_CHECK_ENV, environment)
}

/// The `runtime.native_runtime.download` value
/// [`MESH_LLM_NO_RUNTIME_DOWNLOAD_ENV`] sets, if any. Only `1` and `0` are
/// accepted.
pub fn resolve_no_runtime_download_override(environment: Option<&OsStr>) -> Result<Option<bool>> {
    resolve_no_override(MESH_LLM_NO_RUNTIME_DOWNLOAD_ENV, environment)
}

/// The `network.port_mapping` value [`MESH_LLM_NO_PORT_MAPPING_ENV`] sets, if
/// any. Only `1` and `0` are accepted.
pub fn resolve_no_port_mapping_override(environment: Option<&OsStr>) -> Result<Option<bool>> {
    resolve_no_override(MESH_LLM_NO_PORT_MAPPING_ENV, environment)
}

/// A `MESH_LLM_NO_*` variable: `1` turns the setting off, `0` on.
fn resolve_no_override(name: &str, environment: Option<&OsStr>) -> Result<Option<bool>> {
    let Some(environment) = environment else {
        return Ok(None);
    };
    match environment.to_str() {
        Some("1") => Ok(Some(false)),
        Some("0") => Ok(Some(true)),
        _ => bail!("invalid {name}; expected 1 or 0"),
    }
}

/// Hidden, undocumented, TEST-ONLY gate. This is NOT a user-facing config
/// setting: do not document it, expose it as a CLI flag, or read
/// `MESH_LLM_BENCHMARK_TUNE_TRIAL` via an ad hoc `std::env::var` anywhere
/// outside this function. It exists so the benchmark-tune trial harness
/// (`mesh-llm benchmark tune`'s spawned trial children, and the
/// event-system A/B certification tooling layered on top of it) can prove a
/// process is genuinely running inside a controlled trial before accepting
/// further trial-only selectors gated on it (see the planned
/// `MESH_LLM_EVENT_SYSTEM_TRIAL_MODE` selector, which is accepted only when
/// this returns `true`).
pub fn benchmark_tune_trial_enabled() -> Result<bool> {
    resolve_benchmark_tune_trial_gate(
        std::env::var_os(MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV).as_deref(),
    )
}

/// RAII guard for the test-only process-environment override helper below.
struct EnvOverrideGuard {
    name: String,
    previous: Option<std::ffi::OsString>,
}

impl EnvOverrideGuard {
    fn set(name: &str, value: &str) -> Self {
        let previous = std::env::var_os(name);
        // SAFETY: the enclosing test contract is `#[serial_test::serial]`, so no
        // other test's env read/write races this mutation.
        unsafe { std::env::set_var(name, value) };
        Self {
            name: name.to_owned(),
            previous,
        }
    }
}

impl Drop for EnvOverrideGuard {
    fn drop(&mut self) {
        match self.previous.take() {
            // SAFETY: the enclosing test contract is `#[serial_test::serial]`, so no
            // other test's env read/write races this mutation.
            Some(previous) => unsafe { std::env::set_var(&self.name, previous) },
            // SAFETY: the enclosing test contract is `#[serial_test::serial]`, so no
            // other test's env read/write races this mutation.
            None => unsafe { std::env::remove_var(&self.name) },
        }
    }
}

/// Test-only helper: sets `name` to `value` for the duration of `f`, then
/// restores whatever `name` held before (or clears it if it was unset). The
/// unsafe environment mutation stays contained here, in the single typed
/// owner of every `MESH_LLM_*` override name, so a downstream crate with
/// `#![forbid(unsafe_code)]` (e.g. `mesh-llm-commands`) can still exercise
/// [`apply_env_overrides`] end to end in its own tests without writing
/// `unsafe` itself. Callers MUST annotate the enclosing test with
/// `#[serial_test::serial]` -- mutating the process environment races any
/// other test in the same binary otherwise. For an override that
/// [`apply_env_overrides`] reads, use [`env_override_in_child_for_test`]
/// instead: `serial` does not hold back the tests that read the config.
pub fn with_env_override_for_test<T>(name: &str, value: &str, f: impl FnOnce() -> T) -> T {
    let _guard = EnvOverrideGuard::set(name, value);
    f()
}

/// Marks the child process [`env_override_in_child_for_test`] starts, with the
/// path of the one test it runs.
const ENV_OVERRIDE_TEST_CHILD_ENV: &str = "MESH_LLM_ENV_OVERRIDE_TEST_CHILD";

/// Test-only helper for overrides that [`apply_env_overrides`] reads: runs the
/// calling test again in a child process with `name` set to `value` there
/// only, and returns `true` in that child. The test runs its body only then:
///
/// ```ignore
/// #[test]
/// fn rejects_an_invalid_override() {
///     if !env_override_in_child_for_test(
///         concat!(module_path!(), "::rejects_an_invalid_override"),
///         MESH_LLM_LIFECYCLE_LOG_PARSER_ENV,
///         "not-a-real-mode",
///     ) {
///         return;
///     }
///     // The override is set here, and only in this process.
/// }
/// ```
///
/// [`with_env_override_for_test`] changes the environment of the process every
/// other test of the binary runs in, and `#[serial_test::serial]` only orders
/// the tests that carry a `serial_test` attribute, so a test reading the config
/// meanwhile could see an invalid override and fail (#2076). Here the process
/// the other tests run in never changes. `test` is the test's path with its
/// crate, as `module_path!()` gives it.
///
/// # Panics
///
/// In the parent, when the child does not start, fails, or does not run
/// exactly that one test.
pub fn env_override_in_child_for_test(test: &str, name: &str, value: &str) -> bool {
    let test = test.split_once("::").map_or(test, |(_, path)| path);
    if std::env::var_os(ENV_OVERRIDE_TEST_CHILD_ENV).is_some_and(|child| child == test) {
        return true;
    }
    let mut command =
        std::process::Command::new(std::env::current_exe().expect("test binary path"));
    for &override_name in CONFIG_OVERRIDE_ENV_NAMES {
        command.env_remove(override_name);
    }
    // Either would move the identity files out of the home a test gives.
    command.env_remove("MESH_LLM_NODE_KEY_PATH");
    command.env_remove("MESH_LLM_TEST_HOME");
    let output = command
        .args([test, "--exact", "--nocapture", "--test-threads", "1"])
        .env(ENV_OVERRIDE_TEST_CHILD_ENV, test)
        .env(name, value)
        .output()
        .expect("start the test's child process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("test result: ok. 1 passed"),
        "`{test}` with {name}={value} failed in its child process:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    false
}

/// Pure resolver behind [`benchmark_tune_trial_enabled`], mirroring
/// [`resolve_lifecycle_log_parser_override`]'s shape so it is testable
/// without mutating real process environment. Accepts exactly `"1"`
/// (enabled) or `"0"` (disabled, same as unset). Any other value is a hard
/// `Err` -- an invalid override value never silently falls back to a
/// default, matching this crate's existing precedent.
pub fn resolve_benchmark_tune_trial_gate(environment: Option<&OsStr>) -> Result<bool> {
    let Some(environment) = environment else {
        return Ok(false);
    };
    let Some(environment) = environment.to_str() else {
        bail!("invalid {MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV}; expected 1 or 0");
    };
    match environment {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => bail!("invalid {MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV}; expected 1 or 0"),
    }
}

/// The event-system A/B certification trial selector. Hidden, undocumented,
/// TEST-ONLY -- see [`event_system_trial_mode`].
///
/// Three modes, and the difference between the last two is the whole point:
///
/// * `production` runs the complete event pipeline.
/// * `event-disabled` bypasses ONLY Progress and Diagnostic submissions at
///   the host engine's single contract boundary
///   (`RuntimeEventEngine::submit`). Reservations, terminals, state
///   transitions, the reducer, the replay buffer and subscriber fan-out all
///   stay fully active. It therefore bounds the cost of two delivery
///   classes, and nothing more -- it cannot measure what the event system
///   costs in total, because most of the event system is still running.
/// * `off` installs no engine at all, and with it no driver, no
///   presentation subscriber, no telemetry consumer, and no native
///   reporter. Every producer's `runtime_event_engine()` returns `None`, so
///   emitting an event is one `Option` check. This is the only mode that
///   can answer "what does the event system cost".
///
/// These are the exact three `--mode` values
/// `cargo xtool automation event-benchmark-run` accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventSystemTrialMode {
    Production,
    EventDisabled,
    Off,
}

/// Pure resolver behind [`event_system_trial_mode`]. `trial_gate_enabled`
/// is the caller's already-resolved [`resolve_benchmark_tune_trial_gate`]
/// value. Accepts exactly `"production"` or `"event-disabled"` when the
/// gate is on; setting this selector while the gate is OFF is a hard
/// `Err`, never a silent fallback to `Production` -- the selector only
/// exists inside a controlled trial, matching this crate's existing
/// precedent of never silently falling back on an invalid override.
pub fn resolve_event_system_trial_mode(
    trial_gate_enabled: bool,
    environment: Option<&OsStr>,
) -> Result<Option<EventSystemTrialMode>> {
    let Some(environment) = environment else {
        return Ok(None);
    };
    if !trial_gate_enabled {
        bail!(
            "{MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV} requires {MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV}=1"
        );
    }
    let Some(environment) = environment.to_str() else {
        bail!(
            "invalid {MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV}; \
             expected production, event-disabled, or off"
        );
    };
    let mode = match environment {
        "production" => EventSystemTrialMode::Production,
        "event-disabled" => EventSystemTrialMode::EventDisabled,
        "off" => EventSystemTrialMode::Off,
        _ => bail!(
            "invalid {MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV}; \
             expected production, event-disabled, or off"
        ),
    };
    Ok(Some(mode))
}

/// Hidden, undocumented, TEST-ONLY selector. This is NOT a user-facing
/// config setting: do not document it, expose it as a CLI flag, or read
/// `MESH_LLM_EVENT_SYSTEM_TRIAL_MODE` via an ad hoc `std::env::var`
/// anywhere outside this function. Composes [`benchmark_tune_trial_enabled`]
/// with [`resolve_event_system_trial_mode`], so a caller never has to
/// re-derive the gate/selector relationship itself.
pub fn event_system_trial_mode() -> Result<Option<EventSystemTrialMode>> {
    let gate = benchmark_tune_trial_enabled()?;
    resolve_event_system_trial_mode(
        gate,
        std::env::var_os(MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV).as_deref(),
    )
}

/// Convenience boolean for the host engine's single class-bypass contract
/// boundary: `true` only when the trial gate is on AND the trial mode
/// selector is explicitly `event-disabled`. Every other state (gate off,
/// selector unset, selector `production`) resolves to `false`.
pub fn event_system_progress_diagnostic_bypass_enabled() -> Result<bool> {
    Ok(matches!(
        event_system_trial_mode()?,
        Some(EventSystemTrialMode::EventDisabled)
    ))
}

/// Whether the event system is switched off entirely: no engine is
/// installed, so nothing downstream of one exists either.
///
/// `true` only when the trial gate is on AND the selector is explicitly
/// `off`. Every other state (gate off, selector unset, `production`,
/// `event-disabled`) resolves to `false`.
pub fn event_system_off() -> Result<bool> {
    Ok(matches!(
        event_system_trial_mode()?,
        Some(EventSystemTrialMode::Off)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `off` is accepted, and only under the trial gate like every other
    /// selector value.
    #[test]
    fn off_is_a_gated_selector_value() {
        assert_eq!(
            resolve_event_system_trial_mode(true, Some(OsStr::new("off"))).unwrap(),
            Some(EventSystemTrialMode::Off)
        );
        assert!(
            resolve_event_system_trial_mode(false, Some(OsStr::new("off"))).is_err(),
            "the selector must stay gated behind the trial flag"
        );
    }

    /// The three modes are distinct, and only `off` means off. A rejected
    /// value still names all three, so a typo is actionable.
    #[test]
    fn the_three_modes_are_distinct_and_named_in_the_rejection() {
        for (value, expected) in [
            ("production", EventSystemTrialMode::Production),
            ("event-disabled", EventSystemTrialMode::EventDisabled),
            ("off", EventSystemTrialMode::Off),
        ] {
            assert_eq!(
                resolve_event_system_trial_mode(true, Some(OsStr::new(value))).unwrap(),
                Some(expected)
            );
        }

        let error = resolve_event_system_trial_mode(true, Some(OsStr::new("disabled")))
            .expect_err("a near-miss must be rejected, never silently defaulted");
        let message = error.to_string();
        for named in ["production", "event-disabled", "off"] {
            assert!(message.contains(named), "rejection must name {named}");
        }
    }

    #[test]
    fn an_empty_config_path_is_no_override() {
        assert_eq!(resolve_config_path_override(None), None);
        assert_eq!(resolve_config_path_override(Some("".into())), None);
        assert_eq!(
            resolve_config_path_override(Some("/etc/mesh-llm/config.toml".into())),
            Some(std::path::PathBuf::from("/etc/mesh-llm/config.toml"))
        );
    }

    #[test]
    fn child_override_uses_only_the_selected_setting() {
        if !env_override_in_child_for_test(
            concat!(
                module_path!(),
                "::child_override_uses_only_the_selected_setting"
            ),
            MESH_LLM_DNS_FALLBACK_ENV,
            "never",
        ) {
            return;
        }
        assert_eq!(
            std::env::var(MESH_LLM_DNS_FALLBACK_ENV).as_deref(),
            Ok("never")
        );
        assert!(
            CONFIG_OVERRIDE_ENV_NAMES
                .iter()
                .filter(|&&name| name != MESH_LLM_DNS_FALLBACK_ENV)
                .all(|name| std::env::var_os(name).is_none())
        );
    }

    #[test]
    fn env_overrides_owner_lists_every_config_override_name() {
        assert_eq!(
            CONFIG_OVERRIDE_ENV_NAMES,
            &[
                "MESH_LLM_CONFIG",
                "MESH_LLM_LIFECYCLE_LOG_PARSER",
                "MESH_LLM_NO_UPDATE_CHECK",
                "MESH_LLM_NO_RUNTIME_DOWNLOAD",
                "MESH_LLM_DNS_FALLBACK",
                "MESH_LLM_NO_PORT_MAPPING",
                "MESH_LLM_BENCHMARK_TUNE_TRIAL",
                "MESH_LLM_EVENT_SYSTEM_TRIAL_MODE"
            ]
        );
    }

    #[test]
    fn no_update_check_accepts_only_one_or_zero() {
        assert_eq!(resolve_no_update_check_override(None).unwrap(), None);
        assert_eq!(
            resolve_no_update_check_override(Some(OsStr::new("1"))).unwrap(),
            Some(false)
        );
        assert_eq!(
            resolve_no_update_check_override(Some(OsStr::new("0"))).unwrap(),
            Some(true)
        );
        for value in ["", "true", "yes"] {
            assert!(
                resolve_no_update_check_override(Some(OsStr::new(value))).is_err(),
                "{value:?} must be rejected, never silently defaulted"
            );
        }
    }

    #[test]
    fn dns_fallback_override_accepts_only_valid_modes() {
        assert_eq!(resolve_dns_fallback_override(None).unwrap(), None);
        assert_eq!(
            resolve_dns_fallback_override(Some(OsStr::new("never"))).unwrap(),
            Some(DnsFallbackMode::Never)
        );
        assert_eq!(
            resolve_dns_fallback_override(Some(OsStr::new("if-system-empty"))).unwrap(),
            Some(DnsFallbackMode::IfSystemEmpty)
        );
        assert_eq!(
            resolve_dns_fallback_override(Some(OsStr::new("deferred"))).unwrap(),
            Some(DnsFallbackMode::Deferred)
        );
        for value in ["", "true", "eager", "Never"] {
            assert!(
                resolve_dns_fallback_override(Some(OsStr::new(value))).is_err(),
                "{value:?} must be rejected, never silently defaulted"
            );
        }
    }

    #[test]
    fn no_port_mapping_accepts_only_one_or_zero() {
        let resolve = |value: &str| resolve_no_port_mapping_override(Some(OsStr::new(value)));
        assert_eq!(resolve_no_port_mapping_override(None).unwrap(), None);
        assert_eq!(resolve("1").unwrap(), Some(false));
        assert_eq!(resolve("0").unwrap(), Some(true));
        for value in ["", "true", "yes"] {
            assert!(
                resolve(value).is_err(),
                "{value:?} must be rejected, never silently defaulted"
            );
        }
    }

    #[test]
    #[serial_test::serial]
    fn no_update_check_overrides_the_config_both_ways() {
        let mut config: MeshConfig = toml::from_str("[updates]\ncheck = false\n").unwrap();
        with_env_override_for_test(MESH_LLM_NO_UPDATE_CHECK_ENV, "0", || {
            apply_env_overrides(&mut config).unwrap();
        });
        assert!(config.updates.check_enabled());

        let mut config = MeshConfig::default();
        with_env_override_for_test(MESH_LLM_NO_UPDATE_CHECK_ENV, "1", || {
            apply_env_overrides(&mut config).unwrap();
        });
        assert!(!config.updates.check_enabled());
    }

    #[test]
    fn no_runtime_download_accepts_only_one_or_zero() {
        assert_eq!(resolve_no_runtime_download_override(None).unwrap(), None);
        assert_eq!(
            resolve_no_runtime_download_override(Some(OsStr::new("1"))).unwrap(),
            Some(false)
        );
        assert_eq!(
            resolve_no_runtime_download_override(Some(OsStr::new("0"))).unwrap(),
            Some(true)
        );
        for value in ["", "true", "yes"] {
            let error = resolve_no_runtime_download_override(Some(OsStr::new(value)))
                .expect_err("an invalid value must be rejected, never silently defaulted");
            assert!(error.to_string().contains(MESH_LLM_NO_RUNTIME_DOWNLOAD_ENV));
        }
    }

    #[test]
    #[serial_test::serial]
    fn no_runtime_download_overrides_the_config_both_ways() {
        let mut config: MeshConfig =
            toml::from_str("[runtime.native_runtime]\ndownload = false\n").unwrap();
        with_env_override_for_test(MESH_LLM_NO_RUNTIME_DOWNLOAD_ENV, "0", || {
            apply_env_overrides(&mut config).unwrap();
        });
        assert!(config.runtime.native_runtime.download_enabled());

        let mut config = MeshConfig::default();
        with_env_override_for_test(MESH_LLM_NO_RUNTIME_DOWNLOAD_ENV, "1", || {
            apply_env_overrides(&mut config).unwrap();
        });
        assert!(!config.runtime.native_runtime.download_enabled());
    }

    #[test]
    #[serial_test::serial]
    fn env_override_is_restored_when_the_test_body_panics() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        const NAME: &str = "MESH_LLM_TEST_ENV_OVERRIDE_PANIC";
        let previous = std::env::var_os(NAME);
        let result = catch_unwind(AssertUnwindSafe(|| {
            with_env_override_for_test(NAME, "temporary", || panic!("test panic"));
        }));

        assert!(result.is_err());
        assert_eq!(std::env::var_os(NAME), previous);
    }
}

#[cfg(test)]
mod event_system_trial_mode_tests {
    use super::*;

    #[test]
    fn none_when_unset_regardless_of_gate() {
        assert_eq!(resolve_event_system_trial_mode(false, None).unwrap(), None);
        assert_eq!(resolve_event_system_trial_mode(true, None).unwrap(), None);
    }

    #[test]
    fn errors_hard_when_selector_set_but_gate_is_off() {
        let error = resolve_event_system_trial_mode(false, Some(OsStr::new("production")))
            .expect_err(
                "selector without the trial gate must be a hard error, never a silent fallback",
            );
        assert!(
            error
                .to_string()
                .contains(MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV)
        );
        assert!(
            error
                .to_string()
                .contains(MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV)
        );
    }

    #[test]
    fn accepts_production_when_gate_is_on() {
        assert_eq!(
            resolve_event_system_trial_mode(true, Some(OsStr::new("production"))).unwrap(),
            Some(EventSystemTrialMode::Production)
        );
    }

    #[test]
    fn accepts_event_disabled_when_gate_is_on() {
        assert_eq!(
            resolve_event_system_trial_mode(true, Some(OsStr::new("event-disabled"))).unwrap(),
            Some(EventSystemTrialMode::EventDisabled)
        );
    }

    #[test]
    fn rejects_invalid_value_as_hard_error_even_with_gate_on() {
        let error = resolve_event_system_trial_mode(true, Some(OsStr::new("bogus")))
            .expect_err("non production/event-disabled value must be a hard error");
        assert!(
            error
                .to_string()
                .contains(MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV)
        );
    }

    #[test]
    fn bypass_enabled_helper_is_true_only_for_event_disabled() {
        assert!(matches!(
            resolve_event_system_trial_mode(true, Some(OsStr::new("event-disabled"))).unwrap(),
            Some(EventSystemTrialMode::EventDisabled)
        ));
        assert!(!matches!(
            resolve_event_system_trial_mode(true, Some(OsStr::new("production"))).unwrap(),
            Some(EventSystemTrialMode::EventDisabled)
        ));
        assert!(!matches!(
            resolve_event_system_trial_mode(true, None).unwrap(),
            Some(EventSystemTrialMode::EventDisabled)
        ));
    }

    #[test]
    fn env_reading_wrapper_defaults_to_none_when_unset() {
        // Exercises the real env-reading wrapper (not just the pure
        // resolver) so a future refactor cannot silently detach it from
        // `std::env::var_os`. Does not mutate the environment, so it needs
        // no serialization guard against other tests in this binary --
        // matching `benchmark_trial_gate_env_reading_wrapper_defaults_to_disabled`'s
        // own precedent.
        if std::env::var_os(MESH_LLM_EVENT_SYSTEM_TRIAL_MODE_ENV).is_none() {
            assert_eq!(event_system_trial_mode().unwrap(), None);
            assert!(!event_system_progress_diagnostic_bypass_enabled().unwrap());
        }
    }
}

#[cfg(test)]
mod benchmark_trial_gate_tests {
    use super::*;

    #[test]
    fn benchmark_trial_gate_defaults_to_disabled_when_unset() {
        assert!(!resolve_benchmark_tune_trial_gate(None).unwrap());
    }

    #[test]
    fn benchmark_trial_gate_accepts_one_as_enabled() {
        assert!(resolve_benchmark_tune_trial_gate(Some(OsStr::new("1"))).unwrap());
    }

    #[test]
    fn benchmark_trial_gate_accepts_zero_as_disabled() {
        assert!(!resolve_benchmark_tune_trial_gate(Some(OsStr::new("0"))).unwrap());
    }

    #[test]
    fn benchmark_trial_gate_rejects_invalid_value_as_hard_error() {
        let error = resolve_benchmark_tune_trial_gate(Some(OsStr::new("yes")))
            .expect_err("non 1/0 value must be a hard error, never a silent fallback");
        assert!(
            error
                .to_string()
                .contains(MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV)
        );
    }

    #[test]
    fn benchmark_trial_gate_env_reading_wrapper_defaults_to_disabled() {
        // The real env-reading wrapper is exercised at all (not just the
        // pure resolver) so a future refactor cannot silently detach it
        // from `std::env::var_os(MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV)`. This
        // does not mutate the environment, so it needs no serialization
        // guard against other tests in this binary.
        if std::env::var_os(MESH_LLM_BENCHMARK_TUNE_TRIAL_ENV).is_none() {
            assert!(!benchmark_tune_trial_enabled().unwrap());
        }
    }
}
