//! The plugin store and config file the setup-installed service reads.
//!
//! systemd, launchd and the Windows scheduled task start the node with the
//! service's own environment, not the shell that ran setup:
//! `MESH_LLM_PLUGIN_DIR` and `MESH_LLM_CONFIG` come from `service.env` (the
//! saved user and system variables on Windows), and without them the node uses
//! the default store and config. Setup installs the default plugins there when
//! it also installs the service, so the node it starts finds them.
use super::SetupPlatform;
use super::service_paths::{ServiceInstallContext, ServicePaths};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

const PLUGIN_DIR_VAR: &str = "MESH_LLM_PLUGIN_DIR";
const CONFIG_VAR: &str = "MESH_LLM_CONFIG";

/// The plugin store root of the service `context` describes.
pub(crate) fn service_plugin_store(context: &ServiceInstallContext) -> Result<PathBuf> {
    service_plugin_store_with(context, &registry_environment_value(PLUGIN_DIR_VAR))
}

/// The config file of the service `context` describes.
pub(crate) fn service_config_file(context: &ServiceInstallContext) -> Result<PathBuf> {
    Ok(
        service_env_path(context, CONFIG_VAR, &registry_environment_value(CONFIG_VAR))?
            .unwrap_or_else(|| context.home_dir.join(".mesh-llm").join("config.toml")),
    )
}

/// [`service_plugin_store`] with the registry lookup (the Windows source of
/// the service's environment) supplied, so tests need no registry.
fn service_plugin_store_with(
    context: &ServiceInstallContext,
    registry_value: &dyn Fn(&str) -> Result<Option<String>>,
) -> Result<PathBuf> {
    Ok(service_env_path(context, PLUGIN_DIR_VAR, registry_value)?
        .unwrap_or_else(|| default_plugin_store(&context.home_dir)))
}

/// The path the service's environment sets `var` to, if it does. systemd
/// (`WorkingDirectory=%h`), launchd (`WorkingDirectory`) and the Windows task
/// (started in the home directory) run the node in the home directory, so a
/// relative value names a path there, wherever setup itself runs.
fn service_env_path(
    context: &ServiceInstallContext,
    var: &str,
    registry_value: &dyn Fn(&str) -> Result<Option<String>>,
) -> Result<Option<PathBuf>> {
    let configured = if context.platform == SetupPlatform::Windows {
        windows_env_path(registry_value)?
    } else {
        let env_file = ServicePaths::from_context(context).service_env_file;
        match std::fs::read_to_string(&env_file) {
            Ok(contents) => env_path_from_env_file(&contents, context.platform, var)
                .with_context(|| format!("read {var} from {}", env_file.display()))?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return Err(error).with_context(|| format!("read {}", env_file.display()));
            }
        }
    };
    Ok(configured.map(|path| context.home_dir.join(path)))
}

/// Registry keys holding the environment the Windows scheduled task starts
/// with, the user's before the system's: Task Scheduler gives the task the
/// saved variables, not those of the shell that ran setup, and
/// `service-host` reads no env file.
const WINDOWS_ENVIRONMENT_KEYS: [&str; 2] = [
    r"HKCU\Environment",
    r"HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
];

fn windows_env_path(
    registry_value: &dyn Fn(&str) -> Result<Option<String>>,
) -> Result<Option<PathBuf>> {
    for key in WINDOWS_ENVIRONMENT_KEYS {
        // The first key that saves the variable decides; an empty value
        // counts as unset, as it does for the node.
        if let Some(value) = registry_value(key)? {
            return Ok((!value.is_empty()).then(|| PathBuf::from(value)));
        }
    }
    Ok(None)
}

/// A reader of `var` as saved under a registry key, with `reg query`.
fn registry_environment_value(var: &'static str) -> impl Fn(&str) -> Result<Option<String>> {
    move |key| registry_value(key, var)
}

fn registry_value(key: &str, var: &str) -> Result<Option<String>> {
    let output = std::process::Command::new("reg")
        .args(["query", key, "/v", var])
        .output()
        .with_context(|| format!("run `reg query` for the service's {var}"))?;
    // `reg query` exits 1 when the value (or key) is absent.
    if !output.status.success() {
        return Ok(None);
    }
    parse_reg_query(&String::from_utf8_lossy(&output.stdout), var)
        .with_context(|| format!("read {var} from {key}"))
}

/// The value line of `reg query KEY /v NAME`:
/// `    MESH_LLM_PLUGIN_DIR    REG_SZ    D:\plugins`. A `REG_EXPAND_SZ`
/// value with `%VAR%` is an error rather than a guess at what the task
/// expands it to.
fn parse_reg_query(output: &str, var: &str) -> Result<Option<String>> {
    for line in output.lines() {
        let rest = line.trim_start();
        let Some(rest) = rest
            .get(..var.len())
            .filter(|name| name.eq_ignore_ascii_case(var))
            .map(|_| &rest[var.len()..])
        else {
            continue;
        };
        if !rest.starts_with([' ', '\t']) {
            continue;
        }
        let rest = rest.trim_start();
        let (kind, value) = rest.split_once([' ', '\t']).unwrap_or((rest, ""));
        let value = value.trim();
        if kind != "REG_SZ" && kind != "REG_EXPAND_SZ" {
            bail!("{var} is saved as {kind}, not text");
        }
        if value.contains('%') {
            bail!("{var} contains `%` ({value}); setup does not guess how the task expands it");
        }
        return Ok(Some(value.to_string()));
    }
    Ok(None)
}

/// What the node uses when nothing sets `MESH_LLM_PLUGIN_DIR`, as
/// `mesh_llm_plugin_manager::default_store_root` computes it.
fn default_plugin_store(home_dir: &Path) -> PathBuf {
    home_dir.join(".mesh-llm").join("plugins")
}

/// `var` from a `service.env` of plain `KEY=value` lines,
/// the format its template asks for. The last assignment wins; an empty
/// value counts as unset, as it does for the node. Matching quotes around
/// the value are removed, as systemd and the launchd runner's shell do.
///
/// The two readers differ past that: systemd's `EnvironmentFile=` treats
/// `$` literally, while the macOS runner sources the file with bash, which
/// expands variables, command substitutions and a leading `~` outside single
/// quotes. Both process backslash escapes and join adjacent quoted parts. A
/// value whose meaning depends on any of this is an error rather than a
/// guess, so setup never installs into a store the service does not read.
fn env_path_from_env_file(
    contents: &str,
    platform: SetupPlatform,
    var: &str,
) -> Result<Option<PathBuf>> {
    let mut value = None;
    for line in contents.lines() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        // The macOS runner sources the file with bash, where `export` plus
        // any whitespace precedes an assignment. systemd has no such word:
        // `export KEY=value` there sets a variable named `export KEY`, which
        // the node never reads, so the store is the default one.
        let line = match line.strip_prefix("export") {
            Some(rest) if platform == SetupPlatform::MacOs && rest.starts_with([' ', '\t']) => {
                rest.trim_start()
            }
            _ => line,
        };
        let Some((key, raw)) = line.split_once('=') else {
            continue;
        };
        if key == var {
            value = Some(raw);
        }
    }
    let Some(raw) = value else {
        return Ok(None);
    };
    let (inner, quoting) = unquote(raw);
    if !value_is_literal(inner, quoting, platform) {
        bail!(
            "the service reads `{var}={raw}` in a way setup does not reproduce; \
             set it to an absolute path, plain or in single quotes, without variables, `~`, backslashes or other shell syntax"
        );
    }
    Ok(Some(inner)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from))
}

#[cfg(test)]
fn plugin_dir_from_env_file(contents: &str, platform: SetupPlatform) -> Result<Option<PathBuf>> {
    env_path_from_env_file(contents, platform, PLUGIN_DIR_VAR)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Quoting {
    None,
    Single,
    Double,
}

fn unquote(value: &str) -> (&str, Quoting) {
    for (quote, quoting) in [('"', Quoting::Double), ('\'', Quoting::Single)] {
        if let Some(inner) = value
            .strip_prefix(quote)
            .and_then(|rest| rest.strip_suffix(quote))
        {
            return (inner, quoting);
        }
    }
    (value, Quoting::None)
}

/// Whether the service reads `inner` as exactly these characters. Anything
/// that is not plainly literal for that reader is refused, not interpreted:
/// a quote inside the value (mixed quoting such as `'/a/'"$USER"`), an
/// unquoted value with characters a shell or systemd treats specially, and,
/// outside single quotes, backslashes and (for the macOS runner's bash) `$`
/// and backticks.
fn value_is_literal(inner: &str, quoting: Quoting, platform: SetupPlatform) -> bool {
    if inner.contains('\'') || inner.contains('"') {
        return false;
    }
    match quoting {
        Quoting::Single => true,
        Quoting::Double => {
            !inner.contains('\\')
                && (platform != SetupPlatform::MacOs
                    || !(inner.contains('$') || inner.contains('`')))
        }
        Quoting::None => inner
            .chars()
            .all(|c| c.is_alphanumeric() || "/._-+:@%,=".contains(c)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context(platform: SetupPlatform, root: &Path) -> ServiceInstallContext {
        ServiceInstallContext {
            platform,
            home_dir: root.join("home"),
            config_root: root.join("config"),
            local_data_root: root.join("local"),
            binary_path: root.join("bin/mesh-llm"),
            user_id: String::new(),
            start_service: true,
        }
    }

    fn write_env(context: &ServiceInstallContext, contents: &str) {
        let path = ServicePaths::from_context(context).service_env_file;
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, contents).unwrap();
    }

    #[test]
    fn the_service_env_file_names_the_store() {
        let temp = tempfile::tempdir().unwrap();
        // Absolute on the host running the test (a Windows host has no
        // drive-less absolute paths), as it is on the service's host; single
        // quotes keep a Windows host's backslashes literal.
        let store = temp.path().join("srv").join("plugins");
        for platform in [SetupPlatform::Linux, SetupPlatform::MacOs] {
            let context = context(platform, temp.path());
            write_env(
                &context,
                &format!(
                    "# MESH_LLM_PLUGIN_DIR=/commented\nRUST_LOG=info\nMESH_LLM_PLUGIN_DIR='{}'\n",
                    store.display()
                ),
            );
            assert_eq!(service_plugin_store(&context).unwrap(), store.clone());
        }
    }

    /// The witness setting goes to the config the service reads, which
    /// `service.env` can move, not to the invoking shell's.
    #[test]
    fn the_service_env_file_names_the_config() {
        let temp = tempfile::tempdir().unwrap();
        let context = context(SetupPlatform::Linux, temp.path());
        let default = temp.path().join("home/.mesh-llm/config.toml");
        assert_eq!(service_config_file(&context).unwrap(), default);
        let custom = temp.path().join("srv").join("node.toml");
        write_env(
            &context,
            &format!(
                "MESH_LLM_PLUGIN_DIR=/p\nMESH_LLM_CONFIG='{}'\n",
                custom.display()
            ),
        );
        assert_eq!(service_config_file(&context).unwrap(), custom);
        write_env(&context, "MESH_LLM_CONFIG=node.toml\n");
        assert_eq!(
            service_config_file(&context).unwrap(),
            temp.path().join("home/node.toml")
        );
    }

    #[test]
    fn without_a_setting_the_service_uses_the_default_store() {
        let temp = tempfile::tempdir().unwrap();
        let context = context(SetupPlatform::Linux, temp.path());
        let default = temp.path().join("home/.mesh-llm/plugins");
        // No service.env yet: setup writes the template later.
        assert_eq!(service_plugin_store(&context).unwrap(), default);
        // An empty value, as from a line that clears it, is unset.
        write_env(&context, "MESH_LLM_PLUGIN_DIR=/old\nMESH_LLM_PLUGIN_DIR=\n");
        assert_eq!(service_plugin_store(&context).unwrap(), default);
    }

    /// The service runs in the home directory, so a relative value is a
    /// store there, not under the directory setup was started from.
    #[test]
    fn a_relative_value_names_a_store_in_the_service_home() {
        let temp = tempfile::tempdir().unwrap();
        for platform in [SetupPlatform::Linux, SetupPlatform::MacOs] {
            let context = context(platform, temp.path());
            write_env(&context, "MESH_LLM_PLUGIN_DIR=plugins\n");
            assert_eq!(
                service_plugin_store(&context).unwrap(),
                temp.path().join("home/plugins"),
                "{platform:?}"
            );
        }
    }

    /// macOS sources the file with bash (`export` plus any whitespace);
    /// systemd has no `export` and reads that line as another variable.
    #[test]
    fn export_is_read_as_the_platform_reads_it() {
        let temp = tempfile::tempdir().unwrap();
        let store = temp.path().join("srv").join("plugins");
        let line = format!("export\tMESH_LLM_PLUGIN_DIR='{}'\n", store.display());
        let mac = context(SetupPlatform::MacOs, temp.path());
        write_env(&mac, &line);
        assert_eq!(service_plugin_store(&mac).unwrap(), store);
        let linux = context(SetupPlatform::Linux, temp.path());
        write_env(&linux, &line);
        assert_eq!(
            service_plugin_store(&linux).unwrap(),
            temp.path().join("home/.mesh-llm/plugins")
        );
    }

    fn saved<'a>(
        user: Option<&'a str>,
        system: Option<&'a str>,
    ) -> impl Fn(&str) -> Result<Option<String>> + 'a {
        move |key| {
            let value = if key.starts_with("HKCU") {
                user
            } else {
                system
            };
            Ok(value.map(str::to_string))
        }
    }

    #[test]
    fn windows_reads_the_saved_environment_not_the_invoking_shell() {
        let temp = tempfile::tempdir().unwrap();
        let context = context(SetupPlatform::Windows, temp.path());
        let default = context.home_dir.join(".mesh-llm/plugins");
        // Host-absolute, so a non-Windows host also reads them as absolute.
        let user = temp.path().join("user-plugins");
        let system = temp.path().join("system-plugins");
        let (user_s, system_s) = (user.to_str().unwrap(), system.to_str().unwrap());
        let store =
            |user, system| service_plugin_store_with(&context, &saved(user, system)).unwrap();
        assert_eq!(store(None, None), default);
        assert_eq!(store(Some(user_s), None), user);
        assert_eq!(store(None, Some(system_s)), system);
        // The user's variable shadows the system's, even when empty.
        assert_eq!(store(Some(user_s), Some(system_s)), user);
        assert_eq!(store(Some(""), Some(system_s)), default);
        // A relative value names a store under the task's home directory.
        assert_eq!(
            store(Some("stores/p"), None),
            context.home_dir.join("stores/p")
        );
    }

    #[test]
    fn reg_query_output_is_read_as_the_task_sees_it() {
        let out = "\r\nHKEY_CURRENT_USER\\Environment\r\n    MESH_LLM_PLUGIN_DIR    REG_SZ    D:\\my plugins\r\n\r\n";
        assert_eq!(
            parse_reg_query(out, PLUGIN_DIR_VAR).unwrap().as_deref(),
            Some("D:\\my plugins")
        );
        assert_eq!(
            parse_reg_query("    Path    REG_SZ    C:\\x\r\n", PLUGIN_DIR_VAR).unwrap(),
            None
        );
        let expand = "    MESH_LLM_PLUGIN_DIR    REG_EXPAND_SZ    %USERPROFILE%\\p\r\n";
        assert!(parse_reg_query(expand, PLUGIN_DIR_VAR).is_err());
        let dword = "    MESH_LLM_PLUGIN_DIR    REG_DWORD    0x1\r\n";
        assert!(parse_reg_query(dword, PLUGIN_DIR_VAR).is_err());
    }

    #[test]
    fn env_file_values_parse_as_the_service_reads_them() {
        for platform in [SetupPlatform::Linux, SetupPlatform::MacOs] {
            let parse = |contents| plugin_dir_from_env_file(contents, platform).unwrap();
            // `export` is bash's, so only the macOS runner reads it.
            assert_eq!(
                parse("export MESH_LLM_PLUGIN_DIR='/a b'\n"),
                (platform == SetupPlatform::MacOs).then(|| PathBuf::from("/a b"))
            );
            assert_eq!(
                parse("  MESH_LLM_PLUGIN_DIR=/x\nOTHER=/y\n"),
                Some(PathBuf::from("/x"))
            );
            assert_eq!(parse("MESH_LLM_PLUGIN_DIRS=/y\n"), None);
            // Single quotes keep everything literal for both readers.
            assert_eq!(
                parse("MESH_LLM_PLUGIN_DIR='$HOME/p'\n"),
                Some(PathBuf::from("$HOME/p"))
            );
            // Both readers process backslash escapes.
            assert!(plugin_dir_from_env_file("MESH_LLM_PLUGIN_DIR=/a\\ b\n", platform).is_err());
        }
    }

    /// systemd keeps `$` and `~` literally; the macOS runner's bash expands
    /// them, so setup reports the value instead of installing elsewhere.
    #[test]
    fn values_the_macos_runner_expands_are_reported() {
        for contents in [
            "MESH_LLM_PLUGIN_DIR=\"$HOME/custom-plugins\"\n",
            "MESH_LLM_PLUGIN_DIR=${HOME}/p\n",
            "MESH_LLM_PLUGIN_DIR=`pwd`/p\n",
            "MESH_LLM_PLUGIN_DIR=~/p\n",
        ] {
            let error = plugin_dir_from_env_file(contents, SetupPlatform::MacOs).unwrap_err();
            assert!(
                error.to_string().contains("absolute path"),
                "{contents}: {error}"
            );
        }
        // Mixed quoting: bash reads `/tmp/<user>/plugins`, so neither the
        // outer quotes nor the text between them is the value.
        for platform in [SetupPlatform::Linux, SetupPlatform::MacOs] {
            for contents in [
                "MESH_LLM_PLUGIN_DIR='/tmp/'\"$USER\"'/plugins'\n",
                "MESH_LLM_PLUGIN_DIR=\"/tmp/\"'x'\"/p\"\n",
                "MESH_LLM_PLUGIN_DIR=/tmp/'x'/p\n",
                "MESH_LLM_PLUGIN_DIR=/a b\n",
                "MESH_LLM_PLUGIN_DIR=/a;b\n",
            ] {
                assert!(
                    plugin_dir_from_env_file(contents, platform).is_err(),
                    "{platform:?}: {contents}"
                );
            }
        }
        assert_eq!(
            plugin_dir_from_env_file("MESH_LLM_PLUGIN_DIR=\"$HOME/p\"\n", SetupPlatform::Linux)
                .unwrap(),
            Some(PathBuf::from("$HOME/p"))
        );
        assert_eq!(
            plugin_dir_from_env_file("MESH_LLM_PLUGIN_DIR=\"~/p\"\n", SetupPlatform::MacOs)
                .unwrap(),
            Some(PathBuf::from("~/p"))
        );
    }

    #[test]
    fn an_unreadable_value_fails_the_lookup() {
        let temp = tempfile::tempdir().unwrap();
        let context = context(SetupPlatform::MacOs, temp.path());
        write_env(&context, "MESH_LLM_PLUGIN_DIR=$HOME/p\n");
        let error = format!("{:#}", service_plugin_store(&context).unwrap_err());
        assert!(error.contains("service.env"), "{error}");
    }
}
