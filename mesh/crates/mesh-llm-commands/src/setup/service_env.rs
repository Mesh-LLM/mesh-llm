//! `service.env` as the Windows service host reads it.
//!
//! systemd loads the file through `EnvironmentFile=` and the macOS runner
//! sources it before `exec serve`. The Windows scheduled task has neither, so
//! `mesh-llm service-host` reads the file itself when it starts and gives the
//! variables to `mesh-llm serve`.
//!
//! It reads the plain `KEY=value` lines the template asks for: blank lines and
//! `#` comments are skipped, matching single or double quotes around a value
//! are removed, and the rest is taken literally, backslashes included, so a
//! Windows path needs no escaping. Nothing is expanded, and a value with `%`
//! is refused rather than passed on unexpanded. A line it cannot read stops
//! the service with the line number, never skipped: a node started without a
//! variable the operator wrote (the private mesh to join, say) would quietly
//! run as something else. Errors never quote the line, which may hold a token.
//!
//! `MESH_LLM_SERVE_ARGS` is the service host's own: flags for `serve`, which
//! has no environment variable for `--auto`, `--model` or `--publish`. On
//! Linux and macOS they go in the generated unit or runner instead.

use anyhow::{Context, Result, anyhow, bail};
use std::ffi::OsString;
use std::path::Path;

/// Flags the Windows service host adds after `serve`, split at whitespace.
pub(crate) const SERVE_ARGS_VAR: &str = "MESH_LLM_SERVE_ARGS";

/// What `service.env` asks of the Windows service.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ServiceEnv {
    /// Variables for `serve`, in file order; a later one wins.
    pub(crate) vars: Vec<(String, String)>,
    /// Flags added after `serve`.
    // Only the Windows service host runs `serve` with them.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) serve_args: Vec<OsString>,
}

impl ServiceEnv {
    /// The variable names, for the log: values may be secrets.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for (name, _) in &self.vars {
            if !names.contains(&name.as_str()) {
                names.push(name);
            }
        }
        names
    }
}

/// Reads `path`. A missing file asks for nothing; one that cannot be read or
/// has a line that is not an assignment is an error.
pub(crate) fn read_service_env(path: &Path) -> Result<ServiceEnv> {
    let contents = match std::fs::read_to_string(path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ServiceEnv::default());
        }
        Err(error) => {
            return Err(error)
                .with_context(|| format!("read {} (it must be UTF-8 text)", path.display()));
        }
    };
    parse_service_env(&contents).with_context(|| format!("read {}", path.display()))
}

pub(crate) fn parse_service_env(contents: &str) -> Result<ServiceEnv> {
    let contents = contents.strip_prefix('\u{feff}').unwrap_or(contents);
    let mut env = ServiceEnv::default();
    let mut serve_args = None;
    for (index, line) in contents.lines().enumerate() {
        let number = index + 1;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            bail!("line {number} is not a KEY=value assignment");
        };
        let key = key.trim();
        if !is_variable_name(key) {
            bail!("line {number} is not a KEY=value assignment");
        }
        let value = unquote(value.trim())
            .ok_or_else(|| anyhow!("line {number}: quotes inside a value are not read"))?;
        if value.contains('%') {
            bail!("line {number}: `%` is not expanded by the service; write the value in full");
        }
        if key == SERVE_ARGS_VAR {
            serve_args = Some(value.to_string());
        } else {
            env.vars.push((key.to_string(), value.to_string()));
        }
    }
    env.serve_args = serve_args
        .unwrap_or_default()
        .split_whitespace()
        .map(OsString::from)
        .collect();
    Ok(env)
}

fn is_variable_name(key: &str) -> bool {
    let mut chars = key.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The value without matching outer quotes; `None` when a quote is left
/// inside it, which a shell or systemd would read in ways this does not.
fn unquote(value: &str) -> Option<&str> {
    let inner = ['"', '\'']
        .into_iter()
        .find_map(|quote| {
            value
                .strip_prefix(quote)
                .and_then(|rest| rest.strip_suffix(quote))
        })
        .unwrap_or(value);
    (!inner.contains(['"', '\''])).then_some(inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(env: &ServiceEnv) -> Vec<(&str, &str)> {
        env.vars
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect()
    }

    #[test]
    fn the_template_asks_for_nothing() {
        let env = parse_service_env(&super::super::service_templates::render_service_env_file())
            .expect("the template parses");
        assert_eq!(env, ServiceEnv::default());
    }

    #[test]
    fn assignments_are_read_literally() {
        let env = parse_service_env(
            "\u{feff}# comment\r\n\r\nRUST_LOG=mesh_inference=debug\r\n  MESH_LLM_JOIN_FILE = 'C:\\Users\\me\\.mesh-llm\\invite.token'\r\nEMPTY=\nQUOTED=\"a b\"\nRUST_LOG=info\n",
        )
        .expect("parses");
        assert_eq!(
            vars(&env),
            [
                ("RUST_LOG", "mesh_inference=debug"),
                (
                    "MESH_LLM_JOIN_FILE",
                    "C:\\Users\\me\\.mesh-llm\\invite.token"
                ),
                ("EMPTY", ""),
                ("QUOTED", "a b"),
                ("RUST_LOG", "info"),
            ]
        );
        assert!(env.serve_args.is_empty());
    }

    #[test]
    fn serve_args_are_split_and_kept_out_of_the_environment() {
        let env = parse_service_env(
            "MESH_LLM_SERVE_ARGS=--publish\nMESH_LLM_SERVE_ARGS=\"--auto  --model\tQwen3-8B-Q4_K_M\"\n",
        )
        .expect("parses");
        assert_eq!(env.serve_args, ["--auto", "--model", "Qwen3-8B-Q4_K_M"]);
        assert!(env.vars.is_empty());
    }

    #[test]
    fn a_line_the_service_cannot_read_is_an_error_that_hides_its_text() {
        for (contents, line) in [
            ("RUST_LOG=info\nsecret-token-without-a-name\n", 2),
            ("export MESH_LLM_JOIN=secret-token\n", 1),
            ("1KEY=secret-token\n", 1),
            ("=secret-token\n", 1),
            ("MESH_LLM_JOIN='secret-token\n", 1),
            ("MESH_LLM_JOIN=secret'\"token\n", 1),
            ("MESH_LLM_JOIN_FILE=%USERPROFILE%\\secret-token\n", 1),
        ] {
            let error = format!("{:#}", parse_service_env(contents).unwrap_err());
            assert!(
                error.contains(&format!("line {line}")),
                "{contents}: {error}"
            );
            assert!(!error.contains("secret"), "{contents}: {error}");
        }
    }

    #[test]
    fn a_missing_file_asks_for_nothing_and_an_unreadable_one_is_an_error() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("service.env");
        assert_eq!(read_service_env(&path).unwrap(), ServiceEnv::default());

        // Notepad's "UTF-16 LE": not text the service can read.
        std::fs::write(&path, [0xFF, 0xFE, b'A', 0, b'=', 0, b'1', 0]).expect("write");
        let error = format!("{:#}", read_service_env(&path).unwrap_err());
        assert!(error.contains("service.env"), "{error}");

        // A directory where the file should be.
        let dir = temp.path().join("dir.env");
        std::fs::create_dir(&dir).expect("dir");
        assert!(read_service_env(&dir).is_err());
    }
}
