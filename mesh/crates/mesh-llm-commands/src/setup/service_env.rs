//! `service.env` as the Windows service host reads it.
//!
//! systemd loads the file through `EnvironmentFile=` and the macOS runner
//! sources it before `exec serve`. The Windows scheduled task has neither, so
//! `mesh-llm service-host` reads the file itself when it starts and gives the
//! variables to `mesh-llm serve`.
//!
//! It reads the plain `KEY=value` lines the template asks for: blank lines and
//! `#` comments are skipped, and the rest is taken literally, backslashes
//! included, so a Windows path needs no escaping. A value that starts with a
//! quote is what sits inside the matching close, quotes of the other kind
//! included; a value without a leading quote is taken as written, quotes
//! inside it included. Nothing is expanded: a `%NAME%` run is refused rather
//! than passed on unexpanded, a stray `%` passes through. The file may hold
//! a token, so it is read only when just the service user can open it: one
//! another principal can read or replace is refused, not adopted. A line it
//! cannot read stops the service with the line number, never skipped: a node
//! started without a variable the operator wrote (the private mesh to join,
//! say) would quietly run as something else. Errors never quote the line,
//! which may hold a token.
//!
//! `MESH_LLM_SERVE_ARGS` is the service host's own: flags for `serve`, which
//! has no environment variable for `--auto`, `--model` or `--publish`. On
//! Linux and macOS they go in the generated unit or runner instead. Its value
//! is split at whitespace, and a run in double or single quotes stays one
//! argument, so a path with spaces is written `--model "C:\Program
//! Files\m.gguf"`. Backslashes stay literal there too; a quote that is not
//! closed stops the service rather than start `serve` with part of its flags.

use anyhow::{Context, Result, anyhow, bail};
use std::ffi::OsString;
use std::path::Path;

/// Flags the Windows service host adds after `serve`, split at whitespace
/// outside quotes.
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
    // The file may hold a token, so it is trusted only when just the service
    // user can open it: a file another principal can read or replace must not
    // set the service's variables.
    match mesh_llm_config::verify_private_file_path(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error).with_context(|| {
                format!(
                    "{} is not readable by this user alone; refusing to adopt it",
                    path.display()
                )
            });
        }
    }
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
        let value = value.trim();
        if looks_like_expansion(value) {
            bail!("line {number}: `%VAR%` is not expanded by the service; write the value in full");
        }
        if key == SERVE_ARGS_VAR {
            // Quotes around the whole value go only when no other quote is in
            // it: with one inside, the outer quotes are what groups an
            // argument (`"…O'Brien…"`) and split_serve_args reads them.
            let inner = unquote(value).unwrap_or(value);
            let text = if inner.contains(['"', '\'']) {
                value
            } else {
                inner
            };
            let args = split_serve_args(text).ok_or_else(|| {
                anyhow!("line {number}: a quote in {SERVE_ARGS_VAR} is not closed")
            })?;
            serve_args = Some(args);
        } else {
            let value = unquote(value).ok_or_else(|| {
                anyhow!(
                    "line {number}: a value that starts with a quote needs its close at the end"
                )
            })?;
            env.vars.push((key.to_string(), value.to_string()));
        }
    }
    env.serve_args = serve_args.unwrap_or_default();
    Ok(env)
}

/// `MESH_LLM_SERVE_ARGS` as arguments: whitespace separates them, and a run
/// in double or single quotes is kept whole, spaces included, without its
/// quotes. Quoted and unquoted runs that touch make one argument, so
/// `--model="C:\a b\m.gguf"` is one, and `""` is an empty one. Nothing is
/// escaped: a backslash is always literal, so `"C:\models\"` ends at its
/// second quote. `None` when a quote is not closed.
fn split_serve_args(text: &str) -> Option<Vec<OsString>> {
    let mut args = Vec::new();
    let mut current: Option<String> = None;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' | '\'' => {
                let arg = current.get_or_insert_with(String::new);
                loop {
                    match chars.next()? {
                        next if next == c => break,
                        next => arg.push(next),
                    }
                }
            }
            c if c.is_whitespace() => args.extend(current.take().map(OsString::from)),
            c => current.get_or_insert_with(String::new).push(c),
        }
    }
    args.extend(current.map(OsString::from));
    Some(args)
}

/// A `%NAME%` run, what the Windows shell expands in a command line. The
/// name runs to the next `%`, stopped early only by whitespace, a path
/// separator, or a quote, so `%ProgramFiles(x86)%` is caught too. The
/// service expands nothing, so such a value is refused rather than passed
/// on unexpanded; a `%` that does not name a variable that way is literal.
fn looks_like_expansion(value: &str) -> bool {
    for (start, c) in value.char_indices() {
        if c != '%' {
            continue;
        }
        let body = &value[start + 1..];
        let mut end = 0;
        for (offset, c) in body.char_indices() {
            if c == '%' {
                end = offset;
                break;
            }
            if c.is_whitespace() || matches!(c, '\\' | '/' | '"' | '\'') {
                end = offset;
                break;
            }
        }
        if end > 0 && body[end..].starts_with('%') {
            return true;
        }
    }
    false
}

fn is_variable_name(key: &str) -> bool {
    let mut chars = key.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The value as written unless it starts with a quote: then it is what sits
/// inside the matching close, quotes of the other kind included, and `None`
/// when that quote never closes or text follows it. A value without a
/// leading quote is literal, any quote inside it included.
fn unquote(value: &str) -> Option<&str> {
    let quote = match value.chars().next() {
        Some(quote @ ('"' | '\'')) => quote,
        _ => return Some(value),
    };
    let rest = &value[quote.len_utf8()..];
    match rest.find(quote) {
        Some(index) if index + 1 == rest.len() => Some(&rest[..index]),
        _ => None,
    }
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
    fn a_literal_value_with_percent_and_an_apostrophe_is_read_as_written() {
        let env = parse_service_env(
            "MESH_LLM_JOIN_FILE=C:\\tokens\\100%\\invite.token\nMESH_LLM_JOIN=C:\\Users\\O'Brien\\.mesh-llm\\invite.token\nMESH_LLM_SERVE_ARGS=--auto\n",
        )
        .expect("parses");
        assert_eq!(
            vars(&env),
            [
                ("MESH_LLM_JOIN_FILE", "C:\\tokens\\100%\\invite.token"),
                (
                    "MESH_LLM_JOIN",
                    "C:\\Users\\O'Brien\\.mesh-llm\\invite.token"
                ),
            ]
        );
        assert_eq!(env.serve_args, ["--auto"]);
    }

    #[test]
    fn a_quoted_value_keeps_the_other_kind_of_quote_inside_it() {
        for (value, read) in [
            (
                "\"C:\\Users\\O'Brien\\.mesh-llm\\invite.token\"",
                "C:\\Users\\O'Brien\\.mesh-llm\\invite.token",
            ),
            ("'a \"b\"'", "a \"b\""),
            ("\"\"", ""),
            ("plain'quote", "plain'quote"),
        ] {
            let env = parse_service_env(&format!("KEY={value}\n"))
                .unwrap_or_else(|error| panic!("{value}: {error:#}"));
            assert_eq!(vars(&env), [("KEY", read)], "{value}");
        }
    }

    #[test]
    fn a_value_that_looks_like_an_expansion_is_refused() {
        for value in [
            "%USERPROFILE%\\invite.token",
            "a%USERPROFILE%b",
            "%ProgramFiles(x86)%\\mesh",
        ] {
            let error = format!(
                "{:#}",
                parse_service_env(&format!("KEY={value}\n")).unwrap_err()
            );
            assert!(error.contains("not expanded"), "{value}: {error}");
        }
    }

    #[test]
    fn a_leading_quote_left_open_or_followed_by_text_is_an_error() {
        for (contents, line) in [
            ("MESH_LLM_JOIN='secret-token\n", 1),
            ("MESH_LLM_JOIN=\"secret-token\" extra\n", 1),
        ] {
            let error = format!("{:#}", parse_service_env(contents).unwrap_err());
            assert!(
                error.contains(&format!("line {line}")) && error.contains("close"),
                "{contents}: {error}"
            );
            assert!(!error.contains("secret"), "{contents}: {error}");
        }
    }

    #[test]
    fn a_quoted_path_with_spaces_stays_one_argument() {
        let env = parse_service_env(
            "MESH_LLM_SERVE_ARGS=--auto --model \"C:\\Users\\a b\\m.gguf\" --publish\n",
        )
        .expect("parses");
        assert_eq!(
            env.serve_args,
            ["--auto", "--model", "C:\\Users\\a b\\m.gguf", "--publish"]
        );
    }

    #[test]
    fn serve_args_quotes_group_without_escapes() {
        for (value, args) in [
            // Single quotes, and an `=` flag with a quoted part.
            (
                "--model 'C:\\Program Files\\m.gguf' --join-file=\"C:\\a b\\t.token\"",
                &[
                    "--model",
                    "C:\\Program Files\\m.gguf",
                    "--join-file=C:\\a b\\t.token",
                ][..],
            ),
            // A trailing backslash is literal: the quote after it closes.
            (
                "--model-dir \"C:\\my models\\\" --auto",
                &["--model-dir", "C:\\my models\\", "--auto"],
            ),
            // Empty quotes are an empty argument.
            ("--name \"\" --auto ''", &["--name", "", "--auto", ""]),
            // Each kind of quote may hold the other.
            ("--name \"it's\" 'a \"b\"'", &["--name", "it's", "a \"b\""]),
            // Quotes around the whole value, with none inside, are removed
            // first, as for any other variable.
            ("'--auto --publish'", &["--auto", "--publish"]),
            // Outer quotes that hold the other kind stay, grouping the one
            // argument whose path holds an apostrophe.
            (
                "\"--model=C:\\Users\\O'Brien\\my model.gguf\"",
                &["--model=C:\\Users\\O'Brien\\my model.gguf"],
            ),
        ] {
            let env = parse_service_env(&format!("MESH_LLM_SERVE_ARGS={value}\n"))
                .unwrap_or_else(|error| panic!("{value}: {error:#}"));
            assert_eq!(env.serve_args, args, "{value}");
        }
    }

    #[test]
    fn a_quote_left_open_in_serve_args_is_an_error_that_hides_the_value() {
        for contents in [
            "RUST_LOG=info\nMESH_LLM_SERVE_ARGS=--auto --join-file \"C:\\secret dir\\t.token\n",
            "RUST_LOG=info\nMESH_LLM_SERVE_ARGS=--join 'secret-token\n",
            "RUST_LOG=info\nMESH_LLM_SERVE_ARGS=\"--join secret-token\" \"\n",
        ] {
            let error = format!("{:#}", parse_service_env(contents).unwrap_err());
            assert!(
                error.contains("line 2") && error.contains("not closed"),
                "{contents}: {error}"
            );
            assert!(!error.contains("secret"), "{contents}: {error}");
        }
    }

    #[test]
    fn a_line_the_service_cannot_read_is_an_error_that_hides_its_text() {
        for (contents, line) in [
            ("RUST_LOG=info\nsecret-token-without-a-name\n", 2),
            ("export MESH_LLM_JOIN=secret-token\n", 1),
            ("1KEY=secret-token\n", 1),
            ("=secret-token\n", 1),
            ("MESH_LLM_JOIN='secret-token\n", 1),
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

        // Notepad's "UTF-16 LE": not text the service can read. A private
        // file, so the privacy check passes and the content error surfaces.
        mesh_llm_config::create_private_file_if_absent(
            &path,
            &[0xFF, 0xFE, b'A', 0, b'=', 0, b'1', 0],
        )
        .expect("write");
        let error = format!("{:#}", read_service_env(&path).unwrap_err());
        assert!(error.contains("service.env"), "{error}");

        // A directory where the file should be.
        let dir = temp.path().join("dir.env");
        std::fs::create_dir(&dir).expect("dir");
        assert!(read_service_env(&dir).is_err());
    }

    #[test]
    fn a_service_env_others_can_open_is_refused_not_adopted() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("service.env");
        std::fs::write(&path, b"RUST_LOG=info\n").expect("write");
        #[cfg(unix)]
        {
            use std::fs::Permissions;
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, Permissions::from_mode(0o644)).expect("chmod");
        }
        let error = format!("{:#}", read_service_env(&path).unwrap_err());
        assert!(error.contains("not readable by this user alone"), "{error}");
        assert!(!error.contains("RUST_LOG"), "{error}");
    }
}
