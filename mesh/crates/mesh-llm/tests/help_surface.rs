//! End-to-end checks for the built-in help surfaces: the long/short flag
//! split and the `help` subcommand must agree on which template they serve.

use std::path::Path;
use std::process::Command;

/// The binary writes HOME-dependent cache warnings to stderr before the
/// help pre-scan runs, and a clean build environment may have no usable
/// HOME at all. Pin the child to a temp home (and strip MeshLLM's own
/// variables, whose values in the builder's environment are arbitrary) so
/// the stderr-emptiness assertions below test our contract, not the
/// build account's home directory.
///
/// `HF_HUB_CACHE` and `HF_XET_CACHE` choose the download caches ahead of
/// that home, so both are pinned inside it too: an inherited value is as
/// arbitrary as an inherited HOME.
///
/// A keyed build (release binaries carry a compile-time analytics key)
/// also prints the first-run analytics disclosure to stderr; a fresh
/// temp home has never shown it. Opt the child out explicitly so the
/// assertions hold for keyed and keyless builds alike.
fn run(args: &[&str]) -> (String, String, bool) {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    run_in_home(temp.path(), args)
}

fn run_in_home(home: &Path, args: &[&str]) -> (String, String, bool) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-llm"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("MESH_LLM_") {
            command.env_remove(key);
        }
    }
    let output = command
        .args(args)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("HF_HUB_CACHE", home.join("hf-hub-cache"))
        .env("HF_XET_CACHE", home.join("hf-xet-cache"))
        .env("MESH_LLM_ANALYTICS", "0")
        .output()
        .expect("mesh-llm command should run");
    let stdout = String::from_utf8(output.stdout).expect("stdout should be utf-8");
    let stderr = String::from_utf8(output.stderr).expect("stderr should be utf-8");
    (stdout, stderr, output.status.success())
}

/// The last `chars` characters of `s`, on char boundaries, for bounded
/// failure messages.
fn tail(s: &str, chars: usize) -> String {
    let skip = s.chars().count().saturating_sub(chars);
    s.chars().skip(skip).collect()
}

#[test]
fn long_help_flag_matches_the_help_subcommand() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let (long_flag_out, long_flag_err, long_flag_ok) = run_in_home(temp.path(), &["--help"]);
    let (help_out, help_err, help_ok) = run_in_home(temp.path(), &["help"]);
    let (help_flag_out, help_flag_err, help_flag_ok) =
        run_in_home(temp.path(), &["help", "--help"]);

    assert!(long_flag_ok, "`--help` must exit 0");
    assert!(help_ok, "the `help` subcommand must exit 0");
    assert!(help_flag_ok, "`help --help` must exit 0");
    assert!(
        long_flag_err.is_empty() && help_err.is_empty() && help_flag_err.is_empty(),
        "help belongs on stdout, got stderr: {long_flag_err:?} / {help_err:?} / {help_flag_err:?}"
    );
    assert_eq!(
        long_flag_out, help_out,
        "`--help` and the `help` subcommand must render the same long help"
    );
    assert_eq!(
        long_flag_out, help_flag_out,
        "`--help` and `help --help` must render the same long help"
    );
    assert!(
        long_flag_out.contains("see a summary with '-h'"),
        "long help advertises the short summary, got: {}",
        tail(&long_flag_out, 400)
    );
}

#[test]
fn short_help_flag_keeps_the_compact_template() {
    let (out, err, ok) = run(&["-h"]);
    assert!(ok, "-h must exit 0");
    assert!(
        err.is_empty(),
        "help belongs on stdout, got stderr: {err:?}"
    );
    assert!(
        out.contains("see more with '--help'"),
        "short help points at the long form, got tail: {}",
        tail(&out, 400)
    );
    assert!(
        !out.contains("see a summary with '-h'"),
        "short help must not carry the long-form footer"
    );
}

#[test]
fn long_help_omits_internal_redaction_invariants() {
    // `--help-advanced` un-hides hidden arguments and renders their long
    // help, so it is the surface a re-added invariant would leak through
    // first; `--help` covers the visible arguments.
    for surface in [&["--help"][..], &["--help-advanced"][..]] {
        let (out, err, ok) = run(surface);
        assert!(ok, "{surface:?} must exit 0");
        assert!(
            err.is_empty(),
            "{surface:?} help belongs on stdout, got stderr: {err:?}"
        );
        // The hidden flag renders only on this surface; without it the
        // check below would pass with nothing checked.
        if surface[0] == "--help-advanced" {
            assert!(
                out.contains("--relay-auth"),
                "`--help-advanced` must still list `--relay-auth`"
            );
        }
        assert!(
            !out.contains("suggestion_redaction") && !out.contains("parser::"),
            "internal module invariants must not render in {surface:?}, got: {out:?}"
        );
    }
}
