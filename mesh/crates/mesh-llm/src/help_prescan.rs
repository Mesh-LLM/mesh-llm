//! The early help pre-scan. Before clap parses anything, raw argv is
//! matched against the conventional help shapes (the bare `-h`/`--help`
//! flags, the runtime surface help forms, and `--help-advanced`) so the
//! matching template is rendered exactly once and the process exits
//! before any command logic runs.

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::Path;

use clap::CommandFactory;

pub(crate) fn maybe_print_binary_help(args: &[OsString]) -> bool {
    match binary_help_request(args.iter().cloned()) {
        Some(BinaryHelpForm::Short) => {
            binary_help_command(args).print_help().ok();
            return true;
        }
        Some(BinaryHelpForm::Long) => {
            binary_help_command(args).print_long_help().ok();
            return true;
        }
        None => {}
    }
    if let Some(surface) = runtime_surface_help_request(args.iter().cloned()) {
        let mut out = mesh_llm_events::console_out();
        let _ = write!(
            out,
            "{}",
            mesh_llm_cli::parser::runtime_surface_help(surface)
        );
        return true;
    }
    if args.iter().any(|arg| arg == "--help-advanced") {
        print_advanced_help(args);
        return true;
    }
    false
}

/// Whether the pre-scan answers these arguments with help instead of letting
/// any command dispatch run.
///
/// This is the printing counterpart's selection rule spelled out as a pure
/// predicate: a dispatcher that answers a command earlier than
/// [`maybe_print_binary_help`] (the completion script, which a shell profile
/// sources on every startup) must defer to it. Deciding from the parsed flags
/// alone drifts from the pre-scan, which matches raw tokens: `--plugin-arg`
/// can consume `-h` or `--help-advanced` as a value, and help still wins.
pub(crate) fn claims_help_request(args: &[OsString]) -> bool {
    binary_help_request(args.iter().cloned()).is_some()
        || runtime_surface_help_request(args.iter().cloned()).is_some()
        || args.iter().any(|arg| arg == "--help-advanced")
}

/// The command the pre-scan renders from, with the `Usage:` program name
/// derived from argv[0]'s file name the same way clap does when it
/// parses (clap_builder `command.rs`, `try_get_matches_from_mut`). The
/// native `help` subcommand shows the invoked file name — `mesh-llm.exe`
/// on Windows — so the pre-scan must match it or its help differs from
/// clap's on every platform whose executable name carries an extension.
/// A non-UTF-8 file name is skipped, exactly as clap skips it.
fn binary_help_command(args: &[OsString]) -> clap::Command {
    let mut command = mesh_llm_cli::Cli::command();
    if let Some(name) = args
        .first()
        .map(Path::new)
        .and_then(Path::file_name)
        .and_then(OsStr::to_str)
    {
        command = command.bin_name(name);
    }
    command
}

/// Which built-in help template an early help request serves. `--help`
/// serves the long template, matching clap's own convention for these
/// exact argv shapes; `-h`, a bare invocation, and `help -h` stay short.
/// Broader requests are not claimed here: `serve --help` and
/// `--help-advanced` are separate checks in [`maybe_print_binary_help`]
/// and take precedence.
enum BinaryHelpForm {
    Short,
    Long,
}

fn binary_help_request<I>(args: I) -> Option<BinaryHelpForm>
where
    I: IntoIterator<Item = std::ffi::OsString>,
{
    let args: Vec<_> = args.into_iter().collect();
    match args.as_slice() {
        [_program] => Some(BinaryHelpForm::Short),
        [_program, arg] => binary_help_form_for_flag(arg),
        [_program, help, arg] if help == "help" => binary_help_form_for_flag(arg),
        _ => None,
    }
}

fn binary_help_form_for_flag(arg: &OsStr) -> Option<BinaryHelpForm> {
    if arg == "--help" {
        Some(BinaryHelpForm::Long)
    } else if arg == "-h" {
        Some(BinaryHelpForm::Short)
    } else {
        None
    }
}

fn runtime_surface_help_request<I>(args: I) -> Option<mesh_llm_cli::RuntimeSurface>
where
    I: IntoIterator<Item = std::ffi::OsString>,
{
    let args: Vec<_> = args.into_iter().collect();
    let has_help_flag = args.iter().any(|arg| arg == "--help" || arg == "-h");

    let value_taking_options = mesh_llm_cli::parser::value_taking_option_names();
    let is_value_taking_option =
        |argument: &str| value_taking_options.iter().any(|option| option == argument);

    let mut positional: Vec<&str> = Vec::new();
    let mut skip_next = false;
    for arg in args.iter().skip(1).filter_map(|arg| arg.to_str()) {
        if skip_next {
            skip_next = false;
            continue;
        }
        if let Some((option, _value)) = arg.split_once('=')
            && is_value_taking_option(option)
        {
            continue;
        }
        if is_value_taking_option(arg) {
            skip_next = true;
            continue;
        }
        if arg.starts_with('-') {
            continue;
        }
        positional.push(arg);
    }

    match positional.as_slice() {
        ["help", "serve", ..] => Some(mesh_llm_cli::RuntimeSurface::Serve),
        ["help", "client", ..] => Some(mesh_llm_cli::RuntimeSurface::Client),
        ["serve", ..] if has_help_flag => Some(mesh_llm_cli::RuntimeSurface::Serve),
        ["client", ..] if has_help_flag => Some(mesh_llm_cli::RuntimeSurface::Client),
        [] if has_help_flag => mesh_llm_cli::normalize_runtime_surface_args(args).explicit_surface,
        _ => None,
    }
}

fn print_advanced_help(args: &[OsString]) {
    let mut out = mesh_llm_events::console_out();
    let _ = write!(out, "{}", advanced_help_text(args));
    let _ = write!(out, "{}", mesh_llm_cli::parser::logging_help());
}

fn advanced_help_text(args: &[OsString]) -> String {
    let mut command = binary_help_command(args);
    let args: Vec<clap::Id> = command
        .get_arguments()
        .map(|arg| arg.get_id().clone())
        .collect();
    for id in args {
        command = command.mut_arg(id, |arg| arg.hide(false));
    }
    let subcommands: Vec<String> = command
        .get_subcommands()
        .map(|subcommand| subcommand.get_name().to_string())
        .collect();
    for name in subcommands {
        command = command.mut_subcommand(name, |subcommand| subcommand.hide(false));
    }
    let mut bytes = Vec::new();
    command.write_long_help(&mut bytes).ok();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::{
        BinaryHelpForm, binary_help_command, binary_help_request, claims_help_request,
        runtime_surface_help_request,
    };
    use std::ffi::OsString;

    #[test]
    fn binary_help_command_names_the_program_like_clap_does() {
        // clap derives the Usage: program name from argv[0]'s file name,
        // extension included; the pre-scan must render the same name or
        // its help differs from clap's native help on Windows.
        let command = binary_help_command(&[OsString::from("/build/target/debug/mesh-llm.exe")]);
        assert_eq!(command.get_bin_name(), Some("mesh-llm.exe"));
        let command = binary_help_command(&[OsString::from("./target/debug/mesh-llm")]);
        assert_eq!(command.get_bin_name(), Some("mesh-llm"));
    }

    #[test]
    fn binary_help_request_serves_the_conventional_templates() {
        let form = |args: &[&str]| {
            binary_help_request(args.iter().map(OsString::from)).map(|form| match form {
                BinaryHelpForm::Short => "short",
                BinaryHelpForm::Long => "long",
            })
        };
        // Bare invocation and -h stay short; --help matches clap's own
        // convention (and the native `help` subcommand) and serves long.
        assert_eq!(form(&["mesh-llm"]), Some("short"));
        assert_eq!(form(&["mesh-llm", "-h"]), Some("short"));
        assert_eq!(form(&["mesh-llm", "--help"]), Some("long"));
        assert_eq!(form(&["mesh-llm", "help", "-h"]), Some("short"));
        assert_eq!(form(&["mesh-llm", "help", "--help"]), Some("long"));
        // A bare `help` subcommand and anything else reach clap's native
        // handling instead of the early pre-scan.
        assert_eq!(form(&["mesh-llm", "help"]), None);
        assert_eq!(form(&["mesh-llm", "serve"]), None);
        assert_eq!(form(&["mesh-llm", "--log-format", "json"]), None);
    }

    #[test]
    fn claims_help_request_covers_every_prescan_shape() {
        // A dispatcher that runs before `maybe_print_binary_help` asks this to
        // know whether help wins, so it has to answer for every form the
        // pre-scan prints.
        let claims = |args: &[&str]| {
            claims_help_request(&args.iter().map(OsString::from).collect::<Vec<_>>())
        };
        assert!(claims(&["mesh-llm"]));
        assert!(claims(&["mesh-llm", "-h"]));
        assert!(claims(&["mesh-llm", "--help"]));
        assert!(claims(&["mesh-llm", "serve", "--help"]));
        assert!(claims(&["mesh-llm", "help", "client"]));
        // Raw tokens: a value-taking option consumes the flag as its value, and
        // the pre-scan still answers.
        assert!(claims(&[
            "mesh-llm",
            "serve",
            "--plugin",
            "blobstore",
            "--plugin-arg",
            "--help-advanced"
        ]));
        assert!(!claims(&["mesh-llm", "completions", "bash"]));
        assert!(!claims(&["mesh-llm", "gpus"]));
    }

    #[test]
    fn runtime_surface_help_request_handles_serve_and_client_help() {
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("serve"),
                OsString::from("--help"),
            ]),
            Some(mesh_llm_cli::RuntimeSurface::Serve)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("client"),
                OsString::from("-h"),
            ]),
            Some(mesh_llm_cli::RuntimeSurface::Client)
        );
    }

    #[test]
    fn runtime_surface_help_request_skips_leading_global_flags() {
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("--log-format"),
                OsString::from("json"),
                OsString::from("serve"),
                OsString::from("--help"),
            ]),
            Some(mesh_llm_cli::RuntimeSurface::Serve)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("--relay-auth=https://relay.example=token"),
                OsString::from("client"),
                OsString::from("-h"),
            ]),
            Some(mesh_llm_cli::RuntimeSurface::Client)
        );
    }

    #[test]
    fn runtime_surface_help_request_handles_flags_and_help_subcommands() {
        use mesh_llm_cli::RuntimeSurface;

        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("serve"),
                OsString::from("--help"),
            ]),
            Some(RuntimeSurface::Serve)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("help"),
                OsString::from("serve"),
            ]),
            Some(RuntimeSurface::Serve)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("help"),
                OsString::from("serve"),
                OsString::from("--help"),
            ]),
            Some(RuntimeSurface::Serve)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("--config"),
                OsString::from("mesh.toml"),
                OsString::from("help"),
                OsString::from("serve"),
            ]),
            Some(RuntimeSurface::Serve)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("--log-format"),
                OsString::from("json"),
                OsString::from("help"),
                OsString::from("client"),
            ]),
            Some(RuntimeSurface::Client)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("client"),
                OsString::from("-h"),
            ]),
            Some(RuntimeSurface::Client)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("help"),
                OsString::from("client"),
            ]),
            Some(RuntimeSurface::Client)
        );
        assert_eq!(
            runtime_surface_help_request([
                OsString::from("mesh-llm"),
                OsString::from("help"),
                OsString::from("client"),
                OsString::from("-h"),
            ]),
            Some(RuntimeSurface::Client)
        );
        assert_eq!(
            runtime_surface_help_request([OsString::from("mesh-llm"), OsString::from("--help")]),
            None
        );
    }
}
