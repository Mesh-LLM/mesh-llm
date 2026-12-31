use super::{DEFAULT_LOCAL_PORT, SummaryAssembly};

pub(super) fn format_local_model(name: &str, port: u16, assembly: &mut SummaryAssembly) {
    assembly.command.push(' ');
    assembly.command.push_str(name);
    assembly.port(port, DEFAULT_LOCAL_PORT);
    assembly.redact("name", true);
}

pub(super) fn format_runtime(
    command: Option<&mesh_llm_cli::runtime::RuntimeCommand>,
    assembly: &mut SummaryAssembly,
) {
    use mesh_llm_cli::runtime::RuntimeCommand;
    assembly.command.push_str(" runtime");
    let Some(command) = command else { return };
    match command {
        RuntimeCommand::Status { port } => {
            assembly.command.push_str(" status");
            assembly.port(*port, DEFAULT_LOCAL_PORT);
        }
        RuntimeCommand::Load { port, .. } => format_local_model("load", *port, assembly),
        RuntimeCommand::Unload { port, .. } => format_local_model("unload", *port, assembly),
        RuntimeCommand::Guardrails { mode, port, json } => {
            assembly.command.push_str(" guardrails --mode ");
            assembly.command.push_str(mode.as_str());
            assembly.port(*port, DEFAULT_LOCAL_PORT);
            assembly.flag("json", *json);
        }
        RuntimeCommand::List {
            available,
            installed,
            manifest,
            bundle_dirs,
            cache_dir,
            json,
        } => {
            assembly.command.push_str(" list");
            assembly.flag("available", *available);
            assembly.flag("installed", *installed);
            assembly.redact("--manifest", manifest.is_some());
            assembly.redact("--bundle-dir", !bundle_dirs.is_empty());
            assembly.redact("--cache-dir", cache_dir.is_some());
            assembly.flag("json", *json);
        }
        RuntimeCommand::Install {
            runtime,
            manifest,
            bundle_dirs,
            cache_dir,
            json,
        } => {
            assembly.command.push_str(" install");
            assembly.redact("runtime_ref", runtime.is_some());
            assembly.redact("--manifest", manifest.is_some());
            assembly.redact("--bundle-dir", !bundle_dirs.is_empty());
            assembly.redact("--cache-dir", cache_dir.is_some());
            assembly.flag("json", *json);
        }
        RuntimeCommand::Remove {
            mesh_version,
            cache_dir,
            json,
            ..
        } => {
            assembly.command.push_str(" remove");
            assembly.redact("native_runtime_id", true);
            assembly.redact("--mesh-version", mesh_version.is_some());
            assembly.redact("--cache-dir", cache_dir.is_some());
            assembly.flag("json", *json);
        }
        RuntimeCommand::Prune {
            active_only,
            mesh_version,
            cache_dir,
            json,
        } => {
            assembly.command.push_str(" prune");
            assembly.flag("active-only", *active_only);
            assembly.redact("--mesh-version", mesh_version.is_some());
            assembly.redact("--cache-dir", cache_dir.is_some());
            assembly.flag("json", *json);
        }
    }
}
