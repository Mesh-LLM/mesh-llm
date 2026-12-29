/// Start Skippy's engine reporting under mesh-llm's consent.
///
/// Skippy reports engine events (`generation`, `model_load`,
/// `host_profile`) to its own project. Inside mesh-llm it runs only when
/// mesh-llm's own reporting resolved on, after mesh-llm's disclosure, and
/// with mesh-llm's install identifier, so a machine is one identity across
/// both projects and one opt-out stops both.
pub(super) fn start(status: &mesh_llm_analytics::Status) {
    let Some(install_id) = status
        .install_id
        .as_deref()
        .filter(|_| status.disposition.is_enabled() && status.endpoint.is_some())
    else {
        return;
    };
    if !engine_reporting_destination_allowed(|name| std::env::var(name).ok()) {
        return;
    }
    skippy_analytics::init_embedded(
        skippy_analytics::Host {
            name: "mesh-llm",
            version: skippy_analytics::Label::sanitize_or_redact(
                mesh_llm_build_info::BUILD_VERSION,
            ),
            internal: mesh_llm_analytics::is_internal_run(),
        },
        install_id,
    );
}

/// A custom Mesh project must explicitly configure where engine events go.
/// Otherwise a release build would still send them to the Skippy maintainers.
fn engine_reporting_destination_allowed(var: impl Fn(&str) -> Option<String>) -> bool {
    let has_key = |name| var(name).is_some_and(|key| !key.trim().is_empty());
    let mesh_host = var(mesh_llm_analytics::ENV_POSTHOG_HOST);
    let custom_mesh_host = mesh_host.as_deref().is_some_and(|host| {
        let host = host.trim().trim_end_matches('/');
        !host.is_empty() && host != mesh_llm_analytics::DEFAULT_POSTHOG_HOST
    });
    let custom_mesh_project = custom_mesh_host || has_key(mesh_llm_analytics::ENV_POSTHOG_KEY);
    !custom_mesh_project
        || (has_key(skippy_analytics::ENV_POSTHOG_KEY)
            && var(skippy_analytics::ENV_POSTHOG_HOST)
                .is_some_and(|host| !host.trim().trim_end_matches('/').is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_custom_mesh_project_requires_an_explicit_skippy_destination() {
        let allows = |env: &[(&str, &str)]| {
            engine_reporting_destination_allowed(|name| {
                env.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| (*value).to_owned())
            })
        };
        let mesh_host = (
            mesh_llm_analytics::ENV_POSTHOG_HOST,
            "http://127.0.0.1:8000",
        );
        let mesh_key = (mesh_llm_analytics::ENV_POSTHOG_KEY, "mesh-test-key");
        let skippy_host = (skippy_analytics::ENV_POSTHOG_HOST, "http://127.0.0.1:8001");
        let skippy_key = (skippy_analytics::ENV_POSTHOG_KEY, "skippy-test-key");

        assert!(allows(&[]));
        assert!(allows(&[
            (
                mesh_llm_analytics::ENV_POSTHOG_HOST,
                " https://us.i.posthog.com/ "
            ),
            (mesh_llm_analytics::ENV_POSTHOG_KEY, " "),
        ]));
        assert!(!allows(&[mesh_key]));
        assert!(!allows(&[mesh_host]));
        assert!(!allows(&[mesh_host, skippy_key]));
        assert!(!allows(&[mesh_key, skippy_host]));
        assert!(!allows(&[
            mesh_host,
            skippy_key,
            (skippy_analytics::ENV_POSTHOG_HOST, "/"),
        ]));
        assert!(allows(&[mesh_host, mesh_key, skippy_host, skippy_key]));
    }
}
