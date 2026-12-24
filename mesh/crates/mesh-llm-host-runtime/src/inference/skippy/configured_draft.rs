//! Host download boundary for a configured draft model or MTP companion.

use std::path::Path;

use mesh_llm_config::MeshConfig;
use mesh_llm_events::{OutputEvent, emit_event};
use skippy_model_ref::ModelRef;
use skippy_serving::NativeMtpDraftAttachFailed;

use super::{
    ResolvedSkippyConfig, SkippyConfigResolveRequest, resolve_skippy_config_for_selector,
    resolver::missing_draft_source,
};
use crate::models::{download_policy::is_offline_mode, resolve::download_direct_ref_with_progress};

/// Downloads the draft the config names when it is not cached and the load
/// fails without it; a load resolves its config from the cache. The download
/// can take long: call this before the load takes the load gate or capacity.
/// Only for a load that is not split: every node of a split would download it.
pub(crate) async fn fetch_configured_draft(
    mesh_config: &MeshConfig,
    config_model_id: Option<&str>,
    model_path: &Path,
) {
    let Some(draft) = missing_draft_source(mesh_config, config_model_id) else {
        return;
    };
    // Anything else is a local path, which only the operator can supply.
    if !ModelRef::parse(&draft).is_ok_and(|draft| draft.selector.is_some()) {
        return;
    }
    // A named file is downloaded as `repo/file`: in `repo:dir/file` the first
    // `/` would end the repository.
    let reference = if draft.ends_with(".gguf") {
        draft.replacen(':', "/", 1)
    } else {
        draft.clone()
    };
    let model = config_model_id.unwrap_or("the model");
    if !load_needs_draft(mesh_config, config_model_id, model_path) {
        return warn(format!(
            "The draft {draft} is not cached, so {model} loads without it; to get it, run `mesh-llm models download {reference}`"
        ));
    }
    if is_offline_mode() {
        return warn(format!(
            "The draft {draft} is not cached, and HF_HUB_OFFLINE=1 keeps it from downloading"
        ));
    }
    let _ = emit_event(OutputEvent::Info {
        message: format!(
            "Waiting for the draft {draft} to download; {model} cannot load without it"
        ),
        context: None,
    });
    if let Err(error) = download_direct_ref_with_progress(&reference, true).await {
        warn(format!("Could not download the draft {draft}: {error:#}"));
    }
}

fn warn(message: String) {
    let _ = emit_event(OutputEvent::Warning {
        message,
        context: None,
    });
}

/// Whether the load fails while its draft is missing, as with
/// `strategy = "mtp"` and a model without MTP blocks of its own. A config that
/// is wrong in another way counts too: its load waits first and then fails.
fn load_needs_draft(
    mesh_config: &MeshConfig,
    config_model_id: Option<&str>,
    model_path: &Path,
) -> bool {
    let plan = resolve_skippy_config_for_selector(
        SkippyConfigResolveRequest {
            mesh_config,
            model_id: config_model_id.unwrap_or_default(),
            model_path,
            model_bytes: 0,
            allocatable_memory_bytes: None,
            request_defaults: None,
            package_generation: None,
            compact_meta: None,
        },
        config_model_id,
    );
    // `pairing_fault = "fail_open"` keeps the missing draft in the plan.
    !plan.is_ok_and(|plan| plan.speculative.draft_model_path.is_none())
}

/// Drops an MTP companion that could not attach, so the load can go on without
/// it, unless the config insists on it. Returns whether it did.
pub(crate) fn drop_failed_companion(
    resolved: &mut ResolvedSkippyConfig,
    error: &anyhow::Error,
) -> bool {
    let speculative = &mut resolved.speculative;
    let failed = speculative.native_mtp_enabled
        && speculative.draft_model_path.is_some()
        && speculative.strategy != "mtp"
        && speculative.pairing_fault != "fail_closed"
        && NativeMtpDraftAttachFailed::caused(error);
    if failed {
        speculative.drop_mtp_companion();
    }
    failed
}

/// Tells the user that a split does not use the companion they configured.
pub(crate) fn warn_if_split_ignores_companion(resolved: &ResolvedSkippyConfig) {
    if let Some(warning) = split_companion_warning(resolved) {
        warn(warning);
    }
}

fn split_companion_warning(resolved: &ResolvedSkippyConfig) -> Option<String> {
    let speculative = &resolved.speculative;
    let companion = speculative.split_ignored_companion.as_ref()?.display();
    let model = &resolved.model_id;
    let outcome = match speculative.decode.effective_strategy.as_str() {
        "disabled" => "runs without speculation".to_string(),
        strategy => format!("drafts with {strategy} instead"),
    };
    Some(format!(
        "A split does not use an MTP companion: {model} ignores {companion} and {outcome}"
    ))
}

#[cfg(test)]
pub(crate) mod test_hub;

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use test_hub::{Hub, MODEL, companion_config, gguf};

    const COMPANION: &str = "mtp-target-BF16.gguf";

    fn resolve(
        mesh_config: &mesh_llm_config::MeshConfig,
        model_path: &Path,
    ) -> anyhow::Result<ResolvedSkippyConfig> {
        resolve_skippy_config_for_selector(
            SkippyConfigResolveRequest {
                mesh_config,
                model_id: MODEL,
                model_path,
                model_bytes: 1,
                allocatable_memory_bytes: None,
                request_defaults: None,
                package_generation: None,
                compact_meta: None,
            },
            Some(MODEL),
        )
    }

    #[tokio::test]
    #[serial]
    async fn a_configured_mtp_companion_is_downloaded_before_the_load_resolves() {
        let hub = Hub::start(None).await;
        let target = hub.write_target();
        for file in [COMPANION, "MTP/target-BF16.gguf"] {
            let config = companion_config("mtp", file);

            fetch_configured_draft(&config, Some(MODEL), &target).await;

            let speculative = resolve(&config, &target)
                .unwrap_or_else(|error| panic!("{file}: {error}; hub saw {:?}", hub.requests()))
                .speculative;
            assert!(speculative.native_mtp_enabled, "{file}");
            let companion = speculative.draft_model_path.unwrap();
            assert!(companion.ends_with(file), "{}", companion.display());
            assert_eq!(std::fs::read(companion).unwrap(), gguf(true));
            assert!(!hub.requests().is_empty());
            let messages = hub.messages();
            assert!(messages.contains("Waiting for the draft"), "{messages}");

            fetch_configured_draft(&config, Some(MODEL), &target).await;
            assert_eq!(hub.requests(), [""; 0], "a cached companion needs no Hub");
        }
    }

    #[tokio::test]
    #[serial]
    async fn a_load_that_fails_without_its_draft_downloads_it() {
        for pairing_fault in ["fail_closed", "fail_open"] {
            let hub = Hub::start(None).await;
            let mut config = companion_config("auto", COMPANION);
            config.defaults = toml::from_str(&format!(
                "[speculative]\npairing_fault = \"{pairing_fault}\""
            ))
            .unwrap();

            fetch_configured_draft(&config, Some(MODEL), &hub.write_target()).await;

            assert!(hub.has_companion(COMPANION), "{pairing_fault}");
        }
    }

    #[tokio::test]
    #[serial]
    async fn a_load_says_that_it_goes_on_without_a_draft_it_can_do_without() {
        let hub = Hub::start(None).await;
        let target = hub.write_target();
        let config = companion_config("auto", COMPANION);

        fetch_configured_draft(&config, Some(MODEL), &target).await;

        assert_eq!(hub.requests(), [""; 0]);
        let messages = hub.messages();
        let command = format!("mesh-llm models download owner/companion-GGUF/{COMPANION}");
        assert!(messages.contains(&command), "{messages}");
        let speculative = resolve(&config, &target).unwrap().speculative;
        assert_eq!(speculative.draft_model_path, None);
    }

    #[test]
    fn a_split_says_what_it_does_without_the_companion() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.gguf");
        std::fs::write(&target, gguf(false)).unwrap();
        let mut resolved = resolve(&Default::default(), &target).unwrap();
        assert_eq!(split_companion_warning(&resolved), None);

        resolved.speculative.split_ignored_companion = Some("heads.gguf".into());

        assert_eq!(
            split_companion_warning(&resolved).unwrap(),
            format!(
                "A split does not use an MTP companion: {} ignores heads.gguf and runs without speculation",
                resolved.model_id
            )
        );
    }

    #[test]
    fn a_companion_that_cannot_attach_is_dropped_unless_the_config_insists() {
        let directory = tempfile::tempdir().unwrap();
        let [target, companion] =
            ["target.gguf", "heads.gguf"].map(|file| directory.path().join(file));
        std::fs::write(&target, gguf(false)).unwrap();
        std::fs::write(&companion, gguf(true)).unwrap();
        let attach = || {
            anyhow::anyhow!("no such file")
                .context(NativeMtpDraftAttachFailed)
                .context("load stage 0")
        };
        let other = || anyhow::anyhow!("no room for the target beside its MTP draft model");
        for (settings, error, dropped) in [
            ("", attach(), true),
            ("", other(), false),
            ("strategy = \"mtp\"", attach(), false),
            ("pairing_fault = \"fail_closed\"", attach(), false),
        ] {
            let config = toml::from_str(&format!(
                "[defaults.speculative]\n{settings}\ndraft_model_path = {:?}",
                companion.display().to_string()
            ))
            .unwrap();
            let mut resolved = resolve(&config, &target).unwrap();
            assert!(resolved.speculative.native_mtp_enabled, "{settings}");

            assert_eq!(
                drop_failed_companion(&mut resolved, &error),
                dropped,
                "{settings}: {error:#}"
            );

            let openai = resolved.to_embedded_openai_args(0, true).unwrap();
            assert_eq!(openai.native_mtp_enabled, !dropped, "{settings}");
            assert_eq!(
                openai.native_mtp_draft_model_path.is_none(),
                dropped,
                "{settings}"
            );
        }
        assert!(!drop_failed_companion(
            &mut resolve(&Default::default(), &target).unwrap(),
            &attach()
        ));
    }

    #[tokio::test]
    #[serial]
    async fn a_configured_mtp_companion_is_not_downloaded_offline() {
        let hub = Hub::start(Some("1")).await;
        let target = hub.write_target();

        fetch_configured_draft(&companion_config("mtp", COMPANION), Some(MODEL), &target).await;

        assert_eq!(hub.requests(), [""; 0]);
        let messages = hub.messages();
        assert!(messages.contains("HF_HUB_OFFLINE=1"), "{messages}");
    }

    #[tokio::test]
    #[serial]
    async fn a_companion_named_by_quantization_is_downloaded_and_found() {
        let hub = Hub::start(None).await;
        let target = hub.write_target();
        let config = toml::from_str(
            "[defaults.speculative]\nstrategy = \"mtp\"\ndraft_model = \"owner/companion-GGUF:Q8_0\"",
        )
        .unwrap();

        fetch_configured_draft(&config, None, &target).await;

        let speculative = resolve(&config, &target)
            .unwrap_or_else(|error| panic!("{error}; hub saw {:?}", hub.requests()))
            .speculative;
        assert!(speculative.native_mtp_enabled);
        let companion = speculative.draft_model_path.unwrap();
        assert!(companion.ends_with(test_hub::LISTED), "{companion:?}");
        assert!(!hub.requests().is_empty());

        fetch_configured_draft(&config, None, &target).await;
        assert_eq!(hub.requests(), [""; 0], "a cached companion needs no Hub");
    }

    #[tokio::test]
    #[serial]
    async fn a_draft_that_is_turned_off_or_local_is_not_downloaded() {
        let hub = Hub::start(None).await;
        let target = hub.write_target();
        for speculative in [
            "mode = \"disabled\"\ndraft_model = \"owner/companion-GGUF:Q8_0\"",
            "strategy = \"disabled\"\ndraft_model = \"owner/companion-GGUF:Q8_0\"",
            "draft_model = \"owner/companion-GGUF:Q8_0\"\n[defaults.skippy]\nsource_policy = \"local-required\"",
            "draft_model_path = \"/missing/companion.gguf\"",
            "draft_model_path = \"C:/missing/companion.gguf\"",
            "draft_hf_repo = \"\"\ndraft_hf_file = \"\"",
        ] {
            let config = toml::from_str(&format!("[defaults.speculative]\n{speculative}")).unwrap();

            fetch_configured_draft(&config, None, &target).await;

            assert_eq!(hub.requests(), [""; 0], "{speculative}");
        }
    }
}
