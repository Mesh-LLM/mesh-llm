//! Host download boundary for a configured draft model or MTP companion.

use std::path::Path;

use mesh_llm_config::MeshConfig;
use mesh_llm_events::{OutputEvent, emit_event};
use skippy_model_ref::ModelRef;
use skippy_runtime::SpeechModelHeader;
use skippy_serving::NativeMtpDraftAttachFailed;

use super::{
    ResolvedSkippyConfig, SkippyConfigResolveRequest, resolve_skippy_config_for_selector,
    resolver::missing_draft_source,
};
use crate::models::{
    download_policy::{
        effective_sources_for_target, is_offline_mode, with_scoped_download_sources,
    },
    resolve::download_direct_ref_with_progress,
    track_model_usage,
};
use crate::runtime::{local_decision::is_decision_model, local_onnx, local_synthetic};

/// A local-only replacement cannot fetch a missing draft. Detect that before
/// capacity admission can evict the serving model. Optional drafts may be skipped.
pub(crate) fn check_local_draft(
    mesh_config: &MeshConfig,
    config_model_id: Option<&str>,
    model_path: &Path,
) -> anyhow::Result<()> {
    if let Some(draft) = missing_draft_source(mesh_config, config_model_id)
        && takes_draft(model_path)
        && load_needs_draft(mesh_config, config_model_id, model_path)
    {
        anyhow::bail!("local-only load requires the draft {draft} to be cached");
    }
    Ok(())
}

/// Downloads the draft the config names when it is not cached and the load
/// fails without it; a load resolves its config from the cache. The download
/// can take long. At startup, call this before the load gate and the capacity
/// reservation: models load side by side there, and the others need both. On
/// demand, loads run one by one: call it after the reservation, so that a load
/// without room downloads nothing.
/// Only for a load that is not split: every node of a split would download it.
/// Cancellation alone stops the load. Other failures warn and let the resolver
/// decide whether a cached companion is required.
pub(crate) async fn fetch_configured_draft(
    mesh_config: &MeshConfig,
    config_model_id: Option<&str>,
    model_path: &Path,
    stopping: impl Future<Output = ()>,
) -> anyhow::Result<()> {
    use futures_util::FutureExt;

    tokio::pin!(stopping);
    let warning = tokio::select! {
        biased;
        () = &mut stopping => anyhow::bail!("the node is stopping"),
        warning = draft_download_warning(mesh_config, config_model_id, model_path) => warning,
    };
    // The Hub client can observe shutdown during the download's last poll.
    // Never promote that cancellation to a warning and start a native load.
    anyhow::ensure!(stopping.now_or_never().is_none(), "the node is stopping");
    if let Some(message) = warning {
        warn(message);
    }
    Ok(())
}

async fn draft_download_warning(
    mesh_config: &MeshConfig,
    config_model_id: Option<&str>,
    model_path: &Path,
) -> Option<String> {
    let draft = missing_draft_source(mesh_config, config_model_id)?;
    let reference = draft_download_reference(&draft)?;
    if !takes_draft(model_path) {
        return None;
    }
    let model = config_model_id.unwrap_or("the model");
    if !load_needs_draft(mesh_config, config_model_id, model_path) {
        return Some(format!(
            "The draft {draft} is not cached, so {model} loads without it; to get it, run `mesh-llm models download {reference}`"
        ));
    }
    if is_offline_mode() {
        return Some(format!(
            "The draft {draft} is not cached, and HF_HUB_OFFLINE=1 keeps it from downloading"
        ));
    }
    let _ = emit_event(OutputEvent::Info {
        message: format!(
            "Waiting for the draft {draft} to download; {model} cannot load without it"
        ),
        context: None,
    });
    // The model's own `download_sources` go for its draft too.
    let sources = effective_sources_for_target(config_model_id, Some(&draft));
    let download = download_direct_ref_with_progress(&reference, true);
    with_scoped_download_sources(sources, download)
        .await
        .err()
        .map(|error| format!("Could not download the draft {draft}: {error:#}"))
}

/// A local path has no download command. For a file in a subfolder, the CLI
/// needs `repo/dir/file.gguf` instead of `repo:dir/file.gguf`.
fn draft_download_reference(draft: &str) -> Option<String> {
    let reference = ModelRef::parse(draft).ok()?;
    let selector = reference.selector.as_deref()?;
    if selector.ends_with(".gguf") {
        Some(draft.replacen(':', "/", 1))
    } else {
        Some(draft.to_owned())
    }
}

fn warn(message: String) {
    let _ = emit_event(OutputEvent::Warning {
        message,
        context: None,
    });
}

/// Whether the model runs on Skippy's LLM engine, the only one that uses a draft.
/// The load chooses its engine by the same checks.
fn takes_draft(model_path: &Path) -> bool {
    if local_synthetic::is_synthetic_path(model_path) {
        return false;
    }
    // An error fails the load.
    let is_onnx = !matches!(local_onnx::bundle_bytes(model_path), Ok(None));
    // A layer package is a directory.
    let is_speech =
        model_path.is_file() && !matches!(SpeechModelHeader::read(model_path), Ok(None));
    !(is_onnx || is_speech || is_decision_model(model_path))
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

/// Tells the user about a companion that this load leaves out, and marks the
/// draft it takes as used, for `mesh-llm models cleanup --unused-since`.
pub(crate) fn note_draft_use(resolved: &ResolvedSkippyConfig) {
    if let Some(warning) = ignored_companion_warning(resolved) {
        warn(warning);
    }
    if let Some(draft) = &resolved.speculative.draft_model_path
        && let Err(error) = track_model_usage(draft, None, None, None)
    {
        tracing::warn!("failed to record the use of {}: {error:#}", draft.display());
    }
}

fn ignored_companion_warning(resolved: &ResolvedSkippyConfig) -> Option<String> {
    let speculative = &resolved.speculative;
    let (companion, reason) = speculative.ignored_companion.as_ref()?;
    let model = &resolved.model_id;
    let outcome = match speculative.decode.effective_strategy.as_str() {
        "disabled" => "runs without speculation".to_string(),
        strategy => format!("drafts with {strategy} instead"),
    };
    let mut message = format!(
        "{model} ignores the MTP companion {} and {outcome}: {reason}",
        companion.display()
    );
    // A split disables required MTP when the model lacks its own MTP blocks.
    if (speculative.strategy == "disabled" || speculative.pairing_fault == "fail_closed")
        && !companion.is_file()
    {
        message.push_str(". If a peer leaves, this node needs the companion to run alone offline.");
        if let Some(reference) = companion.to_str().and_then(draft_download_reference) {
            message.push_str(&format!(
                " While online, run `mesh-llm models download {reference}` on this node."
            ));
        }
    }
    Some(message)
}

#[cfg(test)]
pub(crate) mod test_hub;

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use test_hub::{Hub, MODEL, companion_config, gguf, gguf_of};

    const COMPANION: &str = "mtp-target-BF16.gguf";

    async fn fetch(config: &MeshConfig, selector: Option<&str>, target: &Path) {
        fetch_configured_draft(config, selector, target, std::future::pending())
            .await
            .unwrap();
    }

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

            fetch(&config, Some(MODEL), &target).await;

            let speculative = resolve(&config, &target)
                .unwrap_or_else(|error| panic!("{file}: {error}; hub saw {:?}", hub.requests()))
                .speculative;
            check_local_draft(&config, Some(MODEL), &target).unwrap();
            assert!(speculative.native_mtp_enabled, "{file}");
            let companion = speculative.draft_model_path.unwrap();
            assert!(companion.ends_with(file), "{}", companion.display());
            assert_eq!(std::fs::read(companion).unwrap(), gguf(true));
            assert!(!hub.requests().is_empty());
            let messages = hub.messages();
            assert!(messages.contains("Waiting for the draft"), "{messages}");

            fetch(&config, Some(MODEL), &target).await;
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

            fetch(&config, Some(MODEL), &hub.write_target()).await;

            assert!(hub.has_companion(COMPANION), "{pairing_fault}");
        }
    }

    #[tokio::test]
    #[serial]
    async fn a_load_says_that_it_goes_on_without_a_draft_it_can_do_without() {
        let hub = Hub::start(None).await;
        let target = hub.write_target();
        let config = companion_config("auto", COMPANION);
        check_local_draft(&config, Some(MODEL), &target).unwrap();

        fetch(&config, Some(MODEL), &target).await;

        assert_eq!(hub.requests(), [""; 0]);
        let messages = hub.messages();
        let command = format!("mesh-llm models download owner/companion-GGUF/{COMPANION}");
        assert!(messages.contains(&command), "{messages}");
        let speculative = resolve(&config, &target).unwrap().speculative;
        assert_eq!(speculative.draft_model_path, None);
    }

    #[test]
    fn a_load_says_what_it_does_without_the_companion() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.gguf");
        std::fs::write(&target, gguf(false)).unwrap();
        let mut resolved = resolve(&Default::default(), &target).unwrap();
        assert_eq!(ignored_companion_warning(&resolved), None);

        let reason = "a split does not use one".to_string();
        resolved.speculative.ignored_companion = Some(("heads.gguf".into(), reason));

        assert_eq!(
            ignored_companion_warning(&resolved).unwrap(),
            format!(
                "{} ignores the MTP companion heads.gguf and runs without speculation: a split does not use one",
                resolved.model_id
            )
        );
    }

    #[tokio::test]
    #[serial]
    async fn a_split_warns_how_to_prepare_for_offline_fallback() {
        let hub = Hub::start(Some("1")).await;
        let target = hub.write_target();
        let config = companion_config("mtp", "MTP/target-BF16.gguf");
        let split = crate::inference::skippy::resolve_split_skippy_config(
            SkippyConfigResolveRequest {
                mesh_config: &config,
                model_id: MODEL,
                model_path: &target,
                model_bytes: 1,
                allocatable_memory_bytes: None,
                request_defaults: None,
                package_generation: None,
                compact_meta: None,
            },
            Some(MODEL),
            None,
        )
        .unwrap();

        note_draft_use(&split);

        let messages = hub.messages();
        let fallback = "needs the companion to run alone offline";
        assert!(messages.contains(fallback), "{messages}");
        let command = "mesh-llm models download owner/companion-GGUF/MTP/target-BF16.gguf";
        assert!(messages.contains(command), "{messages}");
        let error = resolve(&config, &target).unwrap_err();
        assert!(error.to_string().contains("not on disk"), "{error:#}");
        assert!(hub.requests().is_empty());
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

        fetch(&companion_config("mtp", COMPANION), Some(MODEL), &target).await;

        assert_eq!(hub.requests(), [""; 0]);
        let messages = hub.messages();
        assert!(messages.contains("HF_HUB_OFFLINE=1"), "{messages}");
    }

    #[tokio::test]
    #[serial]
    async fn a_companion_download_goes_on_after_a_restart() {
        let hub = Hub::start(None).await;
        let target = hub.write_target();
        let config = companion_config("mtp", COMPANION);
        hub.stall(true);
        tokio::select! {
            () = fetch(&config, Some(MODEL), &target) => {
                panic!("gave up: {}", hub.messages())
            }
            () = hub.half_arrived(COMPANION) => {}
        }
        assert!(resolve(&config, &target).is_err(), "half a companion");
        hub.requests();
        hub.stall(false);

        fetch(&config, Some(MODEL), &target).await;

        let requests = hub.requests();
        let rest = format!("bytes={}-", gguf(true).len() / 2);
        assert!(
            requests.iter().any(|request| request.ends_with(&rest)),
            "{requests:?}"
        );
        let companion = hub.companion_path(COMPANION);
        assert_eq!(std::fs::read(companion).unwrap(), gguf(true));
        assert!(resolve(&config, &target).is_ok());
    }

    #[tokio::test]
    #[serial]
    async fn a_load_says_why_it_has_no_companion() {
        let hub = Hub::start(None).await;
        let target = hub.write_target();
        let config = companion_config("mtp", test_hub::UNKNOWN);

        fetch(&config, Some(MODEL), &target).await;

        let messages = hub.messages();
        let draft = format!("owner/companion-GGUF:{}", test_hub::UNKNOWN);
        let warning = format!("Could not download the draft {draft}");
        assert!(messages.contains(&warning), "{messages}");
        let error = resolve(&config, &target).unwrap_err().to_string();
        assert!(
            error.ends_with(&format!("the draft {draft} is not on disk")),
            "{error}"
        );
    }

    /// `download_sources` of a model hold for its files, wherever they are.
    #[tokio::test]
    #[serial]
    async fn a_companion_comes_from_the_sources_of_its_model() {
        let hub = Hub::start(None).await;
        let _policy = crate::models::download_policy::set_download_policy_for_test(
            vec!["huggingface".into()],
            [(MODEL.to_string(), vec!["corp-nas".to_string()])].into(),
            None,
            None,
        );
        let config = companion_config("mtp", COMPANION);

        fetch(&config, Some(MODEL), &hub.write_target()).await;

        assert_eq!(hub.requests(), [""; 0], "{}", hub.messages());
        assert!(!hub.has_companion(COMPANION));
    }

    #[tokio::test]
    #[serial]
    async fn a_companion_in_use_is_not_cleaned_up_as_unused() {
        let hub = Hub::start(None).await;
        let target = hub.write_target();
        let config = companion_config("mtp", COMPANION);
        fetch(&config, Some(MODEL), &target).await;
        let companion = hub.companion_path(COMPANION);
        let mut usage = crate::models::load_model_usage_record_for_path(&companion).unwrap();
        let name = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(&usage.lookup_key));
        let record = crate::models::model_usage_cache_dir().join(format!("{name}.json"));
        assert!(record.is_file(), "{}", record.display());
        usage.last_used_at = "2020-01-01T00:00:00Z".into();
        std::fs::write(&record, serde_json::to_vec(&usage).unwrap()).unwrap();
        let unused = || {
            let day = std::time::Duration::from_secs(24 * 60 * 60);
            let plan = crate::models::plan_model_cleanup(Some(day)).unwrap();
            plan.candidates.len()
        };
        assert_eq!(unused(), 1, "{}", record.display());

        note_draft_use(&resolve(&config, &target).unwrap());

        assert_eq!(unused(), 0);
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

        fetch(&config, None, &target).await;

        let speculative = resolve(&config, &target)
            .unwrap_or_else(|error| panic!("{error}; hub saw {:?}", hub.requests()))
            .speculative;
        assert!(speculative.native_mtp_enabled);
        let companion = speculative.draft_model_path.unwrap();
        assert!(companion.ends_with(test_hub::LISTED), "{companion:?}");
        assert!(!hub.requests().is_empty());

        fetch(&config, None, &target).await;
        assert_eq!(hub.requests(), [""; 0], "a cached companion needs no Hub");
    }

    #[cfg(feature = "synthetic-runtime")]
    #[tokio::test]
    #[serial]
    async fn a_synthetic_model_neither_requires_nor_downloads_a_default_draft() {
        let hub = Hub::start(None).await;
        let config = toml::from_str(
            "[defaults.speculative]\nstrategy = \"mtp\"\ndraft_model = \"owner/companion-GGUF:Q8_0\"",
        )
        .unwrap();
        let model = Path::new("sim://small-1b");
        check_local_draft(&config, None, model).unwrap();
        fetch(&config, None, model).await;

        assert_eq!(hub.requests(), [""; 0]);
        assert_eq!(hub.messages(), "[]");
    }

    /// The defaults of a config also hold for models that no draft can speed up.
    #[tokio::test]
    #[serial]
    async fn a_model_of_another_engine_downloads_no_draft() {
        let hub = Hub::start(None).await;
        let directory = hub.write_target().parent().unwrap().join("models");
        std::fs::create_dir_all(directory.join("onnx")).unwrap();
        for sidecar in ["config.json", "tokenizer.json"] {
            std::fs::write(directory.join(sidecar), b"{}").unwrap();
        }
        let whisper = [0x6767_6d6c_u32, 51_865, 1500, 384, 6, 4, 448, 384, 6, 4, 80];
        let config = toml::from_str(
            "[defaults.speculative]\nstrategy = \"mtp\"\ndraft_model = \"owner/companion-GGUF:Q8_0\"",
        )
        .unwrap();
        for (file, content) in [
            ("onnx/model.onnx", b"fixture".to_vec()),
            ("ggml-tiny.bin", whisper.map(u32::to_le_bytes).concat()),
            ("clef.gguf", gguf_of("clef", false)),
            ("laya.gguf", gguf_of("laya", false)),
        ] {
            let model = directory.join(file);
            std::fs::write(&model, content).unwrap();

            fetch(&config, None, &model).await;

            assert_eq!(hub.requests(), [""; 0], "{file}");
            assert_eq!(hub.messages(), "[]", "{file}");
        }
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

            fetch(&config, None, &target).await;

            assert_eq!(hub.requests(), [""; 0], "{speculative}");
        }
    }
}
