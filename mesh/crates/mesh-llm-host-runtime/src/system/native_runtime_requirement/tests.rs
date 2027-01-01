use super::*;

fn endpoint_config() -> plugin::MeshConfig {
    toml::from_str(
        r#"[[plugin]]
name = "openai-endpoint"
[plugin.settings]
url = "http://127.0.0.1:18080/v1"
"#,
    )
    .unwrap()
}

#[test]
fn enabled_endpoint_without_local_models_permits_external_startup() {
    let options = RuntimeOptions::default();
    let mut config = endpoint_config();
    assert!(permits_external_startup(&options, &config));
    config.plugins[0].enabled = Some(true);
    assert!(permits_external_startup(&options, &config));
}

#[test]
fn missing_disabled_and_builtin_plugins_do_not_permit_external_startup() {
    let options = RuntimeOptions::default();
    assert!(!permits_external_startup(
        &options,
        &plugin::MeshConfig::default()
    ));
    let mut builtin = endpoint_config();
    builtin.plugins[0].name = plugin::BLOBSTORE_PLUGIN_ID.into();
    assert!(!permits_external_startup(&options, &builtin));
    let mut config = endpoint_config();
    config.plugins[0].enabled = Some(false);
    assert!(!permits_external_startup(&options, &config));
}

#[test]
fn a_command_plugin_is_a_provider_and_a_builtin_toggle_is_not() {
    let options = RuntimeOptions::default();
    // The plugin process owns its provider-served models.
    let mut config = endpoint_config();
    config.plugins[0].settings.clear();
    config.plugins[0].command = Some("/opt/mesh/plugins/mesh-onnx".into());
    config.models.push(plugin::ModelConfigEntry {
        model: "datalab-to/indra-ocr@v1.1.0".into(),
        provider: Some("openai-endpoint".into()),
        ..Default::default()
    });
    assert!(permits_external_startup(&options, &config));
    // Built-in plugins are toggles served by this executable; enabling one
    // cannot stand in for the runtime that serves local models.
    let mut config: plugin::MeshConfig = toml::from_str(
        r#"[[plugin]]
name = "blobstore"
enabled = true
"#,
    )
    .unwrap();
    config.models.push(plugin::ModelConfigEntry {
        model: "datalab-to/indra-ocr@v1.1.0".into(),
        provider: Some("blobstore".into()),
        ..Default::default()
    });
    assert!(!permits_external_startup(&options, &config));
}

#[test]
fn every_explicit_local_source_retains_native_runtime_requirement() {
    let config = endpoint_config();
    let sources = [
        RuntimeOptions {
            model: vec!["model.gguf".into()],
            ..Default::default()
        },
        RuntimeOptions {
            model: vec!["org/layer-package".into()],
            ..Default::default()
        },
        RuntimeOptions {
            gguf: vec!["model.gguf".into()],
            ..Default::default()
        },
        RuntimeOptions {
            mmproj: Some("mmproj.gguf".into()),
            ..Default::default()
        },
        RuntimeOptions {
            draft: Some("draft.gguf".into()),
            ..Default::default()
        },
        RuntimeOptions {
            split: true,
            ..Default::default()
        },
        RuntimeOptions {
            local_model_only: true,
            ..Default::default()
        },
        RuntimeOptions {
            native_serving_plugin: Some("plugin.so".into()),
            ..Default::default()
        },
    ];
    for options in sources {
        assert!(!permits_external_startup(&options, &config));
    }
    for model in ["model.gguf", "org/layer-package"] {
        let mut config = endpoint_config();
        config.models.push(plugin::ModelConfigEntry {
            model: model.into(),
            ..Default::default()
        });
        assert!(!permits_external_startup(
            &RuntimeOptions::default(),
            &config
        ));
    }
}

#[test]
fn provider_served_models_do_not_require_a_native_runtime() {
    let options = RuntimeOptions::default();
    // A node whose only models are inference-plugin providers serves without a
    // native runtime: the plugin owns the process and the sessions.
    let mut config = endpoint_config();
    config.models.push(plugin::ModelConfigEntry {
        model: "datalab-to/indra-ocr@v1.1.0".into(),
        provider: Some("onnx".into()),
        ..Default::default()
    });
    assert!(permits_external_startup(&options, &config));
    // A blank provider is not a provider: that entry loads through Skippy.
    for provider in [None, Some(String::new())] {
        let mut config = endpoint_config();
        config.models.push(plugin::ModelConfigEntry {
            model: "model.gguf".into(),
            provider,
            ..Default::default()
        });
        assert!(!permits_external_startup(&options, &config));
    }
    // Mixing a native entry into a provider-only config restores the requirement.
    let mut config = endpoint_config();
    config.models.push(plugin::ModelConfigEntry {
        model: "datalab-to/indra-ocr@v1.1.0".into(),
        provider: Some("onnx".into()),
        ..Default::default()
    });
    config.models.push(plugin::ModelConfigEntry {
        model: "model.gguf".into(),
        ..Default::default()
    });
    assert!(!permits_external_startup(&options, &config));
}

#[test]
fn explicit_backend_version_and_abi_pins_retain_native_requirement() {
    let options = RuntimeOptions::default();
    for native_runtime in [
        mesh_llm_config::NativeRuntimeConfig {
            selection: Some("cpu".into()),
            ..Default::default()
        },
        mesh_llm_config::NativeRuntimeConfig {
            mesh_version: Some("0.59.0".into()),
            ..Default::default()
        },
        mesh_llm_config::NativeRuntimeConfig {
            skippy_abi: Some("0.1.52".into()),
            ..Default::default()
        },
    ] {
        let mut config = endpoint_config();
        config.runtime.native_runtime = native_runtime;
        assert!(!permits_external_startup(&options, &config));
    }
    for flavor in mesh_llm_system::backend::BinaryFlavor::ALL {
        let options = RuntimeOptions {
            llama_flavor: Some(flavor),
            ..Default::default()
        };
        assert!(!permits_external_startup(&options, &endpoint_config()));
    }
}

#[test]
fn malformed_config_is_rejected_before_provider_eligibility() {
    assert!(plugin::parse_config_toml("[[plugin]\nurl = 5").is_err());
}

#[test]
fn non_inference_plugin_handshake_does_not_confirm_external_serving() {
    let error = require_external_inference_provider("native runtime unavailable", 0).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("no enabled plugin completed a compatible inference endpoint handshake")
    );
    assert!(error.to_string().contains("native runtime unavailable"));
    require_external_inference_provider("native runtime unavailable", 1).unwrap();
}

#[cfg(feature = "dynamic-native-runtime")]
fn resolution_error(enumeration_failed: bool) -> anyhow::Error {
    anyhow::Error::new(
        crate::system::native_runtime_install::NativeRuntimeResolutionError {
            summary: "fixture native resolution failed".into(),
            selection: skippy_native_runtime::RuntimeSelection::Recommended,
            catalogs: Default::default(),
            candidates: Vec::new(),
            set_aside: 0,
            enumeration_failed,
        },
    )
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn only_typed_availability_errors_qualify_for_external_fallback() {
    assert!(is_runtime_availability_error(&resolution_error(false)));
    assert!(!is_runtime_availability_error(&resolution_error(true)));
    for message in [
        "runtime library has incompatible ABI",
        "invalid runtime selection",
        "checksum mismatch",
        "native loader failed",
        "no runtime available",
    ] {
        assert!(!is_runtime_availability_error(&anyhow::anyhow!(message)));
    }
    assert!(is_runtime_availability_error(
        &resolution_error(false).context("startup context")
    ));
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn a_provider_only_node_starts_without_a_runtime_this_machine_cannot_load() {
    use skippy_ffi::NativeRuntimeLoadError;

    let refused = anyhow::Error::new(NativeRuntimeLoadError::Load("no libgomp.so.1".into()))
        .context("load native runtime linux-cpu from /opt/runtime");
    assert!(is_unavailable_runtime_error(&refused, true).unwrap());
    // A runtime is there then, so nothing is unavailable.
    let loaded = anyhow::Error::new(NativeRuntimeLoadError::AlreadyLoaded);
    assert!(!is_unavailable_runtime_error(&loaded, true).unwrap());
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn a_failed_update_does_not_replace_the_load_error() {
    let error = load_error_after_update(
        resolution_error(false),
        Err(anyhow::anyhow!("Failed to restart updated mesh-llm")),
    );
    assert!(is_runtime_availability_error(&error), "{error:#}");
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn an_unused_runtime_is_not_an_operator_error() {
    // The typical workstation keeps a runtime cached from an earlier version
    // that this build no longer fits. A provider-only node must start anyway:
    // it will never load one. Only a node that needs the runtime treats a
    // rejected artifact as fatal.
    assert!(
        is_unavailable_runtime_error(&resolution_error(false), true).unwrap(),
        "a rejected but unneeded runtime must not block startup"
    );
    for message in ["native loader failed", "checksum mismatch"] {
        let error = anyhow::anyhow!(message);
        assert!(!is_unavailable_runtime_error(&error, true).unwrap());
        assert!(!is_unavailable_runtime_error(&error, false).unwrap());
    }
    // An enumeration failure means the catalog could not be read at all, which
    // is never recoverable however the runtime would have been used.
    assert!(!is_unavailable_runtime_error(&resolution_error(true), true).unwrap());
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn installed_corrupt_or_bundled_artifacts_prevent_external_fallback() {
    assert!(runtime_artifacts_absent(0, 0, 0));
    assert!(!runtime_artifacts_absent(1, 0, 0));
    assert!(!runtime_artifacts_absent(0, 1, 0));
    assert!(!runtime_artifacts_absent(0, 0, 1));
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn unknown_backend_selection_remains_explicit_and_cannot_fallback() {
    let native_runtime = mesh_llm_config::NativeRuntimeConfig {
        selection: Some("unsupported-backend".into()),
        ..Default::default()
    };
    let selection = crate::system::native_runtime::NativeRuntimeStartupSelection::from_config(
        native_runtime.clone(),
        None,
    )
    .unwrap();
    assert_eq!(
        selection.runtime_selection,
        skippy_native_runtime::RuntimeSelection::Backend {
            kind: skippy_native_runtime::NativeRuntimeBackendKind::Other(
                "unsupported-backend".into()
            ),
            cuda_toolkit_major: None,
        }
    );
    let mut config = endpoint_config();
    config.runtime.native_runtime = native_runtime;
    assert!(!permits_external_startup(
        &RuntimeOptions::default(),
        &config
    ));
}

#[cfg(feature = "dynamic-native-runtime")]
#[tokio::test]
async fn unavailable_manifest_transport_is_recoverable_but_invalid_url_is_not() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (connection, _) = listener.accept().unwrap();
        drop(connection);
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let connection = client
        .get(format!("http://{address}/manifest.json"))
        .send()
        .await
        .unwrap_err();
    server.join().unwrap();
    let connection_error: anyhow::Error = connection.into();
    assert!(
        is_runtime_availability_error(&connection_error),
        "unexpected unavailable-manifest error: {connection_error:?}"
    );
    let invalid_url = client.get("http://[").build().unwrap_err();
    assert!(!is_runtime_availability_error(&invalid_url.into()));
}

#[test]
fn a_client_that_audits_receipts_needs_the_runtime() {
    let receipts = |audit, require, offline| mesh_llm_config::ReceiptsConfig {
        audit,
        require,
        offline,
        ..Default::default()
    };
    assert!(!client_audits_receipts(&receipts(false, false, false)));
    assert!(client_audits_receipts(&receipts(true, false, false)));
    assert!(client_audits_receipts(&receipts(false, true, false)));
    // a node that never audits never needs the runtime for it
    assert!(!client_audits_receipts(&receipts(true, true, true)));
}

#[tokio::test]
async fn a_missing_named_config_is_refused_before_the_runtime_loads() {
    let directory = tempfile::tempdir().unwrap();
    let options = RuntimeOptions {
        config: Some(directory.path().join("privte.toml")),
        ..RuntimeOptions::default()
    };
    let error = format!("{:#}", initialize(&options).await.unwrap_err());
    assert!(error.contains("privte.toml does not exist"), "{error}");
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn only_a_cpu_that_cannot_run_the_runtime_makes_a_restart_pointless() {
    use super::super::native_runtime_install::{NativeRuntimeResolutionError, RejectedCandidate};
    use skippy_ffi::NativeRuntimeLoadError::{self, CpuFeaturesMissing, Load};
    use skippy_native_runtime::CandidateRejection;

    let loader = |error: NativeRuntimeLoadError| {
        cpu_cannot_run_native_runtime(&anyhow::Error::new(error).context("load native runtime"))
    };
    assert!(loader(CpuFeaturesMissing(vec!["AVX2"])));
    // The library can be there at the next start.
    assert!(!loader(Load("no libgomp.so.1".into())));

    let refused = |remote_error: Option<&str>| {
        let mut error = resolution_error(false)
            .downcast::<NativeRuntimeResolutionError>()
            .unwrap();
        error.candidates = vec![RejectedCandidate {
            id: "bundled".into(),
            reasons: vec![CandidateRejection::CpuFeaturesMissing {
                missing: vec!["avx2".into()],
            }],
        }];
        error.catalogs.remote_error = remote_error.map(Into::into);
        anyhow::Error::new(error)
    };
    assert!(cpu_cannot_run_native_runtime(&refused(None)));
    // The release catalog can have a runtime for this CPU, once it's reachable.
    let offline = refused(Some("no network yet"));
    assert!(!cpu_cannot_run_native_runtime(&offline));
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn a_cpu_compatible_candidate_keeps_startup_retryable() {
    use super::super::native_runtime_install::{NativeRuntimeResolutionError, RejectedCandidate};
    use skippy_native_runtime::CandidateRejection::{CpuFeaturesMissing, CudaToolkitNotDetected};

    let mut error = resolution_error(false)
        .downcast::<NativeRuntimeResolutionError>()
        .unwrap();
    let cpu = CpuFeaturesMissing {
        missing: vec!["avx2".into()],
    };
    let toolkit = CudaToolkitNotDetected { required: 12 };
    error.candidates = vec![
        RejectedCandidate {
            id: "bundled".into(),
            reasons: vec![cpu.clone()],
        },
        RejectedCandidate {
            id: "cuda".into(),
            reasons: vec![toolkit],
        },
    ];

    // Installing the missing toolkit could make the CUDA runtime usable.
    assert!(!cpu_cannot_run_native_runtime(&anyhow::Error::new(
        error.clone()
    )));
    // If both builds require AVX2, installing the toolkit cannot help.
    error.candidates[1].reasons.push(cpu);
    assert!(cpu_cannot_run_native_runtime(&anyhow::Error::new(error)));
}
