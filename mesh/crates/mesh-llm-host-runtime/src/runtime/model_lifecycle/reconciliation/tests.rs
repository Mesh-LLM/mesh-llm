use super::super::normalize_runtime_model_request_for_config;
use super::*;

#[test]
fn local_target_needs_no_row_but_a_selected_row_cannot_disappear() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let spec = file.path().display().to_string();
    let model = "org/large-model";
    let mut config = plugin::MeshConfig::default();
    let selector = target_selector(&config, model).unwrap();
    assert!(selector.is_none());
    normalize_runtime_model_request_for_config(&config, selector, spec.clone(), String::new())
        .unwrap();

    config.models.push(plugin::ModelConfigEntry {
        model: model.into(),
        ..Default::default()
    });
    let selector = target_selector(&config, model).unwrap();
    assert_eq!(selector.as_deref(), Some(model));
    let invalid = normalize_runtime_model_request_for_config(
        &config,
        selector.clone(),
        spec.clone(),
        "unknown".into(),
    );
    assert!(
        invalid
            .unwrap_err()
            .to_string()
            .contains("does not define runtime profile")
    );
    config.models.clear();
    let removed =
        normalize_runtime_model_request_for_config(&config, selector, spec, String::new());
    assert!(
        removed
            .unwrap_err()
            .to_string()
            .contains("no longer present")
    );
}

#[test]
fn replacement_requires_the_configured_file_before_launch() {
    let options = crate::runtime::RuntimeOptions::default();
    let config = plugin::MeshConfig::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("missing.gguf");
    assert!(check_local_source(&options, &config, None, &path).is_err());
    assert!(check_local_source(&options, &config, None, dir.path()).is_err());
    let local = tempfile::NamedTempFile::new().unwrap();
    let row = plugin::ModelConfigEntry {
        model: "org/model".into(),
        skippy: Some(mesh_llm_config::SkippyConfig {
            source_policy: Some("local-required".into()),
            ..Default::default()
        }),
        hardware: Some(mesh_llm_config::HardwareConfig {
            model_path: Some(path.display().to_string()),
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(check_local_source(&options, &config, Some(&row), local.path()).is_err());
    std::fs::write(&path, b"GGUF").unwrap();
    assert!(check_local_source(&options, &config, Some(&row), local.path()).is_err());
    check_local_source(&options, &config, Some(&row), &path).unwrap();
}

#[cfg(feature = "synthetic-runtime")]
mod synthetic {
    use super::*;
    use crate::inference::election;
    use crate::mesh;
    use crate::runtime::local_synthetic::{faults, spec::SimRuntimeEnvGuard};
    async fn with_serving_model(
        initial_profile: &str,
        test: impl AsyncFnOnce(
            &mut RunAutoRuntimeLoopContext<'_>,
            &plugin::MeshConfig,
            api::RuntimeLoadResponse,
        ),
    ) {
        let _env = SimRuntimeEnvGuard::set(None);
        faults::reset_for_test();
        let config = plugin::MeshConfig::default();
        let mut node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9337 })
            .await
            .unwrap();
        node.local_runtime_capacity_bytes = 8 << 30;
        crate::runtime::model_lifecycle::with_test_runtime(&node, &config, async |ctx| {
            let first = run_auto_load_runtime_model(
                ctx,
                &config,
                "sim://stable?size_gb=4".into(),
                None,
                initial_profile.into(),
                Default::default(),
            )
            .await
            .unwrap();

            test(ctx, &config, first).await;
        })
        .await;
        faults::reset_for_test();
    }

    async fn assert_serving(ctx: &RunAutoRuntimeLoopContext<'_>, model: &str, instance: &str) {
        let port = ctx.runtime_models[instance].handle.port;
        assert_eq!(ctx.node.serving_models().await, [model]);
        assert_eq!(ctx.runtime_models.len(), 1);
        assert!(
            matches!(&ctx.target_tx.borrow().targets[model][..], [election::InferenceTarget::Local(p)] if *p == port)
        );
        let observer = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .unwrap();
        observer.sync_from_peer_for_tests(ctx.node).await;
        assert!(observer.peers().await.iter().any(|peer| {
            peer.id == ctx.node.id()
                && peer.is_assigned_model(model)
                && mesh::routes_model(peer, model)
        }));
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let response = client
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(&serde_json::json!({
                "model": model,
                "messages": [{"role":"user", "content":"ping"}],
                "max_tokens": 8,
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap();
        assert!(
            response["choices"][0]["message"]["content"].is_string(),
            "{response}"
        );
    }

    fn replacement(spec: &str) -> ModelTargetReconciliationAction {
        ModelTargetReconciliationAction {
            model_ref: "org/large-model".into(),
            model_name: None,
            profile: String::new(),
            load_spec: spec.into(),
            replace_model_ref: Some("stable".into()),
        }
    }

    #[tokio::test]
    #[serial_test::serial(runtime_event_engine_state, sim_runtime_env)]
    async fn a_missing_companion_keeps_the_healthy_instance_serving() {
        // Match the configured draft tests: take the event lock before the
        // test Hub's global cache and download policy lock.
        #[serial_test::serial]
        async fn check_replacement() {
            use crate::inference::skippy::test_hub::{Hub, MODEL, companion_config};
            use crate::runtime::capacity::{RuntimeCapacityPool, RuntimeCapacityRequest};
            let hub = Hub::start(None).await;
            let config = companion_config("mtp", "mtp-required-BF16.gguf");
            Box::pin(with_serving_model("first", async |ctx, _, first| {
                // Fill the rest of the node. Asking for capacity before checking the
                // companion would evict the instance that is answering requests.
                let capacity = ctx.node.local_runtime_capacity_bytes();
                let used = ctx
                    .runtime_capacity_ledger
                    .used_bytes(&RuntimeCapacityPool::Node);
                let _busy = ctx
                    .runtime_capacity_ledger
                    .reserve(RuntimeCapacityRequest {
                        instance_id: "busy".into(),
                        model_name: "busy".into(),
                        pool: RuntimeCapacityPool::Node,
                        capacity_bytes: capacity,
                        required_bytes: capacity - used,
                    })
                    .unwrap();
                // Exercise the replacement itself even on builders without an installed
                // native runtime, where run_auto_load_runtime_model exits before admission.
                let mut replacement = replacing_stable(ctx);
                let options = RuntimeLoadOptions {
                    local_only: true,
                    replacement: Some(&mut replacement),
                    ..Default::default()
                };
                let result = crate::runtime::model_lifecycle::load::load_runtime_model(
                    ctx,
                    &config,
                    hub.write_target().display().to_string(),
                    Some(MODEL.into()),
                    String::new(),
                    options,
                )
                .await;
                replacement.finish(ctx, &config, &result).await.unwrap();
                let error = result.unwrap_err();
                assert!(
                    error.to_string().contains("mtp-required-BF16.gguf"),
                    "{error:#}"
                );
                assert!(hub.requests().is_empty(), "{error:#}");
                assert_serving(ctx, "stable", &first.instance_id).await;
            }))
            .await;
        }
        check_replacement().await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn rejected_recovery_does_not_publish_a_descriptor() {
        with_serving_model("first", async |ctx, config, first| {
            let file = tempfile::NamedTempFile::new().unwrap();
            let sources = RecoverySources {
                model: SourceVersion::Synthetic,
                projector: SourceVersion::read(file.path()),
            };
            // The backend binds successfully, but opened no projector.
            let error = run_auto_load_runtime_model(
                ctx,
                config,
                "sim://candidate?size_gb=1".into(),
                None,
                String::new(),
                RuntimeLoadOptions {
                    local_only: true,
                    restore: Some(("candidate", &sources)),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("projector changed"), "{error}");
            let descriptors = ctx.node.served_model_descriptors().await;
            assert!(
                descriptors
                    .iter()
                    .all(|d| d.identity.model_name != "candidate")
            );
            assert!(
                descriptors
                    .iter()
                    .any(|d| d.identity.model_name == "stable")
            );
            assert_serving(ctx, "stable", &first.instance_id).await;
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn new_profile_defaults_cannot_change_the_recovery_profile() {
        with_serving_model("", async |ctx, config, first| {
            let mut config = config.clone();
            config.models.push(plugin::ModelConfigEntry {
                model: "sim://stable?size_gb=4".into(),
                ctx_size: Some(2048),
                ..Default::default()
            });
            let action = replacement("sim://new?size_gb=5");
            let error = run_model_target_reconciliation_action(ctx, &config, &action)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("recovery profile"), "{error}");
            assert_serving(ctx, "stable", &first.instance_id).await;
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn url_only_projector_fails_before_eviction() {
        with_serving_model("first", async |ctx, config, first| {
            let mut config = config.clone();
            let action = replacement("sim://new?size_gb=5");
            config.models.push(plugin::ModelConfigEntry {
                model: action.model_ref.clone(),
                multimodal: Some(mesh_llm_config::MultimodalConfig {
                    mmproj_url: Some("https://example.invalid/projector.gguf".into()),
                    ..Default::default()
                }),
                ..Default::default()
            });
            let error = run_model_target_reconciliation_action(ctx, &config, &action)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("local projector"), "{error}");
            assert_serving(ctx, "stable", &first.instance_id).await;
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn embedded_shutdown_prevents_eviction_and_recovery() {
        with_serving_model("first", async |ctx, config, first| {
            let (stop, shutdown) = tokio::sync::watch::channel(true);
            let action = replacement("sim://new?size_gb=5");
            let result = crate::sdk::embedded_shutdown::SHUTDOWN
                .scope(
                    shutdown.clone(),
                    run_model_target_reconciliation_action(ctx, config, &action),
                )
                .await;
            assert!(
                result
                    .unwrap_err()
                    .is::<crate::sdk::embedded_shutdown::StoppedDuringStartup>()
            );
            assert_serving(ctx, "stable", &first.instance_id).await;

            stop.send_replace(false);
            let mut replacement = replacing_stable(ctx);
            let error = crate::runtime::capacity::RuntimeCapacityError {
                model_name: "new".into(),
                pool: crate::runtime::capacity::RuntimeCapacityPool::Node,
                capacity_bytes: 8 << 30,
                reserved_bytes: 4 << 30,
                required_bytes: 5 << 30,
            };
            // Unload withdraws the route after marking the instance draining, then
            // needs the registry lock. Hold it until shutdown is visible.
            let registry = ctx.runtime_instance_registry.clone();
            let guard = registry.lock().await;
            let mut routes = ctx.target_tx.subscribe();
            let during_drain = async {
                tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    routes.wait_for(|targets| !targets.targets.contains_key("stable")),
                )
                .await
                .unwrap()
                .unwrap();
                stop.send_replace(true);
                drop(guard);
            };
            let eviction = crate::sdk::embedded_shutdown::SHUTDOWN.scope(
                shutdown.clone(),
                replacement.make_room(ctx, config, error.clone()),
            );
            let (result, ()) = tokio::join!(eviction, during_drain);
            assert!(
                result
                    .unwrap_err()
                    .is::<crate::sdk::embedded_shutdown::StoppedDuringStartup>()
            );
            assert!(ctx.runtime_models.is_empty());
            let result = crate::sdk::embedded_shutdown::SHUTDOWN
                .scope(
                    shutdown,
                    replacement.finish(ctx, config, &Err(error.into())),
                )
                .await;
            assert!(
                result
                    .unwrap_err()
                    .is::<crate::sdk::embedded_shutdown::StoppedDuringStartup>()
            );
            assert!(ctx.runtime_models.is_empty());
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn failed_second_profile_keeps_serving_the_first() {
        with_serving_model("first", async |ctx, config, first| {
            faults::apply_patch(faults::SyntheticFaultPatch {
                fail_load_error: Some("second profile".into()),
                ..Default::default()
            });
            let result = run_auto_load_runtime_model(
                ctx,
                config,
                "sim://stable?size_gb=1".into(),
                None,
                "second".into(),
                Default::default(),
            )
            .await;
            assert!(result.unwrap_err().to_string().contains("second profile"));
            assert_serving(ctx, "stable", &first.instance_id).await;
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn invalid_replacements_leave_the_original_instance_running() {
        with_serving_model("first", async |ctx, config, first| {
            let mut configured = config.clone();
            let mut action = replacement("sim://new?size_gb=5");
            configured.models.push(plugin::ModelConfigEntry {
                model: action.model_ref.clone(),
                ..Default::default()
            });
            action.profile = "unknown".into();
            let error = run_model_target_reconciliation_action(ctx, &configured, &action)
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("does not define runtime profile"),
                "{error}"
            );
            let huge = replacement("sim://huge?size_gb=10");
            let error = run_model_target_reconciliation_action(ctx, config, &huge)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("runtime capacity"), "{error}");
            let small = replacement("sim://new?size_gb=1");
            faults::apply_patch(faults::SyntheticFaultPatch {
                fail_load_error: Some("new launch".into()),
                ..Default::default()
            });
            let error = run_model_target_reconciliation_action(ctx, config, &small)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("new launch"), "{error}");
            assert_serving(ctx, "stable", &first.instance_id).await;
        })
        .await;
    }

    fn replacing_stable(ctx: &RunAutoRuntimeLoopContext<'_>) -> Replacement {
        let previous = resolve_runtime_unload_target(
            "stable",
            runtime_unload_candidates(ctx.runtime_models, ctx.managed_models),
        )
        .unwrap();
        Replacement {
            previous,
            recovery: None,
        }
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn lost_capacity_after_eviction_restores_the_previous_route() {
        use crate::runtime::capacity::{RuntimeCapacityPool, RuntimeCapacityRequest};

        with_serving_model("first", async |ctx, config, first| {
            let request = |name: &str, gib: u64| RuntimeCapacityRequest {
                instance_id: name.into(),
                model_name: name.into(),
                pool: RuntimeCapacityPool::Node,
                capacity_bytes: 8 << 30,
                required_bytes: gib << 30,
            };
            let mut replacement = replacing_stable(ctx);
            let ledger = ctx.runtime_capacity_ledger.clone();
            let initial = ledger.reserve(request("new", 6)).unwrap_err();
            replacement.make_room(ctx, config, initial).await.unwrap();
            assert!(ctx.runtime_models.is_empty());
            // Another reservation leaves enough room for the original, but not the upgrade.
            let _other = ledger.reserve(request("other", 3)).unwrap();
            let retry = ledger.reserve(request("new", 6)).unwrap_err();
            replacement
                .finish(ctx, config, &Err(retry.into()))
                .await
                .unwrap();
            let id = ctx.runtime_models.keys().next().unwrap();
            assert_ne!(id, &first.instance_id);
            assert_serving(ctx, "stable", id).await;
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn failed_launch_after_eviction_restores_profile_and_route() {
        with_serving_model("first", async |ctx, config, first| {
            let mut replacement = replacing_stable(ctx);
            faults::apply_patch(faults::SyntheticFaultPatch {
                fail_load_error: Some("new launch".into()),
                ..Default::default()
            });
            let options = RuntimeLoadOptions {
                local_only: true,
                replacement: Some(&mut replacement),
                ..Default::default()
            };
            let result = run_auto_load_runtime_model(
                ctx,
                config,
                "sim://new?size_gb=5".into(),
                None,
                String::new(),
                options,
            )
            .await;
            assert!(
                result
                    .as_ref()
                    .unwrap_err()
                    .to_string()
                    .contains("new launch")
            );
            assert!(ctx.runtime_models.is_empty());
            faults::apply_patch(faults::SyntheticFaultPatch {
                clear_fail_load: true,
                ..Default::default()
            });
            replacement.finish(ctx, config, &result).await.unwrap();
            let (id, entry) = ctx.runtime_models.iter().next().unwrap();
            assert_ne!(id, &first.instance_id);
            assert_eq!(entry.profile, "first");
            assert_serving(ctx, "stable", id).await;
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn replacements_succeed_with_and_without_spare_capacity() {
        for size in [1, 5] {
            with_serving_model("first", async |ctx, config, first| {
                let action = replacement(&format!("sim://new?size_gb={size}"));
                let mut config = config.clone();
                if size == 5 {
                    config.models.push(plugin::ModelConfigEntry {
                        model: action.model_ref.clone(),
                        ..Default::default()
                    });
                }
                let response = run_model_target_reconciliation_action(ctx, &config, &action)
                    .await
                    .unwrap();
                assert!(!ctx.runtime_models.contains_key(&first.instance_id));
                assert!(!ctx.target_tx.borrow().targets.contains_key("stable"));
                assert_serving(ctx, "new", &response.instance_id).await;
            })
            .await;
        }
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn replacement_cools_down_both_the_row_and_the_serving_name() {
        with_serving_model("first", async |ctx, config, _| {
            let action = replacement("sim://new?size_gb=1");
            let mut config = config.clone();
            config.models.push(plugin::ModelConfigEntry {
                model: action.model_ref.clone(),
                ..Default::default()
            });
            let previous = run_model_target_reconciliation_action(ctx, &config, &action)
                .await
                .unwrap();
            assert_ne!(previous.model, action.model_ref);
            let mut next = replacement("sim://third?size_gb=1");
            next.model_ref = "org/third".into();
            next.replace_model_ref = Some(previous.model.clone());
            run_model_target_reconciliation_action(ctx, &config, &next)
                .await
                .unwrap();
            for identity in [&action.model_ref, &previous.model] {
                assert!(
                    ctx.model_target_reconciliation_state.suppressed(
                        identity,
                        &previous.profile,
                        None,
                        runtime_unix_secs()
                    ),
                    "{identity}"
                );
            }
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(sim_runtime_env)]
    async fn replacement_and_restore_failure_retains_the_previous_intent() {
        with_serving_model("first", async |ctx, config, _| {
            faults::apply_patch(faults::SyntheticFaultPatch {
                fail_load_error: Some("persistent failure".into()),
                ..Default::default()
            });
            let action = replacement("sim://new?size_gb=5");
            let error = run_model_target_reconciliation_action(ctx, config, &action)
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("could not restore stable"),
                "{error}"
            );
            assert!(ctx.node.serving_models().await.is_empty());
            assert!(ctx.target_tx.borrow().targets.is_empty());

            let state = &ctx.model_target_reconciliation_state;
            let source = "sim://stable?size_gb=4";
            assert!(state.is_desired(source, "first"));
            let intent = state.effective_intent(source, "first").unwrap();
            assert!(
                intent
                    .last_error
                    .as_deref()
                    .unwrap()
                    .contains("persistent failure")
            );
            faults::apply_patch(faults::SyntheticFaultPatch {
                clear_fail_load: true,
                ..Default::default()
            });
            let (resp, rx) = tokio::sync::oneshot::channel();
            let request = api::RuntimeControlRequest::Load {
                spec: intent.canonical_model_ref.clone(),
                profile: intent.profile.clone(),
                config_model_id: None,
                sizing: Default::default(),
                resp,
            };
            crate::runtime::control_loop::run_auto_handle_control_request(ctx, request).await;
            let retry = rx.await.unwrap().unwrap();
            assert_eq!(retry.profile, "first");
            assert_serving(ctx, "stable", &retry.instance_id).await;
        })
        .await;
    }
}
