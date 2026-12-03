use super::*;
#[test]
fn config_sync_load_malformed_nested_toml_still_errors() {
    let dir = test_dir();
    let config_path = dir.join("config.toml");
    std::fs::write(
        &config_path,
        r#"version = 1

[[models]]
model = "Qwen3-8B-Q4_K_M"

[models.request_defaults
temperature = 0.2
"#,
    )
    .expect("write malformed config");

    let result = ConfigState::load(&config_path);
    assert!(
        result.is_err(),
        "load must return Err on malformed nested TOML"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn config_sync_noop_apply_skips_disk_write() {
    let dir = test_dir();
    let config_path = dir.join("config.toml");
    let mut state = ConfigState::load(&config_path).expect("load");

    let config_with_model = MeshConfig {
        source_directory: None,
        version: Some(1),
        gpu: crate::plugin::GpuConfig {
            host_ram_offload: None,
            assignment: GpuAssignment::Auto,
            parallel: None,
        },
        mesh_requirements: Default::default(),
        owner_control: Default::default(),
        private: Default::default(),
        request_tiers: Default::default(),
        telemetry: Default::default(),
        analytics: Default::default(),
        updates: Default::default(),
        network: Default::default(),
        defaults: None,
        runtime: Default::default(),
        models: vec![crate::plugin::ModelConfigEntry {
            model: "noop-test.gguf".to_string(),
            mmproj: None,
            ctx_size: None,
            gpu_id: None,
            parallel: None,
            cache_type_k: None,
            cache_type_v: None,
            batch: None,
            ubatch: None,
            flash_attention: None,
            ..Default::default()
        }],
        plugins: vec![],
        logging: Default::default(),
        receipts: Default::default(),
        extra: Default::default(),
    };

    let r1 = state.apply(config_with_model.clone(), 0);
    let rev_after_first = match r1 {
        ApplyResult::Applied {
            revision,
            apply_mode,
            ..
        } => {
            assert_eq!(
                apply_mode,
                ConfigApplyMode::Staged,
                "first apply must save to disk"
            );
            revision
        }
        other => panic!("expected Applied, got {other:?}"),
    };

    let r2 = state.apply(config_with_model.clone(), rev_after_first);
    match r2 {
        ApplyResult::Applied {
            revision,
            apply_mode,
            ..
        } => {
            assert_eq!(
                apply_mode,
                ConfigApplyMode::Noop,
                "no-op apply must not save to disk"
            );
            assert_eq!(
                revision, rev_after_first,
                "revision must not change on no-op"
            );
        }
        other => panic!("expected Applied with Noop apply_mode, got {other:?}"),
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn config_sync_telemetry_only_change_is_persisted_locally() {
    let dir = test_dir();
    let config_path = dir.join("config.toml");
    let mut state = ConfigState::load(&config_path).expect("load");

    let base = minimal_valid_config();
    let r1 = state.apply(base.clone(), 0);
    let rev_after_first = match r1 {
        ApplyResult::Applied {
            revision,
            apply_mode,
            ..
        } => {
            assert_eq!(apply_mode, ConfigApplyMode::Staged);
            revision
        }
        other => panic!("expected Applied, got {other:?}"),
    };

    let mut telemetry_only = base;
    telemetry_only.telemetry.enabled = Some(true);
    telemetry_only.telemetry.endpoint = Some("https://otel.example.com".to_string());

    let r2 = state.apply(telemetry_only, rev_after_first);
    match r2 {
        ApplyResult::Applied {
            revision,
            apply_mode,
            ..
        } => {
            assert_eq!(
                apply_mode,
                ConfigApplyMode::Staged,
                "local-only telemetry changes must still be written to config.toml"
            );
            assert_eq!(revision, rev_after_first + 1);
        }
        other => panic!("expected Applied with Staged apply_mode, got {other:?}"),
    }

    let persisted = std::fs::read_to_string(&config_path).expect("persisted config");
    assert!(persisted.contains("https://otel.example.com"));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn config_sync_sidecar_path_derived_from_filename() {
    let dir = test_dir();
    let config_path = dir.join("config.toml");
    let sidecar = revision_sidecar_path(&config_path);
    let expected = dir.join("config.toml.revision");
    assert_eq!(
        sidecar, expected,
        "sidecar path must be config filename + .revision suffix"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn config_sync_sidecar_migration_fallback() {
    let dir = test_dir();
    let legacy_path = dir.join("config-revision");
    std::fs::write(&legacy_path, "42\n").expect("write legacy revision");

    let config_path = dir.join("config.toml");
    let new_sidecar = revision_sidecar_path(&config_path);
    assert_ne!(
        new_sidecar, legacy_path,
        "new sidecar must differ from legacy"
    );

    let revision = read_revision(&new_sidecar);
    assert_eq!(
        revision, 42,
        "must fall back to legacy config-revision file"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn config_sync_state_apply_persists_integrated_fixture_sections_and_hashes_changes() {
    let dir = test_dir();
    let config_path = dir.join("config.toml");
    let mut state = ConfigState::load(&config_path).expect("load");
    let config: MeshConfig = toml::from_str(FULL_SURFACE_VALID_FIXTURE).expect("fixture parses");

    let first = state.apply(config.clone(), 0);
    let first_hash = match first {
        ApplyResult::Applied {
            revision,
            hash,
            apply_mode,
            diagnostics,
        } => {
            assert_eq!(revision, 1);
            assert_eq!(apply_mode, ConfigApplyMode::Staged);
            let has_errors = diagnostics
                .iter()
                .any(|d| d.severity == mesh_llm_config::ConfigDiagnosticSeverity::Error);
            assert!(!has_errors, "unexpected error diagnostics: {diagnostics:?}");
            hash
        }
        other => panic!("expected Applied, got {other:?}"),
    };

    let persisted = std::fs::read_to_string(&config_path).expect("persisted config");
    assert!(persisted.contains("[models.skippy]"));
    assert!(persisted.contains("prefill_chunk_schedule = \"128,256,384\""));
    assert!(persisted.contains("reasoning_budget = 256"));

    let reloaded = ConfigState::load(&config_path).expect("reload config");
    assert_eq!(reloaded.config().models.len(), 2);
    assert_eq!(
        reloaded.config().models[0]
            .advanced
            .as_ref()
            .and_then(|advanced| advanced.server.as_ref())
            .and_then(|server| server.alias.as_deref()),
        Some("model-alias")
    );

    let mut changed = config;
    changed
        .defaults
        .as_mut()
        .and_then(|defaults| defaults.request_defaults.as_mut())
        .expect("request defaults")
        .temperature = Some(0.6);
    let second = state.apply(changed, 1);
    match second {
        ApplyResult::Applied { revision, hash, .. } => {
            assert_eq!(revision, 2);
            assert_ne!(first_hash, hash, "request-default change must update hash");
        }
        other => panic!("expected Applied, got {other:?}"),
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn config_sync_apply_does_not_persist_the_lifecycle_log_parser_env_override() {
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::config_sync_apply_does_not_persist_the_lifecycle_log_parser_env_override"
        ),
        "MESH_LLM_LIFECYCLE_LOG_PARSER",
        "disabled",
    ) {
        return;
    }
    let dir = test_dir();
    let config_path = dir.join("config.toml");
    std::fs::write(&config_path, "version = 1\n").expect("write config");
    let mut state = ConfigState::load(&config_path).expect("load");

    // An owner fetches the snapshot, changes one setting and applies it.
    let mut pushed = crate::protocol::convert::proto_config_to_mesh(
        &crate::protocol::convert::mesh_config_to_proto(state.config()),
    );
    pushed.runtime.debug = true;
    let revision = state.revision();
    let result = state.apply(pushed, revision);
    assert!(matches!(result, ApplyResult::Applied { .. }), "{result:?}");

    let saved = std::fs::read_to_string(&config_path).expect("read config");
    let saved = mesh_llm_config::parse_config_toml(&saved).expect("parse saved config");
    assert!(saved.runtime.debug, "the owner's change must be saved");
    assert_eq!(
        saved.runtime.lifecycle_log_parser,
        mesh_llm_config::LifecycleLogParserMode::Auto,
        "the env override must not be written to config.toml"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn replacing_the_config_never_leaves_it_missing_for_a_reader() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    let dir = test_dir();
    let path = Arc::new(dir.join("config.toml"));
    super::super::atomic_write(&path, b"first").unwrap();
    let done = Arc::new(AtomicBool::new(false));
    // Set once the first replacement is done; only reads started after it
    // count, so a counted read overlaps the replacements.
    let replacing = Arc::new(AtomicBool::new(false));
    let reads_during = Arc::new(AtomicU32::new(0));
    let reader = {
        let (path, done, replacing, reads_during) = (
            Arc::clone(&path),
            Arc::clone(&done),
            Arc::clone(&replacing),
            Arc::clone(&reads_during),
        );
        std::thread::spawn(move || {
            let mut missing = 0u32;
            while !done.load(Ordering::SeqCst) {
                let started_during = replacing.load(Ordering::SeqCst);
                if matches!(std::fs::read(&*path), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
                {
                    missing += 1;
                }
                if started_during {
                    reads_during.fetch_add(1, Ordering::SeqCst);
                }
            }
            missing
        })
    };
    super::super::atomic_write(&path, b"replaced").unwrap();
    replacing.store(true, Ordering::SeqCst);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while reads_during.load(Ordering::SeqCst) == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the reader never read during the replacements"
        );
        std::thread::yield_now();
    }
    for _ in 1..200 {
        super::super::atomic_write(&path, b"replaced").unwrap();
    }
    done.store(true, Ordering::SeqCst);
    assert_eq!(
        reader.join().unwrap(),
        0,
        "a reader found no file mid-replace"
    );
}
