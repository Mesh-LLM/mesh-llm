use super::*;

#[test]
fn dynamic_receipts_settings_apply_live_and_enabled_stays_staged() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    let mut state = ConfigState::load(&path).expect("load");

    // Changing only dynamic `[receipts]` settings applies live.
    let mut live_cfg = state.config().clone();
    live_cfg.receipts.audit = true;
    live_cfg.receipts.require = true;
    live_cfg.receipts.audit_one_in = Some(4);
    live_cfg.receipts.audit_threads = Some(3);
    match state.apply_with_live_logging(live_cfg, 0) {
        ApplyResult::Applied { apply_mode, .. } => {
            assert_eq!(apply_mode, ConfigApplyMode::Live);
        }
        other => panic!("expected live apply for dynamic [receipts] settings, got {other:?}"),
    }

    // Changing `[receipts] enabled` requires restart/reload and reports Staged.
    let mut staged_cfg = state.config().clone();
    staged_cfg.receipts.enabled = true;
    match state.apply_with_live_logging(staged_cfg, 1) {
        ApplyResult::Applied { apply_mode, .. } => {
            assert_eq!(apply_mode, ConfigApplyMode::Staged);
        }
        other => panic!("expected staged apply for [receipts] enabled, got {other:?}"),
    }
}

#[test]
fn prepare_apply_with_raw_toml_surfaces_unknown_receipts_fields() {
    let dir = test_dir();
    let path = dir.path().join("config.toml");
    let state = ConfigState::load(&path).expect("load");
    let raw = "[receipts]\nrequrie = true\naudit = true\n";
    let parsed: MeshConfig = toml::from_str(raw).expect("parse");

    match state.prepare_apply_with_raw_toml(parsed, Some(raw), 0) {
        ConfigApplyPreparation::Pending(pending) => {
            assert!(
                pending.diagnostics.iter().any(|d| {
                    d.code == ConfigDiagnosticCode::UnknownField && d.message.contains("requrie")
                }),
                "expected UnknownField diagnostic for requrie, got {:?}",
                pending.diagnostics
            );
        }
        other => panic!("expected pending apply with warning diagnostic, got {other:?}"),
    }
}

#[serial_test::serial]
#[test]
fn receipt_evidence_grants_apply_live_but_a_new_plugin_stays_staged() {
    // Config loading reads MESH_LLM_* overrides, so this runs in a child process
    // with every one of them removed (the one set here is a valid value).
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::receipt_evidence_grants_apply_live_but_a_new_plugin_stays_staged"
        ),
        mesh_llm_config::MESH_LLM_DNS_FALLBACK_ENV,
        "never",
    ) {
        return;
    }
    // an empty plugin store: installed plugins on the machine cannot change the result
    with_plugin_store(&[], || {
        let dir = test_dir();
        let path = dir.path().join("config.toml");
        let mut state = ConfigState::load(&path).expect("load");
        let mode = |result: ApplyResult| match result {
            ApplyResult::Applied { apply_mode, .. } => apply_mode,
            other => panic!("expected an applied config, got {other:?}"),
        };

        // adding a plugin is not a grant change
        let mut added = state.config().clone();
        added.plugins = toml::from_str::<MeshConfig>("[[plugin]]\nname = \"capsules\"\n")
            .expect("parse")
            .plugins;
        assert_eq!(
            mode(state.apply_with_live_logging(added, 0)),
            ConfigApplyMode::Staged
        );

        let mut granted = state.config().clone();
        granted.plugins[0].allow_receipt_evidence = Some(true);
        assert_eq!(
            mode(state.apply_with_live_logging(granted, 1)),
            ConfigApplyMode::Live
        );

        let mut revoked = state.config().clone();
        revoked.plugins[0].allow_receipt_evidence = Some(false);
        assert_eq!(
            mode(state.apply_with_live_logging(revoked, 2)),
            ConfigApplyMode::Live
        );

        // a grant together with another plugin setting is not live
        let mut mixed = state.config().clone();
        mixed.plugins[0].allow_receipt_evidence = Some(true);
        mixed.plugins[0].enabled = Some(false);
        assert_eq!(
            mode(state.apply_with_live_logging(mixed, 3)),
            ConfigApplyMode::Staged
        );
    });
}
