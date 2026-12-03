use super::*;

#[test]
fn dynamic_receipts_settings_apply_live_and_enabled_stays_staged() {
    let dir = test_dir();
    let path = dir.join("config.toml");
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

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn prepare_apply_with_raw_toml_surfaces_unknown_receipts_fields() {
    let dir = test_dir();
    let path = dir.join("config.toml");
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

    std::fs::remove_dir_all(&dir).ok();
}
