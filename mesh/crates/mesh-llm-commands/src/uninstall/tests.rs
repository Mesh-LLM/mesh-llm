use super::*;
use crate::terminal::strip_ansi_styles;

fn plain_lines(lines: Vec<String>) -> Vec<String> {
    lines
        .into_iter()
        .map(|line| strip_ansi_styles(&line))
        .collect()
}

pub(super) fn env(temp: &Path, platform: UninstallPlatform) -> UninstallEnvironment {
    UninstallEnvironment {
        platform,
        home_dir: temp.join("home"),
        config_root: temp.join("config"),
        cache_root: temp.join("cache"),
        local_data_root: temp.join("local"),
        binary_path: temp.join("bin/mesh-llm"),
        user_id: "501".to_string(),
    }
}

pub(super) fn options() -> UninstallOptions {
    UninstallOptions {
        dry_run: false,
        yes: true,
        keep_cache: false,
        keep_service_files: false,
        purge_config: false,
        keep_config: false,
        binary_path: None,
        json: false,
        verbose: false,
    }
}

#[cfg(windows)]
#[test]
fn windows_deferred_delete_removes_a_binary_under_typographic_quotes() {
    let temp = tempfile::Builder::new()
        .prefix("mesh l\u{2019}atelier it's \u{2018}\u{201A}\u{201B} ")
        .tempdir()
        .expect("tempdir");
    let binary = temp.path().join("mesh-llm.exe");
    fs::write(&binary, "binary").expect("binary should write");

    schedule_windows_deferred_binary_delete(&binary).expect("removal should be scheduled");

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while binary.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "the binary was not removed"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

#[test]
fn linux_plan_removes_service_cache_and_binary_but_preserves_config_by_default() {
    let temp = tempfile::tempdir().expect("tempdir");
    let plan = plan_uninstall(&options(), &env(temp.path(), UninstallPlatform::Linux));

    assert!(
        plan.steps
            .contains(&UninstallStep::DisableSystemdUserService)
    );
    assert!(plan.steps.contains(&UninstallStep::ReloadSystemdUser));
    assert!(plan.steps.iter().any(|step| matches!(
        step,
        UninstallStep::RemovePath {
            purpose: RemovePurpose::NativeRuntimeCache,
            ..
        }
    )));
    assert!(
        plan.steps
            .iter()
            .any(|step| matches!(step, UninstallStep::RemoveBinary { .. }))
    );
    assert!(!plan.steps.iter().any(|step| matches!(
        step,
        UninstallStep::RemovePath {
            purpose: RemovePurpose::ConfigAndIdentity,
            ..
        }
    )));
}

#[test]
fn keep_flags_omit_cache_and_service_helper_paths() {
    let temp = tempfile::tempdir().expect("tempdir");
    let opts = UninstallOptions {
        keep_cache: true,
        keep_service_files: true,
        ..options()
    };
    let plan = plan_uninstall(&opts, &env(temp.path(), UninstallPlatform::Linux));

    assert!(!plan.steps.iter().any(|step| matches!(
        step,
        UninstallStep::RemovePath {
            purpose: RemovePurpose::NativeRuntimeCache
                | RemovePurpose::ServiceEnv
                | RemovePurpose::ServiceRunner
                | RemovePurpose::ServiceConfigDir,
            ..
        }
    )));
}

#[test]
fn purge_config_adds_identity_config_removal() {
    let temp = tempfile::tempdir().expect("tempdir");
    let opts = UninstallOptions {
        purge_config: true,
        ..options()
    };
    let plan = plan_uninstall(&opts, &env(temp.path(), UninstallPlatform::MacOs));

    assert!(plan.steps.iter().any(|step| matches!(
        step,
        UninstallStep::RemovePath {
            purpose: RemovePurpose::ConfigAndIdentity,
            ..
        }
    )));
}

#[test]
fn purge_config_keep_config_conflict_reports_warning() {
    let mut outcome = UninstallOutcome {
        dry_run: false,
        removed: Vec::new(),
        scheduled_removal: Vec::new(),
        already_absent: Vec::new(),
        warnings: Vec::new(),
    };
    let opts = UninstallOptions {
        purge_config: true,
        keep_config: true,
        ..options()
    };

    add_option_warnings(&opts, &mut outcome);

    assert_eq!(
        outcome.warnings,
        vec![
            "--purge-config was ignored because --keep-config was also set; preserving configuration"
                .to_string()
        ]
    );
}

#[test]
fn execute_plan_removes_files_and_directories() {
    let temp = tempfile::tempdir().expect("tempdir");
    let env = env(temp.path(), UninstallPlatform::Other);
    fs::create_dir_all(env.binary_path.parent().expect("binary parent")).expect("bin dir");
    fs::write(&env.binary_path, "binary").expect("binary");
    let cache = env.cache_root.join("mesh-llm/native-runtimes");
    fs::create_dir_all(&cache).expect("cache dir");
    fs::write(cache.join("manifest.json"), "{}").expect("cache file");
    let plan = plan_uninstall(&options(), &env);
    let mut stopped = false;

    let outcome = execute_uninstall_plan(&plan, &mut || {
        stopped = true;
        Ok(())
    })
    .expect("uninstall should execute");

    assert!(stopped);
    assert!(!env.binary_path.exists());
    assert!(!cache.exists());
    assert!(outcome.warnings.is_empty());
}

#[test]
fn binary_removal_rejects_directory_paths() {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut outcome = UninstallOutcome {
        dry_run: false,
        removed: Vec::new(),
        scheduled_removal: Vec::new(),
        already_absent: Vec::new(),
        warnings: Vec::new(),
    };

    let error = remove_binary_for_platform(
        temp.path(),
        UninstallPlatform::Linux,
        Some(temp.path()),
        &mut outcome,
    )
    .expect_err("directories are not valid binary paths");

    assert!(
        error
            .to_string()
            .contains("refusing to remove binary path because it is a directory")
    );
    assert!(temp.path().exists());
}

#[test]
fn windows_current_exe_binary_removal_is_deferred() {
    let temp = tempfile::tempdir().expect("tempdir");
    let binary = temp.path().join("mesh-llm.exe");
    fs::write(&binary, "binary").expect("binary");

    assert_eq!(
        binary_removal_action(&binary, UninstallPlatform::Windows, Some(&binary)),
        BinaryRemovalAction::Defer
    );
    assert_eq!(
        binary_removal_action(&binary, UninstallPlatform::Linux, Some(&binary)),
        BinaryRemovalAction::RemoveNow
    );
}

#[test]
fn execute_plan_leaves_non_empty_service_config_directory() {
    let temp = tempfile::tempdir().expect("tempdir");
    let env = env(temp.path(), UninstallPlatform::Other);
    let service_config_dir = env.config_root.join("mesh-llm");
    fs::create_dir_all(&service_config_dir).expect("service config dir");
    fs::write(service_config_dir.join("service.env"), "MESH=1").expect("service env");
    fs::write(service_config_dir.join("custom.toml"), "owned_by=user").expect("custom file");
    fs::create_dir_all(env.binary_path.parent().expect("binary parent")).expect("bin dir");
    fs::write(&env.binary_path, "binary").expect("binary");
    let plan = plan_uninstall(&options(), &env);

    let outcome = execute_uninstall_plan(&plan, &mut || Ok(())).expect("uninstall");

    assert!(!service_config_dir.join("service.env").exists());
    assert!(service_config_dir.join("custom.toml").exists());
    assert!(service_config_dir.exists());
    assert!(
        outcome
            .warnings
            .iter()
            .any(|warning| warning.contains("leaving non-empty service config directory"))
    );
}

#[test]
fn compact_dry_run_summarizes_without_listing_every_step() {
    let temp = tempfile::tempdir().expect("tempdir");
    let plan = plan_uninstall(&options(), &env(temp.path(), UninstallPlatform::Linux));

    let lines = plain_lines(plan_lines(&plan, false));

    assert_eq!(lines[0], "! Mesh uninstall dry run");
    assert!(lines.iter().any(|line| line == "  Config   preserved"));
    assert!(lines.iter().any(|line| line.starts_with("  Binary   ")));
    assert!(
        lines
            .iter()
            .all(|line| !line.contains("disable and stop systemd user service"))
    );
}

#[test]
fn verbose_dry_run_lists_cleanup_steps() {
    let temp = tempfile::tempdir().expect("tempdir");
    let plan = plan_uninstall(&options(), &env(temp.path(), UninstallPlatform::Linux));

    let lines = plan_lines(&plan, true);

    assert_eq!(lines[0], "Uninstall dry run");
    assert!(
        lines
            .iter()
            .any(|line| line.contains("disable and stop systemd user service"))
    );
}

#[test]
fn compact_outcome_summarizes_counts_without_paths() {
    let temp = tempfile::tempdir().expect("tempdir");
    let removed = temp.path().join("bin/mesh-llm");
    let outcome = UninstallOutcome {
        dry_run: false,
        removed: vec![removed.clone()],
        scheduled_removal: Vec::new(),
        already_absent: vec![temp.path().join("missing")],
        warnings: Vec::new(),
    };

    let lines = plain_lines(outcome_lines(&outcome, false));

    assert_eq!(lines[0], "✓ Mesh uninstall complete");
    assert!(lines.iter().any(|line| line == "  Removed  1 item"));
    assert!(
        lines
            .iter()
            .any(|line| line == "  Skipped  1 already absent")
    );
    assert!(
        lines
            .iter()
            .all(|line| !line.contains(&removed.display().to_string()))
    );
}

#[test]
fn verbose_outcome_lists_removed_paths() {
    let temp = tempfile::tempdir().expect("tempdir");
    let removed = temp.path().join("bin/mesh-llm");
    let outcome = UninstallOutcome {
        dry_run: false,
        removed: vec![removed.clone()],
        scheduled_removal: Vec::new(),
        already_absent: Vec::new(),
        warnings: Vec::new(),
    };

    let lines = outcome_lines(&outcome, true);

    assert_eq!(lines[0], "Mesh uninstall complete");
    assert!(
        lines
            .iter()
            .any(|line| line == &format!("  - {}", removed.display()))
    );
}

#[test]
fn plan_removes_composed_bundle_siblings_before_binary_on_every_platform() {
    let temp = tempfile::tempdir().expect("tempdir");
    for platform in [
        UninstallPlatform::Linux,
        UninstallPlatform::MacOs,
        UninstallPlatform::Windows,
    ] {
        let mut env = env(temp.path(), platform);
        if platform == UninstallPlatform::Windows {
            env.binary_path = temp.path().join("bin/mesh-llm.exe");
        }
        let install_dir = env.binary_path.parent().expect("binary parent");
        let plan = plan_uninstall(&options(), &env);
        let binary_index = plan
            .steps
            .iter()
            .position(|step| matches!(step, UninstallStep::RemoveBinary { .. }))
            .expect("binary removal step");

        for (name, purpose) in [
            (PRODUCT_MANIFEST_FILE, RemovePurpose::ProductManifest),
            (HOST_IMPORTS_FILE, RemovePurpose::HostImportsManifest),
            (
                BUNDLED_NATIVE_RUNTIMES_DIR,
                RemovePurpose::BundledNativeRuntimes,
            ),
        ] {
            let expected = UninstallStep::RemovePath {
                path: install_dir.join(name),
                purpose,
            };
            let index = plan
                .steps
                .iter()
                .position(|step| step == &expected)
                .unwrap_or_else(|| panic!("missing {name} step on {platform:?}"));
            assert!(
                index < binary_index,
                "{name} must be removed before binary on {platform:?}"
            );
        }

        let verbose_lines = plan_lines(&plan, true);
        assert!(
            verbose_lines
                .iter()
                .any(|line| line.contains("product-manifest.json")),
            "verbose dry run should list product-manifest.json"
        );
        assert!(
            verbose_lines
                .iter()
                .any(|line| line.contains("host-imports.json")),
            "verbose dry run should list host-imports.json"
        );
        assert!(
            verbose_lines
                .iter()
                .any(|line| line.contains("bundled native runtimes")),
            "verbose dry run should list bundled native runtimes"
        );
    }
}

#[test]
fn keep_cache_preserves_runtime_cache_but_still_removes_installed_bundle_siblings() {
    let temp = tempfile::tempdir().expect("tempdir");
    let opts = UninstallOptions {
        keep_cache: true,
        ..options()
    };
    let plan = plan_uninstall(&opts, &env(temp.path(), UninstallPlatform::Linux));

    assert!(!plan.steps.iter().any(|step| matches!(
        step,
        UninstallStep::RemovePath {
            purpose: RemovePurpose::NativeRuntimeCache,
            ..
        }
    )));
    for purpose in [
        RemovePurpose::ProductManifest,
        RemovePurpose::HostImportsManifest,
        RemovePurpose::BundledNativeRuntimes,
    ] {
        assert!(plan.steps.iter().any(|step| matches!(
            step,
            UninstallStep::RemovePath { purpose: p, .. } if *p == purpose
        )));
    }
}

#[test]
fn execute_plan_removes_composed_bundle_siblings_and_leaves_install_dir_and_user_files() {
    let temp = tempfile::tempdir().expect("tempdir");
    let env = env(temp.path(), UninstallPlatform::Other);
    let install_dir = env.binary_path.parent().expect("binary parent");
    let bundled_runtime = install_dir.join("native-runtimes/linux-x86_64-cpu");
    fs::create_dir_all(&bundled_runtime).expect("bundled runtime dir");
    fs::write(&env.binary_path, "binary").expect("binary");
    fs::write(install_dir.join("product-manifest.json"), "{}").expect("product manifest");
    fs::write(install_dir.join("host-imports.json"), "{}").expect("host imports");
    fs::write(bundled_runtime.join("libllama.so"), "so").expect("runtime lib");
    let user_script = install_dir.join("my-custom-script.sh");
    fs::write(&user_script, "#!/bin/sh\necho hi\n").expect("user script");

    let plan = plan_uninstall(&options(), &env);
    let outcome = execute_uninstall_plan(&plan, &mut || Ok(())).expect("uninstall");

    assert!(!env.binary_path.exists());
    assert!(!install_dir.join("product-manifest.json").exists());
    assert!(!install_dir.join("host-imports.json").exists());
    assert!(!install_dir.join("native-runtimes").exists());
    assert!(install_dir.exists(), "install directory must be preserved");
    assert!(
        user_script.exists(),
        "unrelated user files in install directory must be preserved"
    );
    assert!(outcome.warnings.is_empty());
}
