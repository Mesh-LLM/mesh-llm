//! Write-path tests for `gpus tune apply`.
//!
//! Fixture configs render model paths through `toml_edit`, the same writer
//! `ConfigStore` uses, instead of quoting them by hand. A Windows path carries
//! backslashes, and inside a TOML basic string those are escape sequences, so
//! `model = "\\?\C:\Users\..."` fails to parse before the behaviour under
//! test ever runs. Hand-quoting with a literal string trades that for a second
//! trap, because a literal string cannot hold the `'` a Windows user name may
//! contain. Letting `toml_edit` choose the quoting covers both, and matches
//! what the command writes back.

use crate::gpus::tune_apply::{PreparedTunePlan, apply_prepared_tune_plans};
use mesh_llm_config::{ConfigStore, parse_config_toml};
use tempfile::tempdir;
use toml_edit::DocumentMut;

use super::*;

/// Render `path` as a TOML value, letting `toml_edit` pick a quoting style
/// that needs no escaping. This is the same rendering `ConfigStore` performs
/// when it writes a model path back.
fn toml_path_value(path: &std::path::Path) -> String {
    toml_edit::value(path.display().to_string()).to_string()
}

// Resolving even a local GGUF can scan the entire Hugging Face cache.
fn in_private_cache(test: &str) -> bool {
    let cache = tempdir().unwrap();
    mesh_llm_config::env_override_in_child_for_test(
        &format!("{}::{test}", module_path!()),
        "HF_HUB_CACHE",
        cache.path().to_str().unwrap(),
    )
}

#[test]
fn gpu_tune_apply_preserves_comments_and_writes_nested_fields() {
    if !in_private_cache("gpu_tune_apply_preserves_comments_and_writes_nested_fields") {
        return;
    }
    let temp = tempdir().expect("tempdir should be created");
    let model_path = write_local_gguf_file(temp.path(), "configured.gguf");
    let canonical_model_path = model_path
        .canonicalize()
        .expect("fixture path should canonicalize");
    let raw_config = format!(
        "# keep header\nversion = 1\n\n[gpu]\nassignment = \"pinned\"\n\n[telemetry]\nservice_name = \"keep-me\"\n\n[defaults.model_fit]\nctx_size = 16384\nbatch = 384\n\n[defaults.hardware]\nfit_target_mib = 12288\n\n[[models]]\nmodel = {}\n# keep row comment\nctx_size = 8192\ngpu_id = \"pci:0000:00:00.0\"\n",
        toml_path_value(&canonical_model_path)
    );
    let config_path = temp.path().join("config.toml");
    std::fs::write(&config_path, raw_config).expect("fixture config should be written");
    let config = parse_config_toml(
        &std::fs::read_to_string(&config_path).expect("fixture config should be readable"),
    )
    .expect("fixture config should parse");
    let target = configured_target(&canonical_model_path, 0);
    let plan = prepare(&config, target, TuneApplyMode::ApplyMissing);

    let store = ConfigStore::open(&config_path);
    let written =
        apply_prepared_tune_plans(&store, &config, &[plan]).expect("tune apply should succeed");

    assert_eq!(written, 1);
    let written_toml =
        std::fs::read_to_string(&config_path).expect("written config should be readable");
    assert!(written_toml.contains("# keep header"));
    assert!(written_toml.contains("# keep row comment"));
    assert!(written_toml.contains("service_name = \"keep-me\""));

    let (prefix, model_fit_and_rest) = written_toml
        .split_once("[models.model_fit]")
        .expect("model_fit section should be written");
    let (model_fit_section, hardware_section) = model_fit_and_rest
        .split_once("[models.hardware]")
        .expect("hardware section should be written");

    assert!(prefix.contains("ctx_size = 8192"));
    assert!(prefix.contains("gpu_id = \"pci:0000:00:00.0\""));
    for setting in [
        "cache_type_k = \"q8_0\"",
        "cache_type_v = \"q8_0\"",
        "flash_attention = \"enabled\"",
        "ubatch = 512",
    ] {
        assert!(
            !prefix.lines().any(|line| line.trim() == setting),
            "{setting}"
        );
        assert!(
            model_fit_section.lines().any(|line| line.trim() == setting),
            "{setting}"
        );
    }
    assert!(
        !model_fit_section
            .lines()
            .any(|line| line.trim_start().starts_with("ctx_size ="))
    );
    assert!(
        !model_fit_section
            .lines()
            .any(|line| line.trim_start().starts_with("batch ="))
    );
    assert!(
        hardware_section
            .lines()
            .any(|line| line.trim() == "gpu_layers = -1")
    );
    assert!(
        !hardware_section
            .lines()
            .any(|line| line.trim_start().starts_with("fit_target_mib ="))
    );

    let loaded = store
        .load()
        .expect("written config should validate through ConfigStore");
    assert_eq!(loaded.models.len(), 1);
}

#[test]
fn gpu_tune_apply_appends_unconfigured_local_target_with_canonical_path() {
    if !in_private_cache("gpu_tune_apply_appends_unconfigured_local_target_with_canonical_path") {
        return;
    }
    let temp = tempdir().expect("tempdir should be created");
    let model_path = write_local_gguf_file(temp.path(), "append-only.gguf");
    let canonical_model_path = model_path
        .canonicalize()
        .expect("fixture path should canonicalize");
    let config_path = temp.path().join("config.toml");
    std::fs::write(&config_path, "# append test\nversion = 1\n")
        .expect("fixture config should be written");
    let config = mesh_llm_config::MeshConfig::default();
    let target = appended_target(&canonical_model_path);
    let plan = prepare(&config, target, TuneApplyMode::ApplyMissing);

    let store = ConfigStore::open(&config_path);
    let written =
        apply_prepared_tune_plans(&store, &config, &[plan]).expect("append apply should succeed");

    assert_eq!(written, 1);
    let edited_doc = std::fs::read_to_string(&config_path)
        .expect("written config should be readable")
        .parse::<DocumentMut>()
        .expect("written config should remain valid TOML");
    let appended_model = edited_doc["models"]
        .as_array_of_tables()
        .and_then(|models| models.get(0))
        .and_then(|row| row.get("model"))
        .and_then(|item| item.as_str())
        .expect("appended row should carry the model path");
    assert_eq!(appended_model, canonical_model_path.display().to_string());
    let edited = edited_doc.to_string();
    assert!(edited.contains("[models.model_fit]"));
    assert!(edited.contains("cache_type_k = \"q8_0\""));
}

#[test]
fn gpu_tune_apply_missing_preserves_legacy_manual_model_fit_fields() {
    if !in_private_cache("gpu_tune_apply_missing_preserves_legacy_manual_model_fit_fields") {
        return;
    }
    let temp = tempdir().expect("tempdir should be created");
    let model_path = write_local_gguf_file(temp.path(), "legacy-manual.gguf");
    let canonical_model_path = model_path
        .canonicalize()
        .expect("fixture path should canonicalize");
    let raw_config = format!(
        "version = 1\n\n[[models]]\nmodel = {}\nctx_size = 8192\nbatch = 256\nubatch = 64\ncache_type_k = \"f16\"\ncache_type_v = \"f16\"\nflash_attention = \"disabled\"\n",
        toml_path_value(&canonical_model_path)
    );
    let config_path = temp.path().join("config.toml");
    std::fs::write(&config_path, &raw_config).expect("fixture config should be written");
    let config = parse_config_toml(
        &std::fs::read_to_string(&config_path).expect("fixture config should be readable"),
    )
    .expect("fixture config should parse");
    let target = configured_target(&canonical_model_path, 0);
    let plan = prepare(&config, target, TuneApplyMode::ApplyMissing);

    let store = ConfigStore::open(&config_path);
    let written =
        apply_prepared_tune_plans(&store, &config, &[plan]).expect("tune apply should succeed");

    assert_eq!(written, 1);
    let edited = std::fs::read_to_string(&config_path).expect("written config should be readable");
    assert!(edited.contains("ctx_size = 8192"));
    assert!(edited.contains("batch = 256"));
    assert!(edited.contains("ubatch = 64"));
    assert!(edited.contains("cache_type_k = \"f16\""));
    assert!(edited.contains("cache_type_v = \"f16\""));
    assert!(edited.contains("flash_attention = \"disabled\""));
    assert!(edited.contains("[models.hardware]"));
    assert!(!edited.contains("[models.model_fit]"));
}

#[test]
fn gpu_tune_replace_existing_writes_nested_recommendations_over_legacy_manual_fields() {
    if !in_private_cache(
        "gpu_tune_replace_existing_writes_nested_recommendations_over_legacy_manual_fields",
    ) {
        return;
    }
    let temp = tempdir().expect("tempdir should be created");
    let model_path = write_local_gguf_file(temp.path(), "legacy-replace.gguf");
    let canonical_model_path = model_path
        .canonicalize()
        .expect("fixture path should canonicalize");
    let raw_config = format!(
        "version = 1\n\n[[models]]\nmodel = {}\nctx_size = 8192\nbatch = 256\nubatch = 64\ncache_type_k = \"f16\"\ncache_type_v = \"f16\"\nflash_attention = \"disabled\"\n",
        toml_path_value(&canonical_model_path)
    );
    let config_path = temp.path().join("config.toml");
    std::fs::write(&config_path, &raw_config).expect("fixture config should be written");
    let config = parse_config_toml(
        &std::fs::read_to_string(&config_path).expect("fixture config should be readable"),
    )
    .expect("fixture config should parse");
    let target = configured_target(&canonical_model_path, 0);
    let plan = prepare(&config, target, TuneApplyMode::ReplaceExisting);

    let store = ConfigStore::open(&config_path);
    let written = apply_prepared_tune_plans(&store, &config, &[plan])
        .expect("replace-existing apply should succeed");

    assert_eq!(written, 1);
    let edited = std::fs::read_to_string(&config_path).expect("written config should be readable");
    assert!(edited.contains("[models.model_fit]"));
    assert!(edited.contains("cache_type_k = \"q8_0\""));
    assert!(edited.contains("cache_type_v = \"q8_0\""));
    assert!(edited.contains("flash_attention = \"enabled\""));
    let loaded = store
        .load()
        .expect("written config should validate through ConfigStore");
    let model_fit = loaded.models[0]
        .model_fit
        .as_ref()
        .expect("replace-existing should write nested model_fit overrides");
    assert_eq!(model_fit.cache_type_k.as_deref(), Some("q8_0"));
    assert_eq!(model_fit.cache_type_v.as_deref(), Some("q8_0"));
    assert_eq!(model_fit.ctx_size, Some(65_536));
    assert_eq!(model_fit.batch, Some(2048));
    assert_eq!(model_fit.ubatch, Some(512));
}

#[test]
fn gpu_tune_apply_fixtures_survive_a_model_path_holding_a_single_quote() {
    let temp = tempdir().expect("tempdir should be created");
    let model_path = write_local_gguf_file(temp.path(), "o'brien-model.gguf");
    let canonical_model_path = model_path
        .canonicalize()
        .expect("fixture path should canonicalize");
    let raw_config = format!(
        "version = 1\n\n[[models]]\nmodel = {}\nctx_size = 8192\n",
        toml_path_value(&canonical_model_path)
    );

    parse_config_toml(&raw_config).expect("a quoted path should still parse as config TOML");

    let rendered = raw_config
        .parse::<DocumentMut>()
        .expect("fixture should be valid TOML");
    let model = rendered["models"]
        .as_array_of_tables()
        .and_then(|models| models.get(0))
        .and_then(|row| row.get("model"))
        .and_then(|item| item.as_str())
        .expect("fixture row should carry the model path");
    assert_eq!(model, canonical_model_path.display().to_string());
}

fn prepare(
    config: &mesh_llm_config::MeshConfig,
    target: crate::gpus::tune_resolver::ResolvedTuneTarget,
    apply_mode: TuneApplyMode,
) -> PreparedTunePlan {
    let plan = build_tune_plan(TuneRecommendationInput {
        apply_mode,
        config,
        target: &target,
        metadata: &sample_metadata(8 * gib(), 32, 65_536, 0),
        hardware: &gpu_hardware(24 * gib()),
        survey: &survey_with_gpu(24 * gib(), 64 * gib()),
    });
    assert!(!plan.config_edits().is_empty());
    PreparedTunePlan::new(target, plan)
}

fn assert_replan(
    store: &ConfigStore,
    config: &mesh_llm_config::MeshConfig,
    plans: &[PreparedTunePlan],
    edited: &str,
) {
    std::fs::write(store.path(), edited).unwrap();
    let error = apply_prepared_tune_plans(store, config, plans).expect_err("stale plan");
    assert!(error.to_string().contains("replan"), "{error:#}");
    assert_eq!(std::fs::read_to_string(store.path()).unwrap(), edited);
}

#[test]
fn gpu_tune_apply_rejects_reordered_removed_or_ambiguous_rows() {
    if !in_private_cache("gpu_tune_apply_rejects_reordered_removed_or_ambiguous_rows") {
        return;
    }
    let temp = tempdir().unwrap();
    let a = write_local_gguf_file(temp.path(), "a.gguf")
        .canonicalize()
        .unwrap();
    let b = write_local_gguf_file(temp.path(), "b.gguf")
        .canonicalize()
        .unwrap();
    let first = format!("[[models]]\nmodel = {}\n", toml_path_value(&a));
    let second = format!("[[models]]\nmodel = {}\n", toml_path_value(&b));
    let store = ConfigStore::open(temp.path().join("config.toml"));
    let config = parse_config_toml(&format!("{first}{second}")).unwrap();
    let plans = [prepare(
        &config,
        configured_target(&a, 0),
        TuneApplyMode::ApplyMissing,
    )];
    for edited in [
        format!("{second}{first}"),
        second,
        format!("{first}{first}"),
    ] {
        assert_replan(&store, &config, &plans, &edited);
    }
}

#[test]
fn gpu_tune_apply_rejects_filled_fields_and_profile_changes_across_the_batch() {
    if !in_private_cache(
        "gpu_tune_apply_rejects_filled_fields_and_profile_changes_across_the_batch",
    ) {
        return;
    }
    let temp = tempdir().unwrap();
    let a = write_local_gguf_file(temp.path(), "a.gguf")
        .canonicalize()
        .unwrap();
    // A cached model keeps its repository and revision when the file changes.
    let snapshot = std::path::PathBuf::from(std::env::var_os("HF_HUB_CACHE").unwrap())
        .join("models--meshllm--fixture/snapshots/rev-123");
    std::fs::create_dir_all(&snapshot).unwrap();
    let b = write_local_gguf_file(&snapshot, "b.gguf")
        .canonicalize()
        .unwrap();
    let rows = format!(
        "[[models]]\nmodel = {}\n[[models]]\nmodel = {}\n",
        toml_path_value(&a),
        toml_path_value(&b)
    );
    let store = ConfigStore::open(temp.path().join("config.toml"));
    let config = parse_config_toml(&rows).unwrap();
    let plans = [
        prepare(
            &config,
            configured_target(&a, 0),
            TuneApplyMode::ApplyMissing,
        ),
        prepare(
            &config,
            configured_target(&b, 1),
            TuneApplyMode::ApplyMissing,
        ),
    ];
    for edit in [
        "[models.model_fit]\nctx_size = 4096",
        "batch = 128",
        "[models.hardware]\nmlock = true",
        "[models.throughput]\nparallel = 2",
        "[defaults.model_fit]\nbatch = 256",
        "[defaults.hardware]\ncpu_moe = true",
        "[defaults.hardware]\nn_cpu_moe = 2",
        "[defaults.throughput]\nparallel = 2",
        "[models.speculative]\nmode = \"disabled\"",
        "[defaults.speculative]\nmode = \"disabled\"",
    ] {
        let edited = format!("{rows}{edit}\n");
        parse_config_toml(&edited).expect("valid concurrent edit");
        assert_replan(&store, &config, &plans, &edited);
    }
    let unrelated = format!(
        "{rows}[defaults.throughput]\nthreads = 4\n# concurrent edit\n[telemetry]\nservice_name = 'other'\n"
    );
    std::fs::write(store.path(), &unrelated).unwrap();
    assert_eq!(
        apply_prepared_tune_plans(&store, &config, &plans).unwrap(),
        2
    );
    let saved = std::fs::read_to_string(store.path()).unwrap();
    assert!(saved.contains("threads = 4"));
    assert!(saved.contains("# concurrent edit"));
    assert!(saved.contains("service_name = 'other'"));
    assert_eq!(saved.matches("[models.hardware]").count(), 2);

    std::fs::write(&b, b"GGUF replacement").unwrap();
    assert_eq!(
        configured_target(&b, 1).canonical_model_ref,
        plans[1].target.canonical_model_ref
    );
    assert_replan(&store, &config, &plans, &rows);
}

#[cfg(any(unix, windows))]
#[test]
fn gpu_tune_rejects_delete_then_rename_or_copy_with_preserved_times() {
    if !in_private_cache("gpu_tune_rejects_delete_then_rename_or_copy_with_preserved_times") {
        return;
    }
    #[cfg(windows)]
    use std::os::windows::fs::FileTimesExt;

    for copy in [false, true] {
        let temp = tempdir().unwrap();
        let path = write_local_gguf_file(temp.path(), "model.gguf")
            .canonicalize()
            .unwrap();
        let store = ConfigStore::open(temp.path().join("config.toml"));
        let raw = format!("[[models]]\nmodel = {}\n", toml_path_value(&path));
        let config = parse_config_toml(&raw).unwrap();
        let plan = prepare(
            &config,
            configured_target(&path, 0),
            TuneApplyMode::ApplyMissing,
        );
        let before = std::fs::metadata(&path).unwrap();
        let replacement = temp.path().join("replacement.gguf");
        std::fs::write(&replacement, b"GGU2").unwrap();
        // Keep the unlinked inode from being recycled by the copy on Unix.
        #[cfg(unix)]
        let _original = std::fs::File::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        if copy {
            std::fs::copy(&replacement, &path).unwrap();
        } else {
            std::fs::rename(&replacement, &path).unwrap();
        }
        let times = std::fs::FileTimes::new().set_modified(before.modified().unwrap());
        // Reproduce NTFS creation-time tunneling without relying on its timing window.
        #[cfg(windows)]
        let times = times.set_created(before.created().unwrap());
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_times(times)
            .unwrap();
        let after = std::fs::metadata(&path).unwrap();
        assert_eq!(after.len(), before.len());
        assert_eq!(after.modified().unwrap(), before.modified().unwrap());
        #[cfg(windows)]
        assert_eq!(after.created().unwrap(), before.created().unwrap());
        assert_eq!(
            configured_target(&path, 0).canonical_model_ref,
            plan.target.canonical_model_ref
        );
        assert_replan(&store, &config, &[plan], &raw);
    }
}

#[test]
fn gpu_tune_rechecks_append_and_explicit_replacement() {
    if !in_private_cache("gpu_tune_rechecks_append_and_explicit_replacement") {
        return;
    }
    let temp = tempdir().unwrap();
    let a = write_local_gguf_file(temp.path(), "a.gguf")
        .canonicalize()
        .unwrap();
    let row = format!("[[models]]\nmodel = {}\n", toml_path_value(&a));
    let store = ConfigStore::open(temp.path().join("config.toml"));
    let empty = mesh_llm_config::MeshConfig::default();
    let append = prepare(&empty, appended_target(&a), TuneApplyMode::ApplyMissing);
    assert_replan(&store, &empty, &[append], &row);

    let config = parse_config_toml(&format!("{row}ctx_size = 8192\n")).unwrap();
    let replace = prepare(
        &config,
        configured_target(&a, 0),
        TuneApplyMode::ReplaceExisting,
    );
    for edit in ["ctx_size = 4096", "[models.model_fit]\nctx_size = 4096"] {
        assert_replan(
            &store,
            &config,
            std::slice::from_ref(&replace),
            &format!("{row}{edit}\n"),
        );
    }

    // A profile can preserve ubatch even when replacing other recommendations.
    let profile = format!("{row}[defaults.throughput]\ntuning_profile = 'throughput'\n");
    let profiled = parse_config_toml(&profile).unwrap();
    let plan = prepare(
        &profiled,
        configured_target(&a, 0),
        TuneApplyMode::ReplaceExisting,
    );
    assert_replan(
        &store,
        &profiled,
        &[plan],
        &format!("{profile}[defaults.model_fit]\nubatch = 128\n"),
    );

    // Moving a legacy field to its nested spelling preserves the planned value.
    std::fs::write(
        store.path(),
        format!("{row}[models.model_fit]\nctx_size = 8192\n[defaults.model_fit]\nbatch = 256\nubatch = 128\n"),
    )
    .unwrap();
    assert_eq!(
        apply_prepared_tune_plans(&store, &config, &[replace]).unwrap(),
        1
    );
    let saved = store.load().unwrap();
    assert_eq!(saved.models[0].ctx_size, Some(65_536));
    assert_eq!(saved.models[0].batch, Some(2048));
    assert_eq!(saved.models[0].ubatch, Some(512));
    assert_eq!(saved.defaults.unwrap().model_fit.unwrap().batch, Some(256));
}

#[test]
fn gpu_tune_apply_compares_defaults_for_each_target() {
    if !in_private_cache("gpu_tune_apply_compares_defaults_for_each_target") {
        return;
    }
    let temp = tempdir().unwrap();
    let store = ConfigStore::open(temp.path().join("config.toml"));
    let a = write_local_gguf_file(temp.path(), "a.gguf")
        .canonicalize()
        .unwrap();
    let b = write_local_gguf_file(temp.path(), "b.gguf")
        .canonicalize()
        .unwrap();
    let rows = format!(
        "[[models]]\nmodel = {}\nbatch = 512\n[[models]]\nmodel = {}\n",
        toml_path_value(&a),
        toml_path_value(&b)
    );
    for second_override in ["", "[models.model_fit]\nbatch = 512\n"] {
        let raw = format!("{rows}{second_override}[defaults.model_fit]\nbatch = 128\n");
        let config = parse_config_toml(&raw).unwrap();
        let plans = [
            prepare(
                &config,
                configured_target(&a, 0),
                TuneApplyMode::ApplyMissing,
            ),
            prepare(
                &config,
                configured_target(&b, 1),
                TuneApplyMode::ApplyMissing,
            ),
        ];
        let edited = raw.replace("batch = 128", "batch = 256");
        if second_override.is_empty() {
            assert_replan(&store, &config, &plans, &edited);
        } else {
            std::fs::write(store.path(), edited).unwrap();
            assert_eq!(
                apply_prepared_tune_plans(&store, &config, &plans).unwrap(),
                2
            );
            let saved = store.load().unwrap();
            assert_eq!(saved.defaults.unwrap().model_fit.unwrap().batch, Some(256));
            assert!(saved.models.iter().all(|row| row.batch == Some(512)));
        }
    }
}
