use super::*;
use hf_hub::RepoTypeModel;
use rand::{RngExt, distr::Alphanumeric, rng};
use skippy_model_hf::store::{
    huggingface_hub_cache_dir, huggingface_identity_for_path, huggingface_repo_folder_name,
    model_ref_for_path,
};
use std::fs;
use tempfile::{TempDir, tempdir};

struct CacheFixtureGuard {
    repo_root: PathBuf,
}

impl Drop for CacheFixtureGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.repo_root);
    }
}

fn write_local_gguf_file(dir: &TempDir, name: &str) -> PathBuf {
    let path = dir.path().join(name);
    fs::write(&path, b"GGUF").unwrap();
    path
}

fn random_suffix() -> String {
    rng()
        .sample_iter(Alphanumeric)
        .take(10)
        .map(char::from)
        .collect()
}

fn write_hf_cache_gguf(revision: &str, file: &str) -> (CacheFixtureGuard, String, PathBuf) {
    let repo = format!("meshllm-gpu-tune-tests-{}", random_suffix());
    let repo_id = format!("meshllm/{repo}");
    let repo_root =
        huggingface_hub_cache_dir().join(huggingface_repo_folder_name(&repo_id, RepoTypeModel));
    let snapshot_dir = repo_root.join("snapshots").join(revision);
    let path = snapshot_dir.join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"GGUF").unwrap();
    (CacheFixtureGuard { repo_root }, repo_id, path)
}

fn mesh_config_with_models(models: &[String]) -> MeshConfig {
    MeshConfig {
        models: models
            .iter()
            .cloned()
            .map(|model| mesh_llm_config::ModelConfigEntry {
                model,
                ..mesh_llm_config::ModelConfigEntry::default()
            })
            .collect(),
        ..MeshConfig::default()
    }
}

#[test]
fn gpu_tune_local_resolver_handles_paths_cache_refs_configured_misses_and_duplicates() {
    let cache = tempdir().unwrap();
    let child = "gpus::tune_resolver::tests::local_resolver_private_cache_child";
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", child, "--ignored", "--nocapture"])
        .current_dir(cache.path())
        .env("HF_HUB_CACHE", cache.path())
        .env("MESH_TUNE_RESOLVER_TEST_CACHE", cache.path())
        .env("MESH_LLM_HASH_CACHE_DIR", cache.path().join("hashes"))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{child} failed:\n{stdout}{stderr}");
    assert!(
        stdout.contains("test result: ok. 1 passed"),
        "{child} did not run:\n{stdout}{stderr}"
    );
}

#[test]
#[ignore = "executed by the resolver test in a child with a private cache"]
fn local_resolver_private_cache_child() {
    let cache = std::env::var_os("MESH_TUNE_RESOLVER_TEST_CACHE")
        .expect("run this fixture through the parent resolver test");
    assert_eq!(huggingface_hub_cache_dir(), PathBuf::from(cache));
    let temp = tempdir().unwrap();
    let local_path = write_local_gguf_file(&temp, "sample.gguf");
    let (_cache_guard, repo_id, cached_path) =
        write_hf_cache_gguf("rev-123", "Q4_K_M/example-model-Q4_K_M.gguf");
    let cached_ref = model_ref_for_path(&cached_path);
    let expected_identity = huggingface_identity_for_path(&cached_path).unwrap();
    let config =
        mesh_config_with_models(&[cached_ref.clone(), "missing-configured-model".to_string()]);

    let explicit = resolve_explicit_tune_targets(
        &config,
        &[
            local_path.display().to_string(),
            cached_ref.clone(),
            cached_path.display().to_string(),
            local_path.display().to_string(),
        ],
    );
    let configured = resolve_configured_tune_targets(&config);

    assert_eq!(explicit.resolved.len(), 2);
    assert_eq!(explicit.duplicates.len(), 2);
    assert!(explicit.errors.is_empty());
    assert_eq!(configured.resolved.len(), 1);
    assert_eq!(configured.errors.len(), 1);
    assert_eq!(configured.errors[0].input, "missing-configured-model");

    let filesystem_target = explicit
        .resolved
        .iter()
        .find(|target| target.resolved_path == local_path.canonicalize().unwrap())
        .unwrap();
    assert_eq!(
        filesystem_target.selection,
        TuneTargetSelection::Explicit { configured: false }
    );

    let cache_target = explicit
        .resolved
        .iter()
        .find(|target| {
            matches!(
                target.local_source,
                LocalTargetSource::HuggingFaceCache { .. }
            )
        })
        .unwrap();
    assert!(cache_target.canonical_model_ref.starts_with(&repo_id));
    assert_eq!(cache_target.config_matches.len(), 1);
    match &cache_target.local_source {
        LocalTargetSource::HuggingFaceCache { canonical_ref } => {
            assert_eq!(canonical_ref, &expected_identity.canonical_ref);
        }
        LocalTargetSource::FilesystemPath { .. } => panic!("expected cache target"),
    }

    // A node lists a local GGUF by content, and that name can end up in the config.
    let loose = crate::gpus::tune_runner::tests::write_valid_tune_fixture(
        &huggingface_hub_cache_dir(),
        "loose.gguf",
    );
    let package = mesh_llm_skippy_adapter::synthetic_direct_gguf_package("loose", &loose).unwrap();
    let content_ref =
        mesh_llm_skippy_adapter::local_gguf::content_ref(&package.source_model_sha256);
    let configured = resolve_configured_tune_targets(&mesh_config_with_models(&[content_ref]));
    assert!(configured.errors.is_empty(), "{:?}", configured.errors);
    assert_eq!(
        configured.resolved[0].resolved_path,
        loose.canonicalize().unwrap()
    );
}

#[test]
fn gpu_tune_rejects_remote_only_refs_without_download() {
    let resolution = resolve_explicit_tune_targets_with_probe_for_tests(
        &MeshConfig::default(),
        &[
            "hf://meshllm/example@rev/Q4_K_M/model.gguf".to_string(),
            "missing-bare-name".to_string(),
        ],
        &|input| panic!("remote resolution should not be attempted for {input}"),
    );

    assert!(resolution.resolved.is_empty());
    assert!(resolution.duplicates.is_empty());
    assert_eq!(resolution.errors.len(), 2);
    assert_eq!(
        resolution.errors[0].reason,
        TuneTargetResolveReason::RemoteRefRequiresDownload
    );
    assert_eq!(
        resolution.errors[1].reason,
        TuneTargetResolveReason::NotFoundLocally
    );
    assert!(resolution.errors[0].to_string().contains("local-only"));
    assert!(
        resolution.errors[1]
            .to_string()
            .contains("missing-bare-name")
    );
}
