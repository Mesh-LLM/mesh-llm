//! Which `[[models]]` rows a runtime load reference selects.

use crate::mesh::model_identity::identity_from_model_source;
use crate::models::download_policy::{effective_sources_for_target, with_scoped_download_sources};
use crate::models::remote_catalog::find_cached_model_exact;
use crate::models::{find_model_path, model_ref_for_path};
use anyhow::Result;
use mesh_llm_config::{MeshConfig, ModelConfigEntry};
use mesh_llm_events::{OutputEvent, emit_event};
use mesh_llm_skippy_adapter::local_gguf::content_ref_for_path;
use skippy_model_ref::package_reference::PackageReference;
use skippy_model_resolver::{format_huggingface_exact_ref, parse_huggingface_file_ref};
use std::cell::LazyCell;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::SystemTime;

const LOCAL_GGUF: &str = "local-gguf/";

fn native_rows(config: &MeshConfig) -> impl Iterator<Item = &ModelConfigEntry> {
    config.models.iter().filter(|row| row.provider.is_none())
}

/// Native rows for `reference`: those spelled exactly like it, or else those
/// that name the same model another way.
pub(in crate::runtime) fn rows_for_model<'a>(
    config: &'a MeshConfig,
    reference: &str,
) -> Result<Vec<&'a ModelConfigEntry>> {
    let exact: Vec<_> = native_rows(config)
        .filter(|row| row.model == reference)
        .collect();
    if !exact.is_empty() {
        return Ok(exact);
    }
    // Looking a name up can walk the whole Hugging Face cache, so only do it for a local row.
    let file = LazyCell::new(|| local_file(reference));
    let names = LazyCell::new(|| {
        let mut names = file.as_deref().map(local_gguf_names).unwrap_or_default();
        // Known once a load has hashed the file; this never hashes it.
        names.extend(file.as_deref().and_then(content_ref_for_path));
        names
    });
    let same: Vec<_> = native_rows(config)
        .filter(|row| {
            let path = Path::new(&row.model);
            if row.model.starts_with(LOCAL_GGUF) {
                // The file of a row's name can't be looked up until a load has named it.
                names.contains(&row.model)
            } else if path.exists() {
                file.as_deref().is_some_and(|file| is_same_file(path, file))
            } else {
                // A load opens an existing file before it reads the text as a remote ref.
                !Path::new(reference).exists() && names_same_remote_model(&row.model, reference)
            }
        })
        .collect();
    if let Some(other) = same.iter().find(|row| row.model != same[0].model) {
        anyhow::bail!(
            "{reference} matches two configured models, {} and {}; load one of them by its configured name",
            same[0].model,
            other.model
        );
    }
    Ok(same)
}

/// Run `download` with the row's own `download_sources`, which are kept under the row's name.
pub(super) async fn with_download_sources_of<T>(
    row: Option<&ModelConfigEntry>,
    download: impl Future<Output = T>,
) -> T {
    match row.filter(|row| row.download_sources.is_some()) {
        Some(row) => {
            let sources = effective_sources_for_target(Some(&row.model), None);
            with_scoped_download_sources(sources, download).await
        }
        None => download.await,
    }
}

/// Say so when a load that no row matched may be for a configured model.
pub(super) fn warn_about_skipped_row(config: &MeshConfig, reference: &str) {
    if let Some(row) = skipped_row(config, reference) {
        let _ = emit_event(OutputEvent::Warning {
            message: format!(
                "No [[models]] settings apply to {reference}. The entry {row} is for the same repository but may open another file; load {row} to use its settings."
            ),
            context: Some(format!("model={reference}")),
        });
    }
}

fn skipped_row<'a>(config: &'a MeshConfig, reference: &str) -> Option<&'a str> {
    let repo = remote_models(reference).into_iter().next()?.repo;
    native_rows(config)
        .map(|row| row.model.as_str())
        .find(|row| remote_models(row).iter().any(|model| model.repo == repo))
}

/// The existing file that `reference` names, by its path or by a `local-gguf/` name.
fn local_file(reference: &str) -> Option<PathBuf> {
    let path = if reference.starts_with(LOCAL_GGUF) {
        find_model_path(reference)
    } else {
        PathBuf::from(reference)
    };
    path.exists().then_some(path)
}

fn is_same_file(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// The `local-gguf/` names of `file`: as spelled, and as a load names it, without links.
fn local_gguf_names(file: &Path) -> Vec<String> {
    /// The spelling, target, size and time of a file.
    type Version = (OsString, PathBuf, u64, SystemTime);
    /// The last file and its names. Each name takes a walk through the whole Hugging Face
    /// cache, and one load asks for them several times.
    static LAST: Mutex<Option<(Version, Vec<String>)>> = Mutex::new(None);

    let resolved = file.canonicalize().unwrap_or_else(|_| file.to_path_buf());
    let key = file.metadata().and_then(|metadata| {
        let modified = metadata.modified()?;
        Ok((file.into(), resolved.clone(), metadata.len(), modified))
    });
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let (Some((known, names)), Ok(key)) = (&*last, &key)
        && known == key
    {
        return names.clone();
    }
    let mut names = vec![model_ref_for_path(file)];
    // A name depends on the exact spelling, while equal paths can be spelled differently.
    if resolved.as_os_str() != file.as_os_str() {
        names.push(model_ref_for_path(&resolved));
    }
    *last = key.ok().map(|key| (key, names.clone()));
    names
}

fn names_same_remote_model(row: &str, reference: &str) -> bool {
    let (row, reference) = (remote_models(row), remote_models(reference));
    // Two files can share a full ref such as `repo:f16`, so two catalog names match by file.
    row.first().is_some_and(|file| reference.contains(file))
        || reference.first().is_some_and(|file| row.contains(file))
}

/// What `reference` opens. A catalog name stands for its file, listed first, and its model's
/// full ref.
fn remote_models(reference: &str) -> Vec<RemoteModel> {
    // shortcut: a node that has never fetched the catalog knows no catalog names,
    // fetch it here if a first load must match one.
    let catalog = (!reference.contains('/'))
        .then(|| find_cached_model_exact(reference))
        .flatten();
    let refs = match catalog {
        Some(model) => vec![
            format_huggingface_exact_ref(
                &model.repo,
                model.revision.as_deref(),
                &model.source_file,
            ),
            model.exact_ref(),
        ],
        None => vec![reference.to_string()],
    };
    refs.iter()
        .filter_map(|text| RemoteModel::of(text))
        .collect()
}

/// A Hugging Face ref, written so that equal values open the same model.
#[derive(PartialEq)]
struct RemoteModel {
    repo: String,
    revision: String,
    /// A file, or the text that selects one from the repo's list. `None` for a layer package.
    file: Option<String>,
}

impl RemoteModel {
    fn of(reference: &str) -> Option<Self> {
        let (repo, revision, file) = if let Ok(package) = PackageReference::parse(reference) {
            let revision = package.revision().to_string();
            (package.repo().to_string(), Some(revision), None)
        } else if let Some((repo, revision, file)) = (!reference.contains(':'))
            // `repo@rev/file` also reads as a repo at the revision `rev/file`; try the file first.
            .then(|| parse_huggingface_file_ref(reference))
            .flatten()
        {
            (repo, revision, Some(file))
        } else {
            let identity = identity_from_model_source(reference)?;
            let file = identity.artifact.unwrap_or_default();
            (identity.repository?, identity.revision, Some(file))
        };
        Some(Self {
            // Hugging Face ignores letter case in repo names, but not in file names.
            repo: repo.to_ascii_lowercase(),
            revision: revision.unwrap_or_else(|| "main".to_string()),
            file: file.map(|file| {
                let names_file = [".gguf", ".onnx", ".bin"]
                    .iter()
                    .any(|end| file.ends_with(end));
                if names_file {
                    file
                } else {
                    file.to_ascii_lowercase()
                }
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{rows_for_model, skipped_row, with_download_sources_of};
    use crate::models::download_policy::{
        effective_sources_for_target, set_download_policy_for_test,
    };
    use crate::models::remote_catalog::{
        CatalogCurated, CatalogEntriesOverrideGuard, CatalogEntry, CatalogSource, CatalogVariant,
        set_catalog_entries_for_test,
    };
    use crate::models::{model_ref_for_path, remember_served_model_ref};
    use mesh_llm_config::{MeshConfig, ModelConfigEntry};
    use skippy_model_artifact::{ModelArtifactFile, select_primary_artifact_file};
    use std::path::Path;

    const COMMIT: &str = "d3e9ffca48751dbe8b59dab5cfa364621257c682";

    fn config(rows: &[&str]) -> MeshConfig {
        MeshConfig {
            models: rows
                .iter()
                .map(|model| ModelConfigEntry {
                    model: model.to_string(),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    /// The row a load of `reference` takes its settings from.
    fn selected(rows: &[&str], reference: &str) -> Option<String> {
        rows_for_model(&config(rows), reference)
            .unwrap()
            .first()
            .map(|row| row.model.clone())
    }

    #[test]
    fn every_spelling_of_a_remote_model_selects_its_row() {
        for spellings in [
            &[
                "unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
                "unsloth/Qwen3-0.6B-GGUF@main:Q4_K_M",
                "unsloth/Qwen3-0.6B-GGUF:q4_k_m",
                "UNSLOTH/qwen3-0.6b-gguf:Q4_K_M",
            ][..],
            &[
                "unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf",
                "unsloth/Qwen3-0.6B-GGUF@main/Qwen3-0.6B-Q4_K_M.gguf",
                "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf",
                "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            ],
            &[
                "unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M",
                "unsloth/Qwen3-0.6B-GGUF@main/Qwen3-0.6B-Q4_K_M",
                "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M",
            ],
            &[
                "example/encoder:onnx/model.onnx",
                "example/encoder@main:onnx/model.onnx",
            ],
            &["hf://org/layers", "hf://org/layers@main", "hf://Org/layers"],
        ] {
            for row in spellings {
                for reference in spellings {
                    assert_eq!(
                        selected(&[row], reference).as_deref(),
                        Some(*row),
                        "load of {reference}"
                    );
                }
            }
        }
    }

    /// A catalog that names each of `files` in `repo` after its stem.
    fn catalog(repo: &str, files: &[&str]) -> CatalogEntriesOverrideGuard {
        let variants = files.iter().map(|file| {
            let name = file.trim_end_matches(".gguf").to_string();
            let variant = CatalogVariant {
                source: CatalogSource {
                    repo: repo.into(),
                    revision: Some("main".into()),
                    file: Some(file.to_string()),
                },
                curated: CatalogCurated {
                    name: name.clone(),
                    size: None,
                    description: None,
                    draft: None,
                    moe: None,
                    extra_files: Vec::new(),
                    mmproj: None,
                },
                packages: Vec::new(),
            };
            (name, variant)
        });
        set_catalog_entries_for_test(vec![CatalogEntry {
            schema_version: 1,
            source_repo: repo.into(),
            variants: variants.collect(),
        }])
    }

    #[test]
    #[serial_test::serial]
    fn a_catalog_name_and_the_refs_of_its_model_select_the_same_row() {
        let name = "Qwen3-0.6B-Q4_K_M";
        let _catalog = catalog("unsloth/Qwen3-0.6B-GGUF", &["Qwen3-0.6B-Q4_K_M.gguf"]);

        for reference in [
            "unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
            "unsloth/Qwen3-0.6B-GGUF@main:Q4_K_M",
            "unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf",
        ] {
            assert_eq!(selected(&[name], reference).as_deref(), Some(name));
            assert_eq!(selected(&[reference], name).as_deref(), Some(reference));
        }
        assert_eq!(selected(&[name], "unsloth/Qwen3-0.6B-GGUF:Q8_0"), None);
        assert_eq!(
            selected(&[name], "unsloth/Qwen3-0.6B-GGUF/b-Q4_K_M.gguf"),
            None
        );
    }

    #[test]
    #[serial_test::serial]
    fn catalog_names_of_two_files_with_one_quant_do_not_share_a_row() {
        let _catalog = catalog("org/models", &["a-f16.gguf", "b-f16.gguf"]);

        assert_eq!(selected(&["a-f16"], "b-f16"), None);
        assert_eq!(selected(&["b-f16"], "a-f16"), None);
        assert_eq!(
            selected(&["a-f16"], "org/models/a-f16.gguf").as_deref(),
            Some("a-f16")
        );
    }

    #[test]
    fn local_paths_select_a_row_by_file() {
        let dir = tempfile::tempdir().unwrap();
        for file in ["a-Q4_K_M.gguf", "b-Q4_K_M.gguf"] {
            std::fs::write(dir.path().join(file), b"gguf").unwrap();
        }
        let dir = dir.path().display();
        let row = format!("{dir}/a-Q4_K_M.gguf");

        assert_eq!(
            selected(&[&row], &format!("{dir}/./a-Q4_K_M.gguf")).as_ref(),
            Some(&row)
        );
        assert_eq!(selected(&[&row], &format!("{dir}/b-Q4_K_M.gguf")), None);
    }

    #[test]
    fn a_local_gguf_name_and_the_path_of_its_file_select_the_same_row() {
        let dir = tempfile::tempdir().unwrap();
        let [file, copy] = ["model.gguf", "copy.gguf"].map(|name| {
            let path = dir.path().join(name);
            std::fs::write(&path, b"gguf").unwrap();
            let name = model_ref_for_path(&path);
            assert!(name.starts_with("local-gguf/"), "{name}");
            [name, path.display().to_string()]
        });

        for (row, reference) in [(&file[0], &file[1]), (&file[1], &file[0])] {
            assert_eq!(selected(&[row], reference).as_ref(), Some(row));
        }
        // A copy is another file, even with the same content.
        for row in &file {
            for reference in &copy {
                assert_eq!(selected(&[row], reference), None, "{row} and {reference}");
            }
        }
    }

    #[test]
    fn a_path_selects_the_row_of_its_local_gguf_name_after_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, b"gguf").unwrap();
        let reference = path.display().to_string();
        let resolved = path.canonicalize().unwrap();
        // A load names the path without links, and a scan names it as it finds it.
        let names = [&resolved, &path].map(|path| unlearned_name(path));

        for name in &names {
            assert_eq!(selected(&[name], &reference).as_ref(), Some(name));
        }
        let detour = dir.path().join(".").join("model.gguf");
        assert_eq!(
            selected(&[&names[0]], &detour.display().to_string()).as_ref(),
            Some(&names[0])
        );
        // The names of a file change with it.
        std::fs::write(&path, b"other gguf").unwrap();
        for name in &names {
            assert_eq!(selected(&[name], &reference), None);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_moves_to_another_file_leaves_the_row_of_the_first() {
        let dir = tempfile::tempdir().unwrap();
        let link = dir.path().join("current.gguf");
        let [first, second] = ["first.gguf", "second.gguf"].map(|name| dir.path().join(name));
        std::fs::write(&first, b"gguf").unwrap();
        std::fs::write(&second, b"GGUF").unwrap();
        let written = first.metadata().unwrap().modified().unwrap();
        let file = std::fs::File::options().write(true).open(&second).unwrap();
        file.set_modified(written).unwrap();
        // A load names the file, not the link to it.
        let row = model_ref_for_path(&first.canonicalize().unwrap());
        let reference = link.display().to_string();

        std::os::unix::fs::symlink(&first, &link).unwrap();
        assert_eq!(selected(&[&row], &reference).as_ref(), Some(&row));
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&second, &link).unwrap();
        assert_eq!(selected(&[&row], &reference), None);
    }

    /// The `local-gguf/` name of `path`, which leads nowhere, as after a restart.
    fn unlearned_name(path: &Path) -> String {
        let name = model_ref_for_path(path);
        remember_served_model_ref(&name, &path.with_extension("gone"));
        name
    }

    #[test]
    fn other_weights_do_not_select_the_row() {
        let pinned = format!("org/model@{COMMIT}:Q4_K_M");
        for (row, reference) in [
            ("org/model:Q4_K_M", pinned.as_str()),
            (pinned.as_str(), "org/model@main:Q4_K_M"),
            ("org/model:Q4_K_M", "org/model:Q8_0"),
            ("org/model:Q4_K_M", "org/model"),
            ("org/model:Q4_K_M", "other/model:Q4_K_M"),
            ("org/models/a/a-f16.gguf", "org/models/b/b-f16.gguf"),
            ("org/model/Model.gguf", "org/model/model.gguf"),
            (
                "org/model:onnx/model.onnx",
                "org/model@main:onnx/Model.onnx",
            ),
            ("org/model/ggml-Base.bin", "org/model@main/ggml-base.bin"),
            ("hf://org/model", "org/model"),
        ] {
            assert_eq!(selected(&[row], reference), None, "{row} and {reference}");
        }
    }

    #[test]
    fn a_ref_without_a_file_name_does_not_select_the_row_of_a_file() {
        // Only the file list of the repo tells which file such a ref opens.
        for (files, selector) in [
            (["a/a-f16.gguf", "b/b-f16.gguf"], "f16"),
            (["X-Q4_K_M.gguf", "X-UD-Q4_K_M.gguf"], "Q4_K_M"),
            (["Big-X-Q4_K_M.gguf", "X-Q4_K_M.gguf"], "X-Q4_K_M"),
        ] {
            let listed = files.map(ModelArtifactFile::new);
            let primary = select_primary_artifact_file(Some(selector), &listed).unwrap();
            assert_eq!(primary.path, files[0]);

            let rows = files.map(|file| format!("org/models/{file}"));
            for reference in [
                format!("org/models:{selector}"),
                format!("org/models/{selector}"),
            ] {
                assert_eq!(selected(&[&rows[1]], &reference), None, "{reference}");
                // Two rows that may or may not name the opened file are not a conflict.
                assert_eq!(selected(&[&rows[0], &rows[1]], &reference), None);
            }
        }
    }

    #[test]
    fn a_load_that_skips_a_row_of_the_same_repo_names_it() {
        let row = "org/model/Model-Q4_K_M.gguf";
        for reference in ["org/model:Q4_K_M", "Org/Model", "hf://org/model"] {
            assert_eq!(
                skipped_row(&config(&["other/model:Q4_K_M", row]), reference),
                Some(row),
                "{reference}"
            );
        }
        assert_eq!(skipped_row(&config(&[row]), "org/other:Q4_K_M"), None);
        assert_eq!(
            skipped_row(&config(&[row]), "/models/Model-Q4_K_M.gguf"),
            None
        );
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_load_downloads_from_the_sources_of_its_row() {
        let rows = [("org/model:Q4_K_M", "mirror"), ("org/model:Q8_0", "other")];
        let _policy = set_download_policy_for_test(
            vec!["node-default".into()],
            rows.map(|(model, source)| (model.into(), vec![source.into()]))
                .into(),
            None,
            None,
        );
        let mut config = config(&rows.map(|(model, _)| model));
        for (row, (_, source)) in config.models.iter_mut().zip(rows) {
            row.download_sources = Some(vec![source.into()]);
        }

        let reference = "org/model@main:Q4_K_M";
        let row = rows_for_model(&config, reference).unwrap()[0];
        let sources = with_download_sources_of(Some(row), async {
            effective_sources_for_target(Some(reference), Some("org/model"))
        })
        .await;

        assert_eq!(sources, ["mirror"]);
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn rows_that_differ_in_letter_case_keep_their_own_sources() {
        let rows = [
            ("org/models/model.gguf", "lower"),
            ("org/models/Model.gguf", "upper"),
        ];
        let _policy = set_download_policy_for_test(
            vec!["node-default".into()],
            rows.map(|(model, source)| (model.into(), vec![source.into()]))
                .into(),
            None,
            None,
        );
        for (model, source) in rows {
            let row = ModelConfigEntry {
                model: model.into(),
                download_sources: Some(vec![source.into()]),
                ..Default::default()
            };
            let sources = with_download_sources_of(Some(&row), async {
                effective_sources_for_target(Some(model), Some("org/models"))
            })
            .await;
            assert_eq!(sources, [source], "{model}");
        }
    }

    #[test]
    fn exact_text_wins_and_a_third_spelling_of_two_rows_is_an_error() {
        let rows = ["org/model:Q4_K_M", "org/model@main:Q4_K_M"];
        for row in rows {
            assert_eq!(selected(&rows, row).as_deref(), Some(row));
        }

        let error = rows_for_model(&config(&rows), "org/model:q4_k_m")
            .expect_err("either row could supply the settings")
            .to_string();
        assert!(rows.iter().all(|row| error.contains(row)), "{error}");
    }
}
