//! What the local runtime can reopen without fetching a model or its projector.
use crate::plugin;
use anyhow::{Result, ensure};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Detect a refreshed file or retargeted cache symlink without hashing the weights again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::runtime) enum SourceVersion {
    Synthetic,
    Bundle {
        path: PathBuf,
        files: Vec<SourceVersion>,
    },
    File {
        path: PathBuf,
        target: PathBuf,
        length: u64,
        modified: SystemTime,
        created: Option<SystemTime>,
        #[cfg(unix)]
        inode: u64,
    },
}

impl SourceVersion {
    pub(in crate::runtime) fn read(path: &Path) -> Option<Self> {
        if crate::runtime::local_synthetic::is_synthetic_path(path) {
            return Some(Self::Synthetic);
        }
        if let Some((directory, bundle)) = skippy_model_artifact::onnx::OnnxBundle::from_local(path)
        {
            let files = bundle
                .local_files(&directory)
                .map(|asset| Self::file(&asset))
                .collect::<Option<_>>()?;
            return Some(Self::Bundle {
                path: path.to_owned(),
                files,
            });
        }
        Self::file(path)
    }

    fn file(path: &Path) -> Option<Self> {
        let target = path.canonicalize().ok()?;
        let metadata = target.metadata().ok()?;
        Some(Self::File {
            path: path.to_owned(),
            target,
            length: metadata.len(),
            modified: metadata.modified().ok()?,
            created: metadata.created().ok(),
            #[cfg(unix)]
            inode: std::os::unix::fs::MetadataExt::ino(&metadata),
        })
    }

    pub(in crate::runtime) fn projector(path: Option<&Path>) -> Result<Option<Box<Self>>> {
        path.map(|path| {
            Self::read(path)
                .map(Box::new)
                .ok_or_else(|| anyhow::anyhow!("cannot verify local projector {}", path.display()))
        })
        .transpose()
    }

    pub(in crate::runtime) fn unchanged(&self) -> bool {
        match self {
            Self::Synthetic => true,
            Self::Bundle { path, .. } | Self::File { path, .. } => self.matches(path),
        }
    }

    pub(in crate::runtime::model_lifecycle) fn matches(&self, path: &Path) -> bool {
        Self::read(path).as_ref() == Some(self)
    }
}

pub(in crate::runtime) struct RecoverySources {
    pub(in crate::runtime) model: SourceVersion,
    pub(in crate::runtime) projector: Option<SourceVersion>,
}

impl RecoverySources {
    pub(in crate::runtime) fn verify_projector(
        &self,
        actual: Option<&SourceVersion>,
    ) -> Result<()> {
        ensure!(
            self.projector.as_ref() == actual && actual.is_none_or(SourceVersion::unchanged),
            "recovery projector changed during replacement"
        );
        Ok(())
    }
}

pub(in crate::runtime::model_lifecycle) fn check_local_source(
    options: &crate::runtime::RuntimeOptions,
    config: &plugin::MeshConfig,
    row: Option<&plugin::ModelConfigEntry>,
    path: &Path,
) -> Result<Option<PathBuf>> {
    if crate::runtime::local_synthetic::is_synthetic_path(path) {
        ensure!(
            crate::runtime::local_synthetic::model_bytes(path).is_some(),
            "invalid synthetic model"
        );
    } else {
        ensure!(
            path.is_file() || crate::runtime::local_onnx::is_bundle_path(path),
            "reconciliation requires a local file: {}",
            path.display()
        );
    }
    let spec = row
        .map(|row| {
            crate::runtime::native_model_lifecycle::sources::startup_spec(config, options, row)
        })
        .transpose()?;
    let defaults = config.defaults.as_ref();
    let projector_url = row
        .and_then(|row| row.multimodal.as_ref())
        .and_then(|mm| mm.mmproj_url.as_ref())
        .or_else(|| defaults?.multimodal.as_ref()?.mmproj_url.as_ref());
    let projector = spec
        .as_ref()
        .and_then(|spec| spec.mmproj_ref.as_deref())
        .or_else(|| {
            defaults?
                .multimodal
                .as_ref()?
                .mmproj
                .as_deref()
                .map(Path::new)
        })
        .or_else(|| {
            defaults?
                .hardware
                .as_ref()?
                .mmproj
                .as_deref()
                .map(Path::new)
        });
    if let Some(projector) = projector {
        ensure!(
            projector.is_file(),
            "reconciliation requires a local projector: {}",
            projector.display()
        );
    } else {
        ensure!(
            projector_url.is_none(),
            "reconciliation requires a local projector instead of multimodal.mmproj_url"
        );
    }
    if let Some(spec) = &spec
        && (spec.model_ref.is_absolute() || spec.model_ref.is_file())
    {
        ensure!(
            spec.model_ref.canonicalize()? == path.canonicalize()?,
            "local file does not match configured model {}",
            spec.model_ref.display()
        );
    }
    if let Some(projector) = projector
        && spec.as_ref().is_some_and(|spec| spec.local_source_required)
    {
        crate::runtime::startup_models::validate_local_required_source(
            projector,
            "multimodal projector",
        )?;
        return Ok(Some(projector.canonicalize()?));
    }
    Ok(projector.map(Path::to_owned))
}

pub(in crate::runtime::model_lifecycle) fn check_local_metadata(
    path: &Path,
    sizing: &crate::runtime::RuntimeModelSizing,
) -> Result<()> {
    ensure!(
        sizing.compact_meta.is_some()
            || sizing.is_onnx
            || crate::runtime::local_synthetic::is_synthetic_path(path)
            || skippy_runtime::SpeechModelHeader::read(path)?.is_some(),
        "missing or invalid local model metadata: {}",
        path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::RuntimeModelSizing;

    #[test]
    fn changing_an_onnx_sidecar_invalidates_the_recovery_source() {
        for (asset, extra) in [
            ("tokenizer.json", None),
            ("onnx/model.onnx_data", Some("preprocessor_config.json")),
        ] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::create_dir(dir.path().join("onnx")).unwrap();
            let graph = dir.path().join("onnx/model.onnx");
            let sidecar = dir.path().join(asset);
            std::fs::write(&graph, b"graph").unwrap();
            std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
            if let Some(extra) = extra {
                std::fs::write(dir.path().join(extra), b"{}").unwrap();
            }
            std::fs::write(&sidecar, b"{}").unwrap();
            let saved = SourceVersion::read(&graph).unwrap();
            assert!(saved.unchanged());
            std::fs::write(&sidecar, b"changed").unwrap();
            assert!(!saved.unchanged(), "{asset}");
        }
    }

    #[test]
    fn strict_projector_uses_the_same_absolute_path_as_launch() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("nested")).unwrap();
        let projector = dir.path().join("nested").join("..").join("mmproj.gguf");
        let model = dir.path().join("model.gguf");
        std::fs::write(&projector, b"projector").unwrap();
        std::fs::write(&model, b"model").unwrap();
        let row: plugin::ModelConfigEntry = serde_json::from_value(serde_json::json!({
            "model": model,
            "skippy": {"source_policy": "local-required"},
            "multimodal": {"mmproj": projector},
        }))
        .unwrap();
        let actual =
            check_local_source(&Default::default(), &Default::default(), Some(&row), &model)
                .unwrap();
        assert_eq!(actual, Some(projector.canonicalize().unwrap()));
    }

    #[test]
    fn changing_the_serving_file_invalidates_recovery() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let saved = SourceVersion::read(file.path()).unwrap();
        assert!(saved.matches(file.path()));
        std::fs::write(file.path(), b"new weights").unwrap();
        assert!(!saved.matches(file.path()));
    }

    #[test]
    fn recovery_requires_the_original_projector_even_when_weights_are_unchanged() {
        let weights = tempfile::NamedTempFile::new().unwrap();
        let projector = tempfile::NamedTempFile::new().unwrap();
        let saved = RecoverySources {
            model: SourceVersion::read(weights.path()).unwrap(),
            projector: SourceVersion::read(projector.path()),
        };
        let original = saved.projector.as_ref();
        saved.verify_projector(original).unwrap();
        assert!(saved.verify_projector(None).is_err());
        std::fs::write(projector.path(), b"new projector").unwrap();
        assert!(saved.model.unchanged());
        assert!(saved.verify_projector(original).is_err());
        assert!(
            saved
                .verify_projector(SourceVersion::read(projector.path()).as_ref())
                .is_err()
        );
    }

    #[test]
    fn local_metadata_accepts_sized_onnx_and_whisper_headers() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut sizing = RuntimeModelSizing {
            model_bytes: 44,
            compact_meta: None,
            is_onnx: true,
        };
        check_local_metadata(file.path(), &sizing).unwrap();
        sizing.is_onnx = false;
        assert!(check_local_metadata(file.path(), &sizing).is_err());
        let header = [0x6767_6d6c_u32, 51865, 1500, 384, 6, 4, 448, 384, 6, 4, 80];
        std::fs::write(
            file.path(),
            header
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        check_local_metadata(file.path(), &sizing).unwrap();
    }
}
