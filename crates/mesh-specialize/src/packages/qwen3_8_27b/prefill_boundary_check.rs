//! Artifact binding and process-profile admission for the head boundary proof.
use crate::{
    artifact::{model_source::ModelArtifact, schema::Object},
    kernels::{
        kv_dtype,
        prefill_boundary_check::{self as check, BoundaryCheckRequest, Graph, Kv},
    },
};
use anyhow::{Result, ensure};
use std::path::Path;

pub struct Request<'a> {
    pub sidecars: &'a Path,
    pub artifact: &'a Path,
    pub ptx: &'a str,
    pub device: i32,
    pub case: &'a BoundaryCheckRequest,
}

pub fn run(request: Request<'_>) -> Result<serde_json::Value> {
    admit(request.case, request.device)?;
    Batch::open(request.artifact)?.run(request.sidecars, request.ptx, request.device, request.case)
}

/// Retains verified source bytes and semantic text metadata, never GPU state.
pub struct Batch {
    artifact: ModelArtifact,
    objects: Vec<Object>,
}

impl Batch {
    pub fn open(artifact: &Path) -> Result<Self> {
        let artifact = ModelArtifact::open(artifact)?;
        super::inventory::validate(artifact.directory())?;
        let objects = super::schedule::text_objects(artifact.directory())?;
        Ok(Self { artifact, objects })
    }

    /// Each case reloads weights through the retained, checked source and owns
    /// fresh CUDA resources. A poisoned source is never reopened for a retry.
    pub fn run(
        &mut self,
        sidecars: &Path,
        ptx: &str,
        device: i32,
        case: &BoundaryCheckRequest,
    ) -> Result<serde_json::Value> {
        admit(case, device)?;
        let config = super::decoder::config(case.capacity)?;
        ensure!(
            case.tokens
                .iter()
                .all(|&id| usize::try_from(id).is_ok_and(|id| id < config.vocabulary)),
            "prompt token outside vocabulary"
        );
        ensure!(
            case.stop_tokens
                .iter()
                .all(|&id| usize::try_from(id).is_ok_and(|id| id < config.vocabulary)),
            "stop token outside vocabulary"
        );
        let result = check::run(check::LoadRequest {
            sidecars,
            artifact: &mut self.artifact,
            objects: &self.objects,
            config: &config,
            ptx,
            device,
            case,
        });
        let mut report = match result {
            Ok(report) => report,
            Err(error) => serde_json::json!({"all_passed": false, "error": format!("{error:#}")}),
        };
        report["identity"] = serde_json::json!(self.artifact.identity());
        report["model_source"] = self.artifact.verification_report();
        Ok(report)
    }
}

fn admit(case: &BoundaryCheckRequest, device: i32) -> Result<()> {
    case.validate()?;
    ensure!(device >= 0, "negative CUDA device");
    let kv = match kv_dtype::current()? {
        kv_dtype::KvDtype::Bf16 => Kv::Bf16,
        kv_dtype::KvDtype::Fp8 => Kv::Fp8,
    };
    ensure!(kv == case.kv, "case KV differs from process configuration");
    let graph = selector("MESH_SPECIALIZE_DECODE_GRAPH", "auto")?;
    ensure!(
        graph
            == match case.graph {
                Graph::Off => "off",
                Graph::Auto => "auto",
            },
        "case graph differs from process configuration"
    );
    let chunk = selector("MESH_SPECIALIZE_STREAM_MAX_ROWS", "2048")?.parse::<usize>()?;
    ensure!(
        chunk == case.chunk_rows,
        "case chunk differs from process configuration"
    );
    Ok(())
}

fn selector(name: &str, default: &str) -> Result<String> {
    match std::env::var(name) {
        Ok(value) => Ok(value),
        Err(std::env::VarError::NotPresent) => Ok(default.into()),
        Err(error) => Err(error.into()),
    }
}
