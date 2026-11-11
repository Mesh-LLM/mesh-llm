//! Diagnostic scheduling of an ordered sequence through one retained prefix cache.
mod backend;
mod lifecycle;
mod queued_retirement;

use super::{
    StreamForward,
    bench::prefix::{CachedPrefill, Limits},
};
use crate::{
    artifact::model_source::ModelArtifact,
    engine::{
        executor::SerialExecutor,
        prefix_cache::PrefixIdentity,
        scheduler::{RequestSpec, Scheduler},
    },
    kernels::{
        cuda::{
            driver::{Context, Module},
            resident_weights::ResidentWeights,
        },
        request_sequence::RequestSequence,
    },
    packages::qwen3_8_27b,
};
use anyhow::{Result, anyhow, ensure};
use backend::{Backend, Work};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{num::NonZeroUsize, path::Path, time::Instant};

fn nz(value: usize) -> Result<NonZeroUsize> {
    NonZeroUsize::new(value).ok_or_else(|| anyhow!("zero sequence bound"))
}

pub(in crate::kernels) fn run(
    path: &Path,
    ptx: &str,
    device: i32,
    request: &RequestSequence,
) -> Result<Value> {
    request.validate()?;
    ensure!(
        ptx.contains(".target sm_120a"),
        "sequence requires SM120a PTX"
    );
    let mut artifact = ModelArtifact::open(path)?;
    qwen3_8_27b::inventory::validate(artifact.directory())?;
    let objects = qwen3_8_27b::schedule::text_objects(artifact.directory())?;
    let config = qwen3_8_27b::decoder::config(request.capacity)?;
    let context = Context::new(device)?;
    let module = Module::load(&context, ptx)?;
    let weights = ResidentWeights::load(&context, &mut artifact, &objects)?;
    let max_rows = request
        .prompts
        .iter()
        .map(Vec::len)
        .max()
        .ok_or_else(|| anyhow!("empty sequence"))?
        .min(super::max_rows::current()?);
    let stream = StreamForward::new(&weights, &module, &config, max_rows)?;
    let identity = PrefixIdentity::new(
        hex::encode(Sha256::digest(serde_json::to_vec(artifact.identity())?)),
        hex::encode(Sha256::digest(serde_json::to_vec(&(ptx, stream.report()))?)),
        crate::kernels::kv_dtype::current()?.name(),
        format!("qwen-capacity-{}", request.capacity),
    )?;
    let cache = CachedPrefill::new(
        identity.clone(),
        Limits {
            max_entries: request.cache_entries,
            max_bytes: request.cache_bytes,
        },
    )?;
    let mut executor = SerialExecutor::new(Backend {
        stream: &stream,
        config: &config,
        cache,
    });
    let mut scheduler = Scheduler::new(nz(1)?, nz(1)?, nz(1)?);
    let origin = Instant::now();
    let mut rows = Vec::new();
    for tokens in &request.prompts {
        rows.push(lifecycle::request(
            &mut scheduler,
            &mut executor,
            Work::new(tokens, request.output_tokens),
            origin,
        )?);
    }
    let retirement = request
        .in_flight_retirement
        .then(|| {
            lifecycle::in_flight_retirement(
                &mut scheduler,
                &mut executor,
                &request.prompts[0],
                request.output_tokens,
                origin,
            )
        })
        .transpose()?;
    let queued_retirement = request
        .queued_prefix_retirement
        .then(|| queued_retirement::run(&stream, &config, request, identity))
        .transpose()?;
    let controls = lifecycle::controls(&mut scheduler, &mut executor, &request.prompts[0], origin)?;
    drop(executor);
    let fairness =
        super::prefill_boundary_check::scheduler::run(&stream, &config, &request.prompts[0])?;
    context.synchronize()?;
    Ok(
        json!({"schema":"mesh-request-sequence-v1", "completed":true,"exit_code":0,
        "process_id":std::process::id(),"requests":rows,"controls":controls,"fairness":fairness,
        "observed_cases":rows.len(),"dispatch_count":rows.len()+1+usize::from(retirement.is_some())
            +6*usize::from(queued_retirement.is_some()),
        "scope":"serial target-only diagnostic; first-kernel CUDA event synchronization perturbs TTFT",
        "incomplete":incomplete(retirement.is_some()),"in_flight_retirement":retirement,
        "queued_prefix_retirement":queued_retirement,
        "identity":artifact.identity(),"execution":stream.report()}),
    )
}

fn incomplete(retirement_observed: bool) -> Vec<&'static str> {
    let mut missing = vec!["asynchronous in-flight cancellation"];
    if !retirement_observed {
        missing.push("in-flight cache retirement (not requested: set in_flight_retirement)");
    }
    missing
}

fn spec(tokens: usize, outputs: usize) -> RequestSpec {
    RequestSpec {
        prompt_tokens: tokens,
        output_budget: outputs,
        reservation_cost: 1,
    }
}
