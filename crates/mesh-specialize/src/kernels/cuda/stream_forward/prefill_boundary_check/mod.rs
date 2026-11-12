//! GPU adapter. The parent wires `Engines::boundary_trial` into the shared loops.
pub(in crate::kernels::cuda::stream_forward) mod capture;
mod context;
mod context_state;
mod executor;
pub(super) mod live;
mod pending_budget;
mod pending_prefix;
mod prefix;
pub(super) mod scheduler;

use super::speculation::{decode::Engines, load_native, recorded_stream};
use crate::kernels::{
    cuda::{
        driver::{Context, Module},
        resident_native_mtp_forward::Model,
        resident_speculation::Draft,
        resident_weights::ResidentWeights,
    },
    prefill_boundary_check::{
        self as contract, LoadRequest,
        host_timing::{self, span},
    },
};
use anyhow::{Result, ensure};
pub(in crate::kernels::cuda) use capture::{CheckContext, Event, FailureEvidence};

pub(in crate::kernels) fn run(request: LoadRequest<'_>) -> Result<serde_json::Value> {
    request.case.validate()?;
    ensure!(
        request.ptx.contains(".target sm_120a") && !request.ptx.contains('\0'),
        "SM120a PTX required"
    );
    let timing = host_timing::mode()?;
    let context = span("context", || {
        Context::with_flags(request.device, timing.context_flags())
    })?;
    let info = context.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "head check requires SM120"
    );
    let module = span("module", || Module::load(&context, request.ptx))?;
    let weights = span("weights", || {
        ResidentWeights::load(&context, request.artifact, request.objects)
    })?;
    let native = span("native_parents", || load_native(&context, request.artifact))?;
    let draft = Model::new(&weights, &native, request.config)?;
    let mut stream = span("stream", || {
        recorded_stream(&weights, &module, request.config, request.case.tokens.len())
    })?;
    if let Some(report) = pending_budget::selected(&mut stream, &request)? {
        return Ok(report);
    }
    if matches!(
        std::env::var("MESH_SPECIALIZE_BOUNDARY_EXECUTOR").as_deref(),
        Ok("eager-pending" | "eager-pending-gated")
    ) || matches!(
        std::env::var("MESH_SPECIALIZE_BOUNDARY_PREFIX").as_deref(),
        Ok("eager-pending-eviction")
    ) {
        super::pending_forward::ensure_eager(&stream)?;
    }
    let verify_diagnostic = match std::env::var("MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC") {
        Err(std::env::VarError::NotPresent) => false,
        Ok(value) if value == "off" => false,
        Ok(value) if value == "on" => true,
        _ => anyhow::bail!("MESH_SPECIALIZE_BOUNDARY_VERIFY_DIAGNOSTIC must be off or on"),
    };
    let diagnostic_from_round = match std::env::var("MESH_SPECIALIZE_BOUNDARY_VERIFY_FROM_ROUND") {
        Err(std::env::VarError::NotPresent) => 0,
        Ok(value) => value.parse::<usize>()?,
        Err(error) => return Err(error.into()),
    };
    let diagnostic_through_round =
        match std::env::var("MESH_SPECIALIZE_BOUNDARY_VERIFY_THROUGH_ROUND") {
            Err(std::env::VarError::NotPresent) => usize::MAX,
            Ok(value) => value.parse::<usize>()?,
            Err(error) => return Err(error.into()),
        };
    ensure!(
        diagnostic_from_round <= diagnostic_through_round,
        "diagnostic round range is reversed"
    );
    ensure!(
        stream.max_rows()
            == request
                .case
                .chunk_rows
                .min(request.case.tokens.len())
                .max(5),
        "actual stream chunk extent differs from case"
    );
    let interleaving = match std::env::var("MESH_SPECIALIZE_BOUNDARY_INTERLEAVING") {
        Err(std::env::VarError::NotPresent) => None,
        Ok(value) if value == "off" => None,
        Ok(value) if value == "on" => Some(
            Engines::for_boundary(
                &stream,
                Draft::Native(&draft),
                request.config,
                request.case.path,
            )
            .boundary_interleaving(request.case, request.sidecars)?,
        ),
        _ => anyhow::bail!("MESH_SPECIALIZE_BOUNDARY_INTERLEAVING must be off or on"),
    };
    let mut report = contract::qualify(request.case, |policy| {
        // Each policy owns independent storage. Retained priming happens inside this
        // same engine, not by reusing the other policy's owner or exported hidden.
        let _trial = host_timing::trial(contract::compare::policy_name(policy));
        let engines = Engines::for_boundary(
            &stream,
            Draft::Native(&draft),
            request.config,
            request.case.path,
        );
        let mut check =
            CheckContext::new(request.case, policy, request.sidecars, verify_diagnostic);
        check.diagnostic_from_round = diagnostic_from_round;
        check.diagnostic_through_round = diagnostic_through_round;
        engines.boundary_trial(request.case, &mut check)
    })?;
    report["interleaving"] = serde_json::json!(interleaving);
    report["execution"] = stream.report();
    report["executor"] = executor::selected(&mut stream, request.config, &request.case.tokens)?;
    report["scheduler"] = match std::env::var("MESH_SPECIALIZE_BOUNDARY_SCHEDULER") {
        Err(std::env::VarError::NotPresent) => serde_json::Value::Null,
        Ok(value) if value == "off" => serde_json::Value::Null,
        Ok(value) if value == "on" => {
            scheduler::run(&stream, request.config, &request.case.tokens)?
        }
        _ => anyhow::bail!("MESH_SPECIALIZE_BOUNDARY_SCHEDULER must be off or on"),
    };
    report["prefix"] = match std::env::var("MESH_SPECIALIZE_BOUNDARY_PREFIX") {
        Err(std::env::VarError::NotPresent) => serde_json::Value::Null,
        Ok(value) if value == "off" => serde_json::Value::Null,
        Ok(value) if matches!(value.as_str(), "on" | "eager-pending-eviction") => {
            use sha2::{Digest, Sha256};
            let identity = crate::engine::prefix_cache::PrefixIdentity::new(
                hex::encode(Sha256::digest(serde_json::to_vec(
                    request.artifact.identity(),
                )?)),
                hex::encode(Sha256::digest(serde_json::to_vec(&stream.report())?)),
                stream.kv_dtype.name(),
                format!("qwen-capacity-{}", request.case.capacity),
            )?;
            pending_prefix::selected(
                &value,
                &mut stream,
                request.config,
                &request.case.tokens,
                identity,
                request.sidecars,
            )?
        }
        _ => anyhow::bail!(
            "MESH_SPECIALIZE_BOUNDARY_PREFIX must be off, on or eager-pending-eviction"
        ),
    };
    report["stochastic"] = match std::env::var("MESH_SPECIALIZE_BOUNDARY_STOCHASTIC") {
        Err(std::env::VarError::NotPresent) => serde_json::Value::Null,
        Ok(value) if value == "off" => serde_json::Value::Null,
        Ok(value) if value == "on" => {
            let sampling = crate::kernels::sampling_request::current()?.ok_or_else(|| {
                anyhow::anyhow!("stochastic diagnostic requires an explicit sampling request")
            })?;
            let host_draft = Model::new(&weights, &native, request.config)?.with_host_selection();
            stream.retire_boundary_readers()?;
            let first = super::stochastic::run(
                &stream,
                &host_draft,
                &super::stochastic::Request {
                    config: request.config,
                    prompt: &request.case.tokens,
                    outputs: request.case.output_tokens,
                    depth: request.case.depth,
                    sampling: &sampling,
                },
            )?;
            let replay = super::stochastic::run(
                &stream,
                &host_draft,
                &super::stochastic::Request {
                    config: request.config,
                    prompt: &request.case.tokens,
                    outputs: request.case.output_tokens,
                    depth: request.case.depth,
                    sampling: &sampling,
                },
            )?;
            ensure!(
                first["tokens"] == replay["tokens"]
                    && first["rounds"] == replay["rounds"]
                    && first["counts"] == replay["counts"],
                "stochastic same-seed replay differs"
            );
            serde_json::json!({"all_passed":true,"replay_exact":true,"run":first,"replay":replay})
        }
        _ => anyhow::bail!("MESH_SPECIALIZE_BOUNDARY_STOCHASTIC must be off or on"),
    };
    report["context_vmm"] = match std::env::var("MESH_SPECIALIZE_BOUNDARY_CONTEXT_VMM") {
        Err(std::env::VarError::NotPresent) => serde_json::Value::Null,
        Ok(value) if value == "off" => serde_json::Value::Null,
        Ok(value) if value == "on" => context::run(&context)?,
        _ => anyhow::bail!("MESH_SPECIALIZE_BOUNDARY_CONTEXT_VMM must be off or on"),
    };
    report["context_state"] = match std::env::var("MESH_SPECIALIZE_BOUNDARY_CONTEXT_STATE") {
        Err(std::env::VarError::NotPresent) => serde_json::Value::Null,
        Ok(value) if value == "off" => serde_json::Value::Null,
        Ok(value) if value == "on" => context_state::run(
            &stream,
            request.config,
            &request.case.tokens,
            request.sidecars,
        )?,
        _ => anyhow::bail!("MESH_SPECIALIZE_BOUNDARY_CONTEXT_STATE must be off or on"),
    };
    // Opt-in and additive: when off, this key is absent and the report is
    // byte-identical to the existing boundary evidence.
    if super::head_schedule::chunk_head_equivalence()? {
        let engines = Engines::for_boundary(
            &stream,
            Draft::Native(&draft),
            request.config,
            contract::Path::Fresh,
        );
        report["chunk_head_equivalence"] =
            engines.chunk_head_equivalence(request.case, request.sidecars)?;
    }
    Ok(report)
}
