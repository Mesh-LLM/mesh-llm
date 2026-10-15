//! Private direct checks, independent of model admission and teacher execution.
mod completion;
mod fixture;
mod launch;
mod oracle;
mod report;
#[cfg(test)]
mod tests;

use super::driver::{Context, Module};
use anyhow::{Result, ensure};
use fixture::{Fixture, Kind, Shape};
use serde_json::{Value, json};

pub(crate) fn run_fc(ptx: &str, device: i32) -> Result<Value> {
    run(ptx, device, Shape::Fc)
}

pub(crate) fn run_kv(ptx: &str, device: i32) -> Result<Value> {
    run(ptx, device, Shape::Kv)
}

fn run(ptx: &str, device: i32, shape: Shape) -> Result<Value> {
    let pool_env = std::env::var("MESH_SPECIALIZE_DEVICE_POOL").ok();
    let pool_enabled = pool_env.as_deref() != Some("off");
    let context = Context::new(device)?;
    ensure!(context.info().major >= 8, "candidate requires sm80+");
    let module = Module::load(&context, ptx)?;
    let resources = module.function(shape.entry())?.resources()?;
    ensure!(resources.static_shared_bytes == shape.shared(), "static shared ABI mismatch");
    ensure!(resources.max_threads_per_block >= 256, "block exceeds function limit");
    let mut cases = Vec::new();
    for kind in [Kind::Boundaries, Kind::Ties] {
        let fixture = Fixture::new(shape, kind)?;
        let crosscheck = oracle::crosscheck(&fixture)?;
        let table = oracle::table(&fixture)?;
        for tokens in [1, 5, 6, 7, 15, 16, 17, 127, 128, 129, 255, 256, 257, 2047, 2048] {
            cases.push(launch::run(&context, &module, launch::Case {
                fixture: &fixture, table: &table, tokens, crosscheck,
            })?);
        }
    }
    Ok(json!({
        "kind": "candidate-q8-prefill-direct-exact-v1", "entry": shape.entry(),
        "device": context.info(), "kernel_resources": resources,
        "pool_enabled": pool_enabled, "pool_env": pool_env,
        "ptx_sha256": report::hash(ptx.as_bytes()), "jit_log": module.jit_log(),
        "block": [256, 1, 1], "dynamic_shared_bytes": 0,
        "all_passed": cases.iter().all(|case| case["all_passed"] == true),
        "cases": cases,
        "scope": "bounded exact dyadic operator fixtures only; no arbitrary model arithmetic, quality, performance or promotion qualification",
    }))
}
