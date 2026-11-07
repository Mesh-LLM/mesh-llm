//! Arena lifetimes for an opt-in prefill launch that writes Q, K and V together.

use super::plan::BufferSpec;
use anyhow::{Context as _, Result, bail};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_TRIPLE";
const INPUTS: [&str; 3] = ["attn.norm.out", "attn.q.codes", "attn.q.scales"];
const OUTPUTS: [&str; 6] = [
    "attn.q.values",
    "attn.q.raw",
    "attn.k.values",
    "attn.k.raw",
    "attn.v.values",
    "attn.v.raw",
];

pub(super) fn parse(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("off") => Ok(false),
        Some("on") => Ok(true),
        Some(other) => bail!("{ENV} must be on or off, got {other:?}"),
    }
}

#[cfg(target_os = "linux")]
pub(super) fn current() -> Result<bool> {
    static VALUE: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let value = match std::env::var(ENV) {
                Ok(value) => Some(value),
                Err(std::env::VarError::NotPresent) => None,
                Err(error) => return Err(format!("{ENV}: {error}")),
            };
            parse(value.as_deref()).map_err(|error| error.to_string())
        })
        .as_ref()
        .copied()
        .map_err(|error| anyhow::anyhow!(error.clone()))
}

#[cfg(target_os = "linux")]
pub(super) fn prepare_selected(specs: &mut [BufferSpec], rows: usize) -> Result<()> {
    prepare(specs, rows, current()?)
}

/// `rows` is the plan's `max_rows`, not the chunk size. One plan serves every forward of up to
/// `max_rows` rows (`stream_forward.rs` `forward_chunked` splits prompts into chunks of at most
/// `max_rows`), so a 2,048-row plan still runs the triple on chunks below the large-tile
/// threshold. The extension therefore stays for every `max_rows >= 9`. Where `triple_tile`
/// declines, it only widens buffer intervals, which `ArenaPlan::place` uses for offsets
/// (`plan.rs` `BufferSpec::conflicts`). Byte sizes and kernel arithmetic are unchanged.
fn prepare(specs: &mut [BufferSpec], rows: usize, enabled: bool) -> Result<()> {
    if enabled && rows >= 9 {
        extend_lifetimes(specs)?;
    }
    Ok(())
}

fn extend_lifetimes(specs: &mut [BufferSpec]) -> Result<()> {
    let find = |name: &str| {
        specs
            .iter()
            .find(|spec| spec.name == name)
            .map(|spec| spec.first)
            .with_context(|| format!("FP8 triple plan is missing {name}"))
    };
    for name in INPUTS.into_iter().chain(OUTPUTS) {
        find(name)?;
    }
    let first = find("attn.q.values")?;
    let last = find("attn.v.values")?;
    for spec in specs {
        if INPUTS.contains(&spec.name.as_str()) {
            spec.first = spec.first.min(first);
            spec.last = spec.last.max(last);
        }
        if OUTPUTS.contains(&spec.name.as_str()) {
            spec.first = spec.first.min(first);
            spec.last = spec.last.max(first);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "fp8_prefill_triple/tests.rs"]
mod tests;
