//! Opt-in per-kernel prefill attribution for the stream model bench.
//!
//! `MESH_SPECIALIZE_STREAM_PROFILE=prefill` adds one untimed prefill on a
//! fresh session after the timed repetitions. Each stream launch records a CUDA
//! event pair on the stream and synchronizes, so the totals rank kernels but do
//! not equal the timed prefill wall time.

use super::super::{
    driver::{Context, Module},
    launch_profile,
    resident_model::Session,
    stream_forward::bench::{Execution, Runner},
};
use crate::kernels::DecoderConfig;
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::sync::OnceLock;

const ENV: &str = "MESH_SPECIALIZE_STREAM_PROFILE";

pub(super) fn enabled() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    match VALUE.get_or_init(|| parse(std::env::var(ENV).ok().as_deref())) {
        Ok(value) => Ok(*value),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("off") => Ok(false),
        Some("prefill") => Ok(true),
        Some(_) => Err(format!("{ENV} must be off or prefill")),
    }
}

/// Run one profiled prefill on a fresh session and return the ranked table.
pub(super) fn prefill(
    context: &Context,
    module: &Module<'_>,
    runner: &Runner<'_, '_, '_, '_>,
    execution: Execution,
    config: &DecoderConfig,
    tokens: &[u32],
) -> Result<Value> {
    ensure!(
        execution == Execution::Stream,
        "{ENV} times stream launches; set MESH_SPECIALIZE_EXECUTION=stream"
    );
    let mut session = Session::new(context, config)?;
    context.synchronize()?;
    let (output, profile) = launch_profile::capture(context, || {
        runner.forward_selected(context, module, tokens, &mut session)
    })?;
    context.synchronize()?;
    Ok(json!({
        "phase": "prefill",
        "prompt_tokens": tokens.len(),
        "output_token_id": output.token,
        "timed": false,
        "kernels": profile,
    }))
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn parses_profile_modes() {
        assert_eq!(parse(None), Ok(false));
        assert_eq!(parse(Some("off")), Ok(false));
        assert_eq!(parse(Some("prefill")), Ok(true));
        assert!(parse(Some("decode")).is_err());
    }
}
