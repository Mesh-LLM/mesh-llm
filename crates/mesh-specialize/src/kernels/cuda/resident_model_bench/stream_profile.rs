//! Opt-in per-kernel attribution for the stream model bench.
//!
//! `MESH_SPECIALIZE_STREAM_PROFILE=prefill` adds one untimed prefill on a
//! fresh session after the timed repetitions. `decode` runs an unprofiled
//! prefill on a fresh session, then profiles [`DECODE_TOKENS`] greedy M=1
//! forwards. Each stream launch records a CUDA event pair on the stream and
//! synchronizes, so the totals rank kernels but do not equal timed wall time.
//! Graph replay is not timed per launch, so `decode` requires
//! `MESH_SPECIALIZE_DECODE_GRAPH=off`.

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
const DECODE_GRAPH_ENV: &str = "MESH_SPECIALIZE_DECODE_GRAPH";
/// Greedy M=1 forwards profiled after the prefill in `decode` mode.
const DECODE_TOKENS: usize = 8;
const VERIFY_GRAPH_ENV: &str = "MESH_SPECIALIZE_VERIFY_GRAPH";
/// Verify widths profiled in `verify` mode: mtp1 and mtp4 rounds.
const VERIFY_ROWS: [usize; 2] = [2, 5];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Off,
    Prefill,
    Decode,
    Verify,
}

impl Phase {
    pub(super) fn is_on(self) -> bool {
        self != Self::Off
    }
}

pub(super) fn current() -> Result<Phase> {
    static VALUE: OnceLock<Result<Phase, String>> = OnceLock::new();
    match VALUE.get_or_init(|| parse(std::env::var(ENV).ok().as_deref())) {
        Ok(value) => Ok(*value),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse(value: Option<&str>) -> Result<Phase, String> {
    match value {
        None | Some("off") => Ok(Phase::Off),
        Some("prefill") => Ok(Phase::Prefill),
        Some("decode") => Ok(Phase::Decode),
        Some("verify") => Ok(Phase::Verify),
        Some(_) => Err(format!("{ENV} must be off, prefill, decode or verify")),
    }
}

/// Run the selected profile on a fresh session and return the ranked table.
pub(super) fn run(
    phase: Phase,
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
    match phase {
        Phase::Off => Ok(Value::Null),
        Phase::Prefill => {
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
        Phase::Decode => {
            ensure!(
                std::env::var(DECODE_GRAPH_ENV).as_deref() == Ok("off"),
                "{ENV}=decode times eager launches; set {DECODE_GRAPH_ENV}=off"
            );
            let mut token = runner
                .forward_selected(context, module, tokens, &mut session)?
                .token;
            context.synchronize()?;
            let (generated, profile) = launch_profile::capture(context, || {
                let mut generated = Vec::with_capacity(DECODE_TOKENS);
                for _ in 0..DECODE_TOKENS {
                    token = runner
                        .forward_selected_decode(context, module, &[token], &mut session)?
                        .token;
                    generated.push(token);
                }
                Ok(generated)
            })?;
            context.synchronize()?;
            Ok(json!({
                "phase": "decode",
                "prompt_tokens": tokens.len(),
                "decode_tokens": DECODE_TOKENS,
                "generated_token_ids": generated,
                "timed": false,
                "kernels": profile,
            }))
        }
        Phase::Verify => {
            for env in [DECODE_GRAPH_ENV, VERIFY_GRAPH_ENV] {
                ensure!(
                    std::env::var(env).as_deref() == Ok("off"),
                    "{ENV}=verify times eager launches; set {env}=off"
                );
            }
            let token = runner
                .forward_selected(context, module, tokens, &mut session)?
                .token;
            context.synchronize()?;
            let mut forwards = serde_json::Map::new();
            for rows in VERIFY_ROWS {
                let inputs = vec![token; rows];
                let (output, profile) = launch_profile::capture(context, || {
                    runner.forward_verify(&inputs, &mut session)
                })?;
                context.synchronize()?;
                forwards.insert(
                    format!("rows{rows}"),
                    json!({"verify_token_ids": output, "kernels": profile}),
                );
            }
            Ok(json!({
                "phase": "verify",
                "prompt_tokens": tokens.len(),
                "timed": false,
                "forwards": forwards,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Phase, parse};

    #[test]
    fn parses_profile_modes() {
        assert_eq!(parse(None), Ok(Phase::Off));
        assert_eq!(parse(Some("off")), Ok(Phase::Off));
        assert_eq!(parse(Some("prefill")), Ok(Phase::Prefill));
        assert_eq!(parse(Some("decode")), Ok(Phase::Decode));
        assert_eq!(parse(Some("verify")), Ok(Phase::Verify));
        assert!(parse(Some("draft")).is_err());
    }
}
