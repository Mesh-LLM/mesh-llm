//! Real sparse target forks retain defined state and independent continuation.
use super::{super::StreamForward, capture};
use crate::kernels::{
    DecoderConfig,
    cuda::resident_model::Session,
    prefill_boundary_check::{Kv, compare},
};
use anyhow::{Result, ensure};

pub(super) fn run(
    stream: &StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
    sidecars: &std::path::Path,
) -> Result<serde_json::Value> {
    ensure!(
        tokens.len() >= 5,
        "context state proof requires five prompt tokens"
    );
    let mut source = Session::new(stream.context, config)?;
    stream.forward_prompt_chunk(&tokens[..3], &mut source, false)?;
    stream.retire_boundary_readers()?;
    let mut fork = source.fork(stream.context)?;
    let initial = source.state.storage_report();
    ensure!(
        initial == fork.state.storage_report(),
        "fork changed physical state coverage"
    );
    let kv = match stream.kv_dtype {
        crate::kernels::kv_dtype::KvDtype::Bf16 => Kv::Bf16,
        crate::kernels::kv_dtype::KvDtype::Fp8 => Kv::Fp8,
    };
    let snapshot = |session: &Session<'_>| {
        capture::snapshot(
            sidecars,
            &session.state,
            session.cursor.past(),
            session.cursor.capacity(),
            session.cursor.is_poisoned(),
            kv,
        )
    };
    compare::states(
        "context fork defined prefix",
        &snapshot(&source)?,
        &snapshot(&fork)?,
    )?;
    let source_address = source.state.extent().0;
    let fork_address = fork.state.extent().0;
    ensure!(
        source_address != fork_address,
        "fork reused mutable target storage"
    );
    let expected = stream.forward_prompt_chunk(&tokens[3..5], &mut source, true)?;
    let expected_hidden = stream.read_hidden(0, 2)?;
    stream.retire_boundary_readers()?;
    let output = stream.forward_prompt_chunk(&tokens[3..5], &mut fork, true)?;
    ensure!(
        expected.token == output.token
            && expected.logits == output.logits
            && expected_hidden == stream.read_hidden(0, 2)?,
        "fork continuation changed hidden/logits/selection"
    );
    compare::states(
        "context fork continued state",
        &snapshot(&source)?,
        &snapshot(&fork)?,
    )?;
    ensure!(
        source.state.extent().0 == source_address && fork.state.extent().0 == fork_address,
        "context growth moved state addresses"
    );
    let final_storage = fork.state.storage_report();
    stream.retire_boundary_readers()?;
    Ok(
        serde_json::json!({"all_passed":true,"initial_storage":initial,"final_storage":final_storage,
        "actual_prompt_forwards":3,"defined_state_equal":true,"continuation_logits_exact":true,
        "independent_owners":true,"stable_addresses":true,"scope":"real target prefix fork and continuation; dense/paged memory and safety qualification separate"}),
    )
}
