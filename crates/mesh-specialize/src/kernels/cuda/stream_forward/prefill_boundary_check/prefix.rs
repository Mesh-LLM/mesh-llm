//! Real identity-bound checkpoint restoration, suffix continuation, and LRU eviction.
use super::super::{
    StreamForward,
    prefix_checkpoint::{Continuation, PrefixCheckpoint, RestoredPrefix},
};
use super::capture;
use crate::{
    engine::prefix_cache::{PrefixCache, PrefixIdentity},
    kernels::{
        DecoderConfig,
        cuda::{driver::Buffer, resident_model::Session},
        prefill_boundary_check::{Kv, compare},
    },
};
use anyhow::{Result, ensure};

pub(super) fn run(
    stream: &StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
    identity: PrefixIdentity,
    sidecars: &std::path::Path,
) -> Result<serde_json::Value> {
    ensure!(
        tokens.len() >= 5,
        "prefix proof requires at least five tokens"
    );
    let prefix = &tokens[..3];
    let mut source = Session::new(stream.context, config)?;
    let selected = stream.forward_prompt_chunk(prefix, &mut source, false)?;
    let hidden = stream.export_hidden(0, prefix.len())?;
    let checkpoint = PrefixCheckpoint::capture(
        stream,
        identity.clone(),
        prefix,
        &mut source,
        &hidden,
        &selected,
    )?;
    let captured = checkpoint.capture_stats();
    let bytes = checkpoint.bytes();
    let mut cache = PrefixCache::new(1, bytes)?;
    checkpoint.insert(&mut cache)?;
    let exact = cache
        .lookup(&identity, prefix)
        .ok_or_else(|| anyhow::anyhow!("exact prefix miss"))?
        .payload
        .restore(stream, &identity, prefix)?;
    ensure!(
        exact.continuation == Continuation::Selected(selected.token),
        "exact prefix selection mismatch"
    );
    compare_restored(stream, &source, &hidden, &exact, sidecars)?;
    stream.retire_boundary_readers()?;
    drop(exact);
    drop(source);
    drop(hidden);
    let mut requests = [tokens[..5].to_vec(), tokens[..5].to_vec()];
    requests[1][4] = if requests[1][4] == 0 { 1 } else { 0 };
    let mut restores = Vec::new();
    for request in &requests {
        let restored = cache
            .lookup(&identity, request)
            .ok_or_else(|| anyhow::anyhow!("suffix prefix miss"))?
            .payload
            .restore(stream, &identity, request)?;
        ensure!(
            restored.continuation == Continuation::Suffix { first: 3 },
            "suffix reused old selection"
        );
        restores.push(restored);
    }
    cache.clear();
    ensure!(cache.is_empty(), "checkpoint eviction did not clear cache");
    let mut continuations = Vec::new();
    for (request, restored) in requests.iter().zip(restores) {
        let mut cold = Session::new(stream.context, config)?;
        stream.forward_prompt_chunk(prefix, &mut cold, false)?;
        let _cold_prefix = stream.export_hidden(0, prefix.len())?;
        let expected = stream.forward_prompt_chunk(&request[3..], &mut cold, true)?;
        let expected_hidden = stream.read_hidden(0, 2)?;
        let RestoredPrefix {
            mut session,
            prefix_hidden,
            copied,
            ..
        } = restored;
        let output = stream.forward_prompt_chunk(&request[3..], &mut session, true)?;
        ensure!(
            expected.token == output.token
                && expected.logits == output.logits
                && expected_hidden == stream.read_hidden(0, 2)?,
            "restored suffix output differs from cold partition"
        );
        compare::states(
            "prefix suffix state",
            &snapshot(stream, &cold, sidecars)?,
            &snapshot(stream, &session, sidecars)?,
        )?;
        ensure!(
            prefix_hidden.len() == 3 * stream.hidden_width() * 2,
            "restored full-prefix hidden missing"
        );
        continuations.push(serde_json::json!({"tokens":request,"selected":output.token,"past":session.cursor.past(),"copied_state_bytes":copied.state_bytes,"copied_hidden_bytes":copied.hidden_bytes}));
        stream.retire_boundary_readers()?;
    }
    stream.retire_boundary_readers()?;
    Ok(
        serde_json::json!({"all_passed":true,"payload_bytes":bytes,"capture_state_bytes":captured.state_bytes,
        "capture_ranges":captured.state_ranges,"capture_hidden_bytes":captured.hidden_bytes,"capture_status_read_bytes":captured.status_read_bytes,
        "cache_hits":cache.counters().hits,"evicted_before_continuation":true,"suffixes":continuations,
        "scope":"real target checkpoint restore and suffix continuation; draft rebuild and request-latency qualification separate"}),
    )
}

fn snapshot(
    stream: &StreamForward<'_, '_, '_>,
    session: &Session<'_>,
    sidecars: &std::path::Path,
) -> Result<compare::State> {
    let kv = match stream.kv_dtype {
        crate::kernels::kv_dtype::KvDtype::Bf16 => Kv::Bf16,
        crate::kernels::kv_dtype::KvDtype::Fp8 => Kv::Fp8,
    };
    capture::snapshot(
        sidecars,
        &session.state,
        session.cursor.past(),
        session.cursor.capacity(),
        session.cursor.is_poisoned(),
        kv,
    )
}

fn compare_restored(
    stream: &StreamForward<'_, '_, '_>,
    source: &Session<'_>,
    hidden: &Buffer<'_>,
    restored: &RestoredPrefix<'_>,
    sidecars: &std::path::Path,
) -> Result<()> {
    compare::states(
        "exact prefix state",
        &snapshot(stream, source, sidecars)?,
        &snapshot(stream, &restored.session, sidecars)?,
    )?;
    let mut a = vec![0; hidden.len()];
    let mut b = vec![0; hidden.len()];
    hidden.download(&mut a)?;
    restored.prefix_hidden.download(&mut b)?;
    ensure!(a == b, "restored prefix hidden differs");
    Ok(())
}
