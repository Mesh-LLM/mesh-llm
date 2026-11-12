//! Diagnostic logical eviction; an external owner defers packed device destruction.
use super::{
    super::{
        StreamForward,
        executor::{EagerBackend, Work},
        prefix_checkpoint::{Continuation, PrefixCheckpoint},
    },
    capture,
};
use crate::{
    engine::{
        executor::{Error, Event, SerialExecutor, Ticket},
        prefix_cache::{PrefixCache, PrefixIdentity},
    },
    kernels::{
        DecoderConfig,
        cuda::{driver::Buffer, resident_model::Session},
        prefill_boundary_check::{Kv, compare},
    },
};
use anyhow::{Context as _, Result, ensure};
use std::{
    path::Path,
    rc::{Rc, Weak},
    task::Poll,
    time::Instant,
};

#[derive(serde::Serialize)]
struct Extents {
    packed: (u64, usize),
    restored_state: (u64, usize),
    restored_hidden: (u64, usize),
}

struct Prepared<'ctx> {
    // Constructed before the executor: unwinding drains readers before these drop.
    owner: Rc<PrefixCheckpoint<'ctx>>,
    weak: Weak<PrefixCheckpoint<'ctx>>,
    cache: PrefixCache<Rc<PrefixCheckpoint<'ctx>>>,
    hidden: Buffer<'ctx>,
    identity: PrefixIdentity,
    request: Vec<u32>,
    extents: Extents,
    prefix_source: compare::State,
    prefix_restored: compare::State,
    prefix_hidden: compare::Blob,
    control_state: compare::State,
    control_id: u32,
    control_logits: Vec<u16>,
    copies: serde_json::Value,
}

#[derive(serde::Serialize)]
struct Eviction {
    cache_entries_before: usize,
    cache_bytes_before: usize,
    rc_before: usize,
    cache_entries_after: usize,
    cache_bytes_after: usize,
    rc_after: usize,
    retained_packed_bytes: usize,
}

#[derive(serde::Serialize)]
struct Pending {
    before_clear: bool,
    after_clear: bool,
    busy_before_clear: bool,
    busy_after_clear: bool,
    work_retained: bool,
    cache_miss_after_clear: bool,
    clear_started_seconds: f64,
    clear_returned_seconds: f64,
    second_query_seconds: f64,
    eviction: Eviction,
}

fn disjoint(a: (u64, usize), b: (u64, usize)) -> Result<()> {
    ensure!(
        a.0 != 0 && b.0 != 0 && a.1 != 0 && b.1 != 0,
        "empty device extent"
    );
    let a_end =
        a.0.checked_add(u64::try_from(a.1)?)
            .context("extent overflow")?;
    let b_end =
        b.0.checked_add(u64::try_from(b.1)?)
            .context("extent overflow")?;
    ensure!(
        a_end <= b.0 || b_end <= a.0,
        "device address intervals overlap"
    );
    Ok(())
}

fn extents(
    owner: &PrefixCheckpoint<'_>,
    session: &Session<'_>,
    hidden: &Buffer<'_>,
) -> Result<Extents> {
    let extents = Extents {
        packed: owner.diagnostic_extent(),
        restored_state: session.state.extent(),
        restored_hidden: (hidden.pointer(), hidden.len()),
    };
    disjoint(extents.packed, extents.restored_state)?;
    disjoint(extents.packed, extents.restored_hidden)?;
    disjoint(extents.restored_state, extents.restored_hidden)?;
    Ok(extents)
}

fn snapshot(
    stream: &StreamForward<'_, '_, '_>,
    session: &Session<'_>,
    sidecars: &Path,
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

fn hidden_blob(hidden: &Buffer<'_>, sidecars: &Path) -> Result<compare::Blob> {
    compare::Blob::capture(sidecars, hidden.len(), |offset, bytes| {
        hidden.download_at(offset, bytes)
    })
}

fn cold_control(
    stream: &StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    request: &[u32],
    sidecars: &Path,
) -> Result<(u32, Vec<u16>, compare::State)> {
    let mut cold = Session::new(stream.context, config)?;
    stream.forward(&request[..3], &mut cold, false)?;
    let id = stream.forward(&request[3..], &mut cold, false)?.token;
    let logits = stream.completed_prefill_logits()?;
    let state = snapshot(stream, &cold, sidecars)?;
    stream.retire_boundary_readers()?;
    // The cold device owner drops here, before any gated suffix is submitted.
    Ok((id, logits, state))
}

fn setup<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    config: &DecoderConfig,
    tokens: &[u32],
    identity: PrefixIdentity,
    sidecars: &Path,
) -> Result<(Prepared<'ctx>, Work<'ctx>)> {
    ensure!(tokens.len() >= 4, "pending prefix proof needs four tokens");
    stream.retire_boundary_readers()?;
    let request = tokens[..4].to_vec();
    let prefix = &request[..3];
    let mut source = Session::new(stream.context, config)?;
    // Head::Last on both paths: EagerBackend does not use the prefill-only head.
    let selected = stream.forward(prefix, &mut source, false)?;
    let hidden = stream.export_hidden(0, 3)?;
    let owner = Rc::new(PrefixCheckpoint::capture(
        stream,
        identity.clone(),
        prefix,
        &mut source,
        &hidden,
        &selected,
    )?);
    let captured = owner.capture_stats();
    let weak = Rc::downgrade(&owner);
    let mut cache = PrefixCache::new(1, owner.bytes())?;
    cache.insert(
        identity.clone(),
        prefix.to_vec(),
        owner.bytes(),
        Rc::clone(&owner),
    )?;
    let matched = cache
        .lookup(&identity, &request)
        .context("checkpoint miss")?;
    ensure!(
        matched.prefix_len == 3 && Rc::ptr_eq(matched.payload, &owner),
        "wrong cached owner"
    );
    let restored = matched.payload.restore(stream, &identity, &request)?;
    ensure!(
        restored.continuation == Continuation::Suffix { first: 3 }
            && restored.session.cursor.past() == 3,
        "wrong restored frontier"
    );
    let extents = extents(&owner, &restored.session, &restored.prefix_hidden)?;
    let prefix_source = snapshot(stream, &source, sidecars)?;
    let prefix_restored = snapshot(stream, &restored.session, sidecars)?;
    compare::states("restored prefix", &prefix_source, &prefix_restored)?;
    let prefix_hidden = hidden_blob(&hidden, sidecars)?;
    prefix_hidden.compare(
        "restored prefix hidden",
        &hidden_blob(&restored.prefix_hidden, sidecars)?,
    )?;
    drop(hidden);
    drop(source);
    let (control_id, control_logits, control_state) =
        cold_control(stream, config, &request, sidecars)?;
    let copies = serde_json::json!({
        "capture":{"state_bytes":captured.state_bytes,"ranges":captured.state_ranges,
            "hidden_bytes":captured.hidden_bytes,"status_read_bytes":captured.status_read_bytes},
        "restore":{"state_bytes":restored.copied.state_bytes,"ranges":restored.copied.state_ranges,
            "hidden_bytes":restored.copied.hidden_bytes,"hidden_copies":restored.copied.hidden_copies}
    });
    let work = Work {
        tokens: request[3..].to_vec(),
        session: restored.session,
    };
    Ok((
        Prepared {
            owner,
            weak,
            cache,
            hidden: restored.prefix_hidden,
            identity,
            request,
            extents,
            prefix_source,
            prefix_restored,
            prefix_hidden,
            control_state,
            control_id,
            control_logits,
            copies,
        },
        work,
    ))
}

// Host ownership only. This guard never manufactures or counts CUDA readers.
fn clear_retaining<T>(
    cache: &mut PrefixCache<Rc<T>>,
    owner: &Rc<T>,
    bytes: usize,
) -> Result<Eviction> {
    let cache_entries_before = cache.len();
    let cache_bytes_before = cache.bytes();
    let rc_before = Rc::strong_count(owner);
    ensure!(
        cache_entries_before == 1 && cache_bytes_before == bytes && rc_before == 2,
        "logical eviction lacks the explicit external owner"
    );
    cache.clear();
    let observation = Eviction {
        cache_entries_before,
        cache_bytes_before,
        rc_before,
        cache_entries_after: cache.len(),
        cache_bytes_after: cache.bytes(),
        rc_after: Rc::strong_count(owner),
        retained_packed_bytes: bytes,
    };
    ensure!(
        observation.cache_entries_after == 0
            && observation.cache_bytes_after == 0
            && observation.rc_after == 1,
        "logical eviction released external ownership"
    );
    Ok(observation)
}

fn pending_clear(
    executor: &mut SerialExecutor<EagerBackend<'_, '_, '_, '_>>,
    ticket: &Ticket,
    prepared: &mut Prepared<'_>,
    start: Instant,
) -> Result<Pending> {
    let before_clear = executor
        .poll(ticket)
        .map_err(|e| anyhow::anyhow!("first query: {e:?}"))?
        .is_pending();
    let busy_before_clear = matches!(executor.reserve(), Err(Error::Busy));
    ensure!(
        before_clear && busy_before_clear,
        "suffix not pending before clear"
    );
    let clear_started_seconds = start.elapsed().as_secs_f64();
    let eviction = clear_retaining(&mut prepared.cache, &prepared.owner, prepared.owner.bytes())?;
    let clear_returned_seconds = start.elapsed().as_secs_f64();
    let cache_miss_after_clear = prepared
        .cache
        .lookup(&prepared.identity, &prepared.request)
        .is_none();
    let after_clear = executor
        .poll(ticket)
        .map_err(|e| anyhow::anyhow!("second query: {e:?}"))?
        .is_pending();
    let second_query_seconds = start.elapsed().as_secs_f64();
    let busy_after_clear = matches!(executor.reserve(), Err(Error::Busy));
    let work_retained = executor.has_pending_work();
    ensure!(
        after_clear && busy_after_clear && work_retained && cache_miss_after_clear,
        "clear changed pending ownership"
    );
    ensure!(
        prepared.owner.diagnostic_extent() == prepared.extents.packed
            && (prepared.hidden.pointer(), prepared.hidden.len())
                == prepared.extents.restored_hidden,
        "retained allocation extent changed"
    );
    Ok(Pending {
        before_clear,
        after_clear,
        busy_before_clear,
        busy_after_clear,
        work_retained,
        cache_miss_after_clear,
        clear_started_seconds,
        clear_returned_seconds,
        second_query_seconds,
        eviction,
    })
}

fn execute<'ctx>(
    stream: &mut StreamForward<'_, '_, 'ctx>,
    work: Work<'ctx>,
    prepared: &mut Prepared<'ctx>,
) -> Result<(Session<'ctx>, u32, serde_json::Value)> {
    let start = Instant::now();
    let (backend, wait) = EagerBackend::new(stream, true)?;
    let mut executor = SerialExecutor::new(backend);
    let ticket = executor
        .reserve()
        .map_err(|e| anyhow::anyhow!("reserve suffix: {e:?}"))?;
    executor
        .submit(&ticket, work)
        .map_err(|(e, _)| anyhow::anyhow!("submit suffix: {e:?}"))?;
    wait.entered()?;
    // This helper uses only host metadata and exact nonblocking event queries.
    let pending = pending_clear(&mut executor, &ticket, prepared, start)?;
    wait.release();
    wait.complete()?;
    ensure!(
        matches!(executor.poll(&ticket), Ok(Poll::Ready(Event::Ready(ref actual)))
        if actual == &ticket),
        "suffix did not retire its exact ticket"
    );
    let committed = executor
        .commit(&ticket)
        .map_err(|e| anyhow::anyhow!("commit suffix: {e:?}"))?;
    let retired_seconds = start.elapsed().as_secs_f64();
    let committed_extent = committed.work.session.state.extent();
    let committed_past = committed.work.session.cursor.past();
    ensure!(
        committed_extent == prepared.extents.restored_state
            && committed_past == 4
            && !committed.work.session.cursor.is_poisoned(),
        "suffix changed restored owner/cursor"
    );
    let watchdogs = wait.watchdog_reports()?;
    ensure!(watchdogs.len() == 1, "suffix watchdog receipt missing");
    let stale_ticket = matches!(executor.poll(&ticket), Err(Error::StaleTicket));
    executor
        .drain()
        .map_err(|e| anyhow::anyhow!("suffix drain: {e:?}"))?;
    let closed = executor.is_closed();
    let empty = !executor.has_pending_work();
    ensure!(
        stale_ticket && closed && empty,
        "suffix executor did not close empty"
    );
    drop(executor);
    let counters = prepared.cache.counters();
    let observed = serde_json::json!({"pending":pending,"retired_seconds":retired_seconds,
        "watchdogs":watchdogs,"stale_ticket_rejected":stale_ticket,"closed":closed,"empty":empty,
        "committed_extent":committed_extent,"committed_past":committed_past,
        "cache_counters":{"hits":counters.hits,"misses":counters.misses,"evictions":counters.evictions}});
    Ok((committed.work.session, committed.output.token, observed))
}

pub(super) fn selected(
    mode: &str,
    stream: &mut StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
    identity: PrefixIdentity,
    sidecars: &Path,
) -> Result<serde_json::Value> {
    match mode {
        "on" => super::prefix::run(stream, config, tokens, identity, sidecars),
        "eager-pending-eviction" => run(stream, config, tokens, identity, sidecars),
        _ => anyhow::bail!("unsupported prefix diagnostic mode"),
    }
}

fn run(
    stream: &mut StreamForward<'_, '_, '_>,
    config: &DecoderConfig,
    tokens: &[u32],
    identity: PrefixIdentity,
    sidecars: &Path,
) -> Result<serde_json::Value> {
    super::super::pending_forward::ensure_eager(stream)?;
    let (mut prepared, work) = setup(stream, config, tokens, identity, sidecars)?;
    // prepared (packed/hidden/cache owners) outlives execute's draining executor.
    let (session, selected, observed) = execute(stream, work, &mut prepared)?;
    let logits = stream.completed_prefill_logits()?;
    let logits_exact = logits == prepared.control_logits;
    let id_exact = selected == prepared.control_id;
    ensure!(
        logits_exact && id_exact,
        "pending suffix differs from cold [3,1] control"
    );
    let state = snapshot(stream, &session, sidecars)?;
    compare::states("pending prefix suffix", &prepared.control_state, &state)?;
    let hidden = hidden_blob(&prepared.hidden, sidecars)?;
    prepared
        .prefix_hidden
        .compare("retained prefix hidden", &hidden)?;
    let rc_before_drop = Rc::strong_count(&prepared.owner);
    ensure!(
        rc_before_drop == 1 && prepared.cache.is_empty(),
        "packed owner still shared"
    );
    let mut report = serde_json::json!({
        "all_passed":id_exact && logits_exact,
        "mode":"eager-pending-eviction", "request_tokens":prepared.request,"partition":[3,1],
        "selected_id":selected,"cold_control_id":prepared.control_id,"ids_exact":id_exact,
        "logits_exact":logits_exact,"logits":logits,"cold_control_logits":prepared.control_logits,
        "copies":prepared.copies,"extents":prepared.extents,"observed":observed,"rc_before_payload_drop":rc_before_drop,
        "states":{"prefix_source":prepared.prefix_source,"prefix_restored":prepared.prefix_restored,
            "cold_suffix":prepared.control_state,"pending_suffix":state},
        "hidden":{"prefix_source":prepared.prefix_hidden,"retained_restored":hidden},
        "scope":"diagnostic-only logical cache clear with externally retained packed bytes until retirement; synchronous independent restore; address intervals only, not physical pages, async borrowed cache, production eviction policy, physical reclaim measurement, performance or full C3"
    });
    // Exact event retired, Work committed and executor drained before actual payload drop.
    drop(prepared.owner);
    let destroyed = prepared.weak.strong_count() == 0 && prepared.weak.upgrade().is_none();
    ensure!(destroyed, "packed owner survived retirement drop");
    report["packed_owner_destroyed_after_retirement"] = serde_json::json!(destroyed);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_intervals_reject_overlap_empty_and_overflow() {
        assert!(disjoint((8, 8), (16, 1)).is_ok());
        assert!(disjoint((16, 1), (8, 8)).is_ok());
        assert!(disjoint((8, 8), (15, 2)).is_err());
        assert!(disjoint((8, 8), (9, 1)).is_err());
        assert!(disjoint((8, 8), (8, 8)).is_err());
        assert!(disjoint((0, 1), (8, 8)).is_err());
        assert!(disjoint((8, 0), (16, 1)).is_err());
        assert!(disjoint((8, 1), (0, 1)).is_err());
        assert!(disjoint((8, 1), (16, 0)).is_err());
        assert!(disjoint((u64::MAX, 1), (8, 1)).is_err());
        assert!(disjoint((8, 1), (u64::MAX, 1)).is_err());
        assert!(disjoint((u64::MAX - 1, 1), (8, 1)).is_ok());
    }

    #[test]
    fn logical_clear_keeps_external_payload_until_last_owner_drops() {
        let id = PrefixIdentity::new("w", "p", "kv", "g").unwrap();
        let owner = Rc::new(7);
        let weak = Rc::downgrade(&owner);
        let mut cache = PrefixCache::new(1, 1).unwrap();
        cache.insert(id, vec![1], 1, Rc::clone(&owner)).unwrap();
        let extra = Rc::clone(&owner);
        assert!(clear_retaining(&mut cache, &owner, 1).is_err());
        assert_eq!(cache.len(), 1);
        drop(extra);
        let observation = clear_retaining(&mut cache, &owner, 1).unwrap();
        assert_eq!((observation.rc_before, observation.rc_after), (2, 1));
        assert_eq!((cache.len(), cache.bytes()), (0, 0));
        assert_eq!(weak.strong_count(), 1);
        assert_eq!(*owner, 7);
        drop(owner);
        assert_eq!(weak.strong_count(), 0);
        assert!(weak.upgrade().is_none());
    }
}
