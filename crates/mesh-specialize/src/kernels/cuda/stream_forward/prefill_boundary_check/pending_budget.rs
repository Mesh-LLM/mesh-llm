//! Explicit calibration and real pending quota denial; not baseline qualification.
use super::{
    super::{
        StreamForward,
        executor::{EagerBackend, Work},
    },
    capture,
};
use crate::{
    engine::{
        context_budget::CapacityError,
        executor::{Error, Event, SerialExecutor, Ticket},
    },
    kernels::{
        DecoderConfig,
        cuda::{driver::Context, resident_model::Session},
        prefill_boundary_check::{BoundaryCheckRequest, Kv, compare},
    },
};
use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path, task::Poll, time::Instant};

const SCHEMA: &str = "target-vmm-budget-probe-v1";
const CALIBRATION: &str = "MESH_SPECIALIZE_TARGET_VMM_CALIBRATION";
const MAX_CALIBRATION: u64 = 16 * 1024 * 1024;

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Binding {
    artifact_sha256: String,
    ptx_sha256: String,
    execution_sha256: String,
    case_sha256: String,
    layout_sha256: String,
    capacity: usize,
    kv: Kv,
    max_rows: usize,
    tokens: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Geometry {
    residual: usize,
    initial: usize,
    mapped: usize,
    granularity: usize,
}

impl Geometry {
    fn delta(self) -> Result<usize> {
        let delta = self
            .mapped
            .checked_sub(self.initial)
            .context("mapped bytes below initialization")?;
        ensure!(
            self.initial > 0 && delta > 0 && self.granularity.is_power_of_two(),
            "no measurable page growth"
        );
        ensure!(
            self.initial.is_multiple_of(self.granularity)
                && self.mapped.is_multiple_of(self.granularity)
                && self.residual.is_multiple_of(self.granularity),
            "non-page-aligned owner usage"
        );
        Ok(delta)
    }
    fn cap(self) -> Result<usize> {
        self.delta()?;
        self.residual
            .checked_add(self.initial)
            .and_then(|n| n.checked_add(self.mapped))
            .context("confirmation cap overflow")
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cold {
    id: u32,
    logits: Vec<u16>,
    state: compare::State,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    schema: String,
    phase: String,
    process_id: u32,
    all_passed: bool,
    binding: Binding,
    geometry: Geometry,
    observed_limit: usize,
    probe_setup_peak: usize,
    confirmation_cap: usize,
    cold: Cold,
    claim: String,
    #[serde(default, rename = "identity", skip_serializing_if = "Option::is_none")]
    identity: Option<mesh_llm_native_runtime::model_identity::ModelIdentity>,
    #[serde(
        default,
        rename = "model_source",
        skip_serializing_if = "Option::is_none"
    )]
    _model_source: Option<serde_json::Value>,
}

struct Input<'a> {
    config: &'a DecoderConfig,
    case: &'a BoundaryCheckRequest,
    sidecars: &'a Path,
    binding: Binding,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
struct Storage {
    mapped: usize,
    granularity: usize,
}

fn digest(bytes: impl AsRef<[u8]>) -> String {
    hex::encode(Sha256::digest(bytes.as_ref()))
}

fn usage(context: &Context) -> Result<(usize, usize)> {
    context
        .target_vmm_budget_usage()
        .context("probe requires an explicit target VMM budget")
}

fn storage(session: &Session<'_>) -> Result<Storage> {
    let report = session.state.storage_report();
    ensure!(
        report["kind"] == "paged",
        "probe requires paged target state"
    );
    let field = |name: &str| -> Result<usize> {
        usize::try_from(
            report["vmm"][name]
                .as_u64()
                .context("missing VMM owner fact")?,
        )
        .map_err(Into::into)
    };
    Ok(Storage {
        mapped: field("mapped_bytes")?,
        granularity: field("page_granularity_bytes")?,
    })
}

fn snapshot(session: &Session<'_>, input: &Input<'_>) -> Result<compare::State> {
    capture::snapshot(
        input.sidecars,
        &session.state,
        session.cursor.past(),
        session.cursor.capacity(),
        session.cursor.is_poisoned(),
        input.case.kv,
    )
}

fn validate_cold(cold: &Cold, binding: &Binding) -> Result<()> {
    ensure!(
        (cold.id as usize) < 248_320 && cold.logits.len() == 248_320,
        "invalid cold result"
    );
    ensure!(
        cold.state.past == binding.tokens.len()
            && cold.state.capacity == binding.capacity
            && !cold.state.poisoned,
        "invalid cold frontier"
    );
    let dtype = match binding.kv {
        Kv::Bf16 => crate::kernels::kv_dtype::KvDtype::Bf16,
        Kv::Fp8 => crate::kernels::kv_dtype::KvDtype::Fp8,
    };
    let layout =
        crate::packages::qwen3_8_27b::schedule::Schedule::with_kv_dtype(binding.capacity, dtype)?
            .states;
    let ranges = compare::defined_ranges(&layout, cold.state.past, binding.capacity, binding.kv)?;
    ensure!(
        cold.state.regions.len() == ranges.len(),
        "incomplete cold state"
    );
    for (region, range) in cold.state.regions.iter().zip(ranges) {
        ensure!(
            region.range == range && region.data.len() == range.bytes,
            "noncanonical cold state"
        );
        if range.name.ends_with("_status") {
            ensure!(region.data.all_zero()?, "cold FP8 status failure");
        }
    }
    compare::states("calibration sidecars", &cold.state, &cold.state)
}

fn read_calibration(input: &Input<'_>) -> Result<(Calibration, String)> {
    let path = std::env::var(CALIBRATION).context("confirmation requires calibration path")?;
    ensure!(
        Path::new(&path).is_absolute(),
        "calibration path must be absolute"
    );
    let mut bytes = Vec::new();
    File::open(&path)?
        .take(MAX_CALIBRATION + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_CALIBRATION,
        "calibration receipt too large"
    );
    let receipt: Calibration = serde_json::from_slice(&bytes)?;
    if let Some(identity) = &receipt.identity {
        ensure!(
            digest(serde_json::to_vec(identity)?) == input.binding.artifact_sha256,
            "calibration wrapper identity mismatch"
        );
    }
    validate_calibration(&receipt, &input.binding)?;
    validate_cold(&receipt.cold, &input.binding)?;
    Ok((receipt, digest(&bytes)))
}

fn validate_calibration(receipt: &Calibration, binding: &Binding) -> Result<()> {
    ensure!(
        receipt.schema == SCHEMA
            && receipt.phase == "budget-calibrate"
            && receipt.process_id > 0
            && receipt.all_passed,
        "not a successful quota calibration"
    );
    ensure!(
        receipt.binding == *binding,
        "calibration input identity mismatch"
    );
    ensure!(
        !binding.tokens.is_empty()
            && binding.tokens.len() <= binding.max_rows
            && binding.tokens.len() <= binding.capacity
            && binding.tokens.iter().all(|&token| token < 248_320),
        "invalid calibration input shape"
    );
    ensure!(
        receipt.confirmation_cap == receipt.geometry.cap()?
            && receipt.probe_setup_peak <= receipt.confirmation_cap
            && receipt.probe_setup_peak <= receipt.observed_limit,
        "invalid calibration cap/peak"
    );
    let baseline = receipt
        .geometry
        .residual
        .checked_add(receipt.geometry.mapped)
        .context("calibration usage overflow")?;
    ensure!(
        receipt.probe_setup_peak >= baseline && !receipt.claim.is_empty(),
        "invalid calibration usage"
    );
    Ok(())
}

fn cold_control(
    stream: &StreamForward<'_, '_, '_>,
    input: &Input<'_>,
) -> Result<(Cold, Geometry, usize)> {
    let context = stream.context;
    let (limit, residual) = usage(context)?;
    let mut session = Session::new(context, input.config)?;
    let initial = storage(&session)?;
    let initialized_used = usage(context)?.1;
    ensure!(
        initialized_used
            == residual
                .checked_add(initial.mapped)
                .context("initial usage overflow")?,
        "unexpected initial ledger delta"
    );
    let id = stream
        .forward(&input.binding.tokens, &mut session, false)?
        .token;
    let mapped = storage(&session)?;
    let used = usage(context)?.1;
    let geometry = Geometry {
        residual,
        initial: initial.mapped,
        mapped: mapped.mapped,
        granularity: mapped.granularity,
    };
    geometry.delta()?;
    ensure!(
        initial.granularity == mapped.granularity
            && used
                == residual
                    .checked_add(mapped.mapped)
                    .context("cold usage overflow")?,
        "cold ledger mismatch"
    );
    let cold = Cold {
        id,
        logits: stream.completed_prefill_logits()?,
        state: snapshot(&session, input)?,
    };
    validate_cold(&cold, &input.binding)?;
    stream.retire_boundary_readers()?;
    drop(session);
    ensure!(
        usage(context)? == (limit, residual),
        "cold pages not released"
    );
    Ok((cold, geometry, used.max(initialized_used)))
}

fn calibrate(stream: &StreamForward<'_, '_, '_>, input: Input<'_>) -> Result<serde_json::Value> {
    let observed_limit = usage(stream.context)?.0;
    let (cold, geometry, cold_peak) = cold_control(stream, &input)?;
    let a = Session::new(stream.context, input.config)?;
    let b = Session::new(stream.context, input.config)?;
    let expected = Storage {
        mapped: geometry.initial,
        granularity: geometry.granularity,
    };
    ensure!(
        storage(&a)? == expected && storage(&b)? == expected,
        "calibration initialization changed"
    );
    let used = usage(stream.context)?.1;
    let initialized = geometry
        .initial
        .checked_mul(2)
        .and_then(|n| geometry.residual.checked_add(n))
        .context("setup usage overflow")?;
    ensure!(used == initialized, "calibration setup ledger mismatch");
    drop(b);
    drop(a);
    ensure!(
        usage(stream.context)?.1 == geometry.residual,
        "calibration owners remain charged"
    );
    let confirmation_cap = geometry.cap()?;
    let receipt = Calibration {
        schema: SCHEMA.into(),
        phase: "budget-calibrate".into(),
        process_id: std::process::id(),
        all_passed: true,
        identity: None,
        _model_source: None,
        binding: input.binding,
        geometry,
        observed_limit,
        probe_setup_peak: used.max(cold_peak),
        confirmation_cap,
        cold,
        claim: "diagnostic-calibration-only-not-baseline-qualification-or-native-quota-denial"
            .into(),
    };
    validate_calibration(&receipt, &receipt.binding)?;
    Ok(serde_json::to_value(receipt)?)
}

// Keep backend anyhow chains intact instead of flattening them into Debug prose.
fn executor_result<T>(result: std::result::Result<T, Error<anyhow::Error>>) -> Result<T> {
    result.map_err(|error| match error {
        Error::Backend(error) => error,
        other => anyhow::anyhow!("executor error: {other:?}"),
    })
}

fn phase<T>(started: Instant, stage: &str, call: impl FnOnce() -> Result<T>) -> Result<T> {
    let boundary = Instant::now();
    call().with_context(|| {
        format!(
            "quota phase={stage}, phase_elapsed_seconds={:.6}, total_elapsed_seconds={:.6}",
            boundary.elapsed().as_secs_f64(),
            started.elapsed().as_secs_f64()
        )
    })
}

fn denied_while_pending(
    executor: &mut SerialExecutor<EagerBackend<'_, '_, '_, '_>>,
    ticket: &Ticket,
    b: &mut Session<'_>,
    context: &Context,
    geometry: Geometry,
    rows: usize,
    started: Instant,
) -> Result<serde_json::Value> {
    let before = phase(started, "denial.storage_before", || storage(b))?;
    let address = b.state.extent();
    let ledger = phase(started, "denial.ledger_before", || usage(context))?;
    let first_pending = phase(started, "denial.first_poll", || {
        executor_result(executor.poll(ticket))
    })?
    .is_pending();
    let first_busy = matches!(executor.reserve(), Err(Error::Busy));
    ensure!(
        first_pending && first_busy && ledger == (geometry.cap()?, geometry.cap()?),
        "A not pending at full quota"
    );
    let frontier_started = Instant::now();
    let error = match b.state.ensure_frontier(0, rows, b.cursor.capacity()) {
        Err(error) => error,
        Ok(()) => {
            anyhow::bail!("quota phase=denial.ensure_frontier: B frontier unexpectedly admitted")
        }
    };
    let denial_seconds = frontier_started.elapsed().as_secs_f64();
    let Some(typed) = error.downcast_ref::<CapacityError>() else {
        return Err(error).with_context(|| format!(
            "quota phase=denial.ensure_frontier, phase_elapsed_seconds={denial_seconds:.6}: B error was not quota exhaustion"
        ));
    };
    let (requested, available) = match *typed {
        CapacityError::Exhausted {
            requested,
            available,
        } => (requested, available),
        CapacityError::InvalidSplit { .. } => anyhow::bail!("B returned an internal split error"),
    };
    ensure!(
        requested == geometry.delta()? && available == 0,
        "wrong denied page delta"
    );
    let after = phase(started, "denial.storage_after", || storage(b))?;
    let second_pending = phase(started, "denial.second_poll", || {
        executor_result(executor.poll(ticket))
    })?
    .is_pending();
    let second_busy = matches!(executor.reserve(), Err(Error::Busy));
    let retained = executor.has_pending_work();
    ensure!(
        before == after
            && b.state.extent() == address
            && b.cursor.past() == 0
            && !b.cursor.is_poisoned()
            && usage(context)? == ledger,
        "denial mutated B or ledger"
    );
    ensure!(
        second_pending && second_busy && retained,
        "denial retired or released A"
    );
    Ok(
        serde_json::json!({"first_pending":first_pending,"first_busy":first_busy,
        "second_pending":second_pending,"second_busy":second_busy,"work_retained":retained,
        "requested_bytes":requested,"available_bytes":available,"b_before":before,"b_after":after,
        "b_extent":address,"b_past":b.cursor.past(),"b_poisoned":b.cursor.is_poisoned(),
        "ledger_before":ledger,"ledger_after":usage(context)?,"host_denial_seconds":denial_seconds}),
    )
}

fn gated_a<'ctx>(
    stream: &mut StreamForward<'_, '_, 'ctx>,
    a: Work<'ctx>,
    b: &mut Session<'ctx>,
    geometry: Geometry,
) -> Result<(Session<'ctx>, u32, serde_json::Value)> {
    let started = Instant::now();
    let context = stream.context;
    let address = a.session.state.extent();
    let rows = a.tokens.len();
    let gate_placement = super::super::pending_forward::GatePlacement::BeforeCompletion;
    let (backend, wait) = phase(started, "backend.new", || {
        EagerBackend::new_for_quota(stream, gate_placement)
    })?;
    let mut executor = SerialExecutor::new(backend);
    let ticket = phase(started, "reserve", || executor_result(executor.reserve()))?;
    phase(started, "submit", || {
        executor_result(executor.submit(&ticket, a).map_err(|(error, _)| error))
    })?;
    let submitted_seconds = started.elapsed().as_secs_f64();
    phase(started, "entered", || wait.entered())
        .with_context(|| format!("quota submit_returned_seconds={submitted_seconds:.6}"))?;
    let entered_seconds = started.elapsed().as_secs_f64();
    let denial = phase(started, "denial", || {
        denied_while_pending(&mut executor, &ticket, b, context, geometry, rows, started)
    }).with_context(|| format!(
        "quota boundaries: submit_returned_seconds={submitted_seconds:.6}, entered_returned_seconds={entered_seconds:.6}"
    ))?;
    let denied_seconds = started.elapsed().as_secs_f64();
    wait.release();
    let released_seconds = started.elapsed().as_secs_f64();
    phase(started, "complete", || wait.complete()).with_context(|| format!(
        "quota boundaries: submit_returned_seconds={submitted_seconds:.6}, entered_returned_seconds={entered_seconds:.6}, denial_returned_seconds={denied_seconds:.6}, release_returned_seconds={released_seconds:.6}"
    ))?;
    let event = phase(started, "retired_poll", || {
        executor_result(executor.poll(&ticket))
    })?;
    ensure!(
        matches!(event, Poll::Ready(Event::Ready(ref actual)) if actual == &ticket),
        "quota phase=retired_poll: wrong A retirement ticket"
    );
    let committed = phase(started, "commit", || {
        executor_result(executor.commit(&ticket))
    })?;
    ensure!(
        committed.work.session.state.extent() == address
            && committed.work.session.cursor.past() == rows
            && !committed.work.session.cursor.is_poisoned(),
        "A owner/cursor changed"
    );
    ensure!(
        usage(context)? == (geometry.cap()?, geometry.cap()?),
        "commit refunded live pages"
    );
    let watchdogs = phase(started, "watchdog_reports", || wait.watchdog_reports())?;
    ensure!(watchdogs.len() == 1, "missing A watchdog receipt");
    let stale = matches!(executor.poll(&ticket), Err(Error::StaleTicket));
    phase(started, "drain", || executor_result(executor.drain()))?;
    let closed = executor.is_closed();
    let empty = !executor.has_pending_work();
    ensure!(stale && closed && empty, "A executor not retired/closed");
    drop(executor);
    Ok((
        committed.work.session,
        committed.output.token,
        serde_json::json!({
        "gate_placement":gate_placement,
        "gating_scope":"completion-event retirement is blocked until host release; body may already execute",
        "denial":denial,"watchdogs":watchdogs,"stale_ticket":stale,"closed":closed,"empty":empty,
        "a_extent":address,"a_past":rows,"ledger_after_commit":usage(context)?}),
    ))
}

fn disjoint(a: (u64, usize), b: (u64, usize)) -> Result<()> {
    let end_a =
        a.0.checked_add(u64::try_from(a.1)?)
            .context("A extent overflow")?;
    let end_b =
        b.0.checked_add(u64::try_from(b.1)?)
            .context("B extent overflow")?;
    ensure!(
        a.0 != 0 && b.0 != 0 && a.1 > 0 && b.1 > 0 && (end_a <= b.0 || end_b <= a.0),
        "overlapping A/B extents"
    );
    Ok(())
}

fn confirm(stream: &mut StreamForward<'_, '_, '_>, input: Input<'_>) -> Result<serde_json::Value> {
    let (calibration, calibration_sha256) = read_calibration(&input)?;
    ensure!(
        calibration.process_id != std::process::id(),
        "confirmation must use a separate process"
    );
    let context = stream.context;
    let expected = calibration.geometry;
    ensure!(
        usage(context)? == (expected.cap()?, expected.residual),
        "confirmation needs fresh fixed-cap process"
    );
    let (cold, geometry, cold_peak) = cold_control(stream, &input)?;
    ensure!(
        geometry == expected
            && cold.id == calibration.cold.id
            && cold.logits == calibration.cold.logits,
        "confirmation cold calibration changed"
    );
    compare::states(
        "fresh calibration control",
        &calibration.cold.state,
        &cold.state,
    )?;
    let a = Session::new(context, input.config)?;
    let mut b = Session::new(context, input.config)?;
    disjoint(a.state.extent(), b.state.extent())?;
    let initial = Storage {
        mapped: geometry.initial,
        granularity: geometry.granularity,
    };
    ensure!(
        storage(&a)? == initial
            && storage(&b)? == initial
            && a.cursor.past() == 0
            && b.cursor.past() == 0
            && !a.cursor.is_poisoned()
            && !b.cursor.is_poisoned(),
        "confirmation initial owner mismatch"
    );
    let setup_used = usage(context)?.1;
    ensure!(
        setup_used
            == geometry
                .residual
                .checked_add(
                    geometry
                        .initial
                        .checked_mul(2)
                        .context("initial size overflow")?
                )
                .context("setup overflow")?
            && cold_peak.max(setup_used) == calibration.probe_setup_peak,
        "confirmation setup changed"
    );
    // B/external owners live in this caller; gated_a's executor drains first on errors.
    let work = Work {
        tokens: input.binding.tokens.clone(),
        session: a,
    };
    let (a, selected, pending) = gated_a(stream, work, &mut b, geometry)?;
    ensure!(
        storage(&a)?
            == Storage {
                mapped: geometry.mapped,
                granularity: geometry.granularity
            },
        "A mapped delta changed"
    );
    let a_logits = stream.completed_prefill_logits()?;
    let a_state = snapshot(&a, &input)?;
    ensure!(
        selected == cold.id && a_logits == cold.logits,
        "A differs from cold control"
    );
    compare::states("A cold state", &cold.state, &a_state)?;
    drop(a);
    let after_a_drop = usage(context)?;
    ensure!(
        after_a_drop
            == (
                geometry.cap()?,
                geometry
                    .residual
                    .checked_add(geometry.initial)
                    .context("post-A usage overflow")?
            ),
        "A teardown did not refund owned pages"
    );
    let b_address = b.state.extent();
    b.state
        .ensure_frontier(0, input.binding.tokens.len(), b.cursor.capacity())?;
    ensure!(
        storage(&b)?
            == Storage {
                mapped: geometry.mapped,
                granularity: geometry.granularity
            },
        "B did not map the admitted delta"
    );
    let after_b_growth = usage(context)?;
    ensure!(
        after_b_growth.1
            == geometry
                .residual
                .checked_add(geometry.mapped)
                .context("post-B usage overflow")?,
        "B growth ledger mismatch"
    );
    let b_id = stream.forward(&input.binding.tokens, &mut b, false)?.token;
    let b_logits = stream.completed_prefill_logits()?;
    let b_state = snapshot(&b, &input)?;
    ensure!(
        b_id == cold.id
            && b_logits == cold.logits
            && b.state.extent() == b_address
            && b.cursor.past() == input.binding.tokens.len()
            && !b.cursor.is_poisoned(),
        "B differs from cold input/owner"
    );
    compare::states("B cold state", &cold.state, &b_state)?;
    stream.retire_boundary_readers()?;
    drop(b);
    let final_usage = usage(context)?;
    ensure!(
        final_usage == (geometry.cap()?, geometry.residual),
        "B teardown did not refund pages"
    );
    Ok(
        serde_json::json!({"schema":SCHEMA,"phase":"budget","process_id":std::process::id(),"calibration_process_id":calibration.process_id,"all_passed":true,
        "binding":input.binding,"calibration_sha256":calibration_sha256,"geometry":geometry,
        "cold":cold,"a":{"id":selected,"logits":a_logits,"state":a_state},
        "b":{"id":b_id,"logits":b_logits,"state":b_state,"extent":b_address},"pending":pending,
        "setup_used":setup_used,"after_a_drop":after_a_drop,"after_b_growth":after_b_growth,"final_usage":final_usage,
        "claim":"diagnostic-only-frontier-quota-denial-retirement-and-progress; no baseline qualification, driver-call counter, whole-GPU capacity, fork/restore atomicity, physical reclaim measurement, performance or C3 proof"}),
    )
}

pub(super) fn selected(
    stream: &mut StreamForward<'_, '_, '_>,
    request: &crate::kernels::prefill_boundary_check::LoadRequest<'_>,
) -> Result<Option<serde_json::Value>> {
    let mode = match std::env::var("MESH_SPECIALIZE_BOUNDARY_CONTEXT_STATE") {
        Ok(mode) if matches!(mode.as_str(), "budget-calibrate" | "budget") => mode,
        _ => return Ok(None),
    };
    super::super::pending_forward::ensure_eager(stream)?;
    ensure!(
        stream.max_rows()
            == request
                .case
                .chunk_rows
                .min(request.case.tokens.len())
                .max(5),
        "unexpected probe row capacity"
    );
    ensure!(
        request.config.capacity == request.case.capacity,
        "probe capacity mismatch"
    );
    let tokens = request.case.tokens[..request.case.tokens.len().min(stream.max_rows())].to_vec();
    let binding = Binding {
        artifact_sha256: digest(serde_json::to_vec(request.artifact.identity())?),
        ptx_sha256: digest(request.ptx),
        execution_sha256: digest(serde_json::to_vec(&stream.report())?),
        case_sha256: digest(serde_json::to_vec(request.case)?),
        layout_sha256: digest(serde_json::to_vec(&request.config.state_layout)?),
        capacity: request.case.capacity,
        kv: request.case.kv,
        max_rows: stream.max_rows(),
        tokens,
    };
    let input = Input {
        config: request.config,
        case: request.case,
        sidecars: request.sidecars,
        binding,
    };
    let report = if mode == "budget-calibrate" {
        calibrate(stream, input)?
    } else {
        confirm(stream, input)?
    };
    Ok(Some(report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt() -> Calibration {
        let geometry = Geometry {
            residual: 8,
            initial: 16,
            mapped: 24,
            granularity: 8,
        };
        Calibration {
            schema: SCHEMA.into(),
            phase: "budget-calibrate".into(),
            process_id: 1,
            all_passed: true,
            binding: Binding {
                artifact_sha256: "a".repeat(64),
                ptx_sha256: "b".repeat(64),
                execution_sha256: "c".repeat(64),
                case_sha256: "d".repeat(64),
                layout_sha256: "e".repeat(64),
                capacity: 8,
                kv: Kv::Bf16,
                max_rows: 5,
                tokens: vec![1, 2, 3, 4],
            },
            geometry,
            observed_limit: 128,
            probe_setup_peak: 40,
            confirmation_cap: 48,
            cold: Cold {
                id: 1,
                logits: vec![],
                state: compare::State {
                    past: 4,
                    capacity: 8,
                    poisoned: false,
                    regions: vec![],
                },
            },
            claim: "fixture".into(),
            identity: None,
            _model_source: None,
        }
    }

    #[test]
    fn calibration_admission_binds_geometry_identity_and_strict_fields() {
        let calibration = receipt();
        validate_calibration(&calibration, &calibration.binding).unwrap();
        let mut changed = receipt();
        changed.confirmation_cap -= 1;
        assert!(validate_calibration(&changed, &calibration.binding).is_err());
        changed = receipt();
        changed.probe_setup_peak = 49;
        assert!(validate_calibration(&changed, &calibration.binding).is_err());
        changed = receipt();
        changed.binding.tokens[0] = 9;
        assert!(validate_calibration(&changed, &calibration.binding).is_err());
        changed = receipt();
        changed.all_passed = false;
        assert!(validate_calibration(&changed, &calibration.binding).is_err());
        changed = receipt();
        changed.process_id = 0;
        assert!(validate_calibration(&changed, &calibration.binding).is_err());
        let mut value = serde_json::to_value(&calibration).unwrap();
        value["unexpected"] = serde_json::json!(0);
        assert!(serde_json::from_value::<Calibration>(value).is_err());
        assert!(validate_cold(&calibration.cold, &calibration.binding).is_err());
    }

    #[test]
    fn measured_geometry_requires_growth_alignment_and_checked_cap() {
        let geometry = Geometry {
            residual: 8,
            initial: 16,
            mapped: 24,
            granularity: 8,
        };
        assert_eq!(geometry.delta().unwrap(), 8);
        assert_eq!(geometry.cap().unwrap(), 48);
        for bad in [
            Geometry {
                mapped: 16,
                ..geometry
            },
            Geometry {
                mapped: 8,
                ..geometry
            },
            Geometry {
                granularity: 3,
                ..geometry
            },
            Geometry {
                initial: 0,
                ..geometry
            },
            Geometry {
                residual: 9,
                ..geometry
            },
            Geometry {
                mapped: 25,
                ..geometry
            },
            Geometry {
                residual: usize::MAX - 7,
                ..geometry
            },
        ] {
            assert!(bad.cap().is_err());
        }
    }
}
