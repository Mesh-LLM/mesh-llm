use super::super::{
    StreamForward,
    gdn_record::recovery_capture::{Capture, Lease},
};
use crate::kernels::{
    cuda::resident_model::Session,
    stream_verify_check::{
        recovery_lease::drained,
        recovery_report::{self, Report, behavior::observed},
    },
};
use anyhow::{Context as _, Result};
use serde_json::{Value, json};

mod admission;
mod layers;
mod retention;
mod state;
mod trajectory;

pub(super) fn attach<'ctx>(
    summary: &mut Value,
    stream: &StreamForward<'_, '_, 'ctx>,
    base: &Session<'ctx>,
) {
    let mut report = Report::default();
    let result = (|| {
        use crate::kernels::stream_verify_check::recovery_request;
        report = Report::for_width(recovery_request::physical_width(summary)?);
        let request = recovery_request::admit(summary)?;
        admission::admit(stream, base, request.width)?;
        let base_digest = state::digest(base)?;
        let mut full = state::Trial::fork(stream, base, (&mut report, None))?;
        let mut capture = None;
        let operation = trajectory::run(
            (stream, base, &mut full.session),
            &request,
            (&mut report, &mut capture),
        );
        let outcome = full.finish(operation, (&mut report, capture.as_ref()));
        let completion = super::super::gdn_record::recovery_capture::drain(stream);
        let isolated = (|| {
            observed(
                state::digest(base)? == base_digest
                    && base.cursor.past() == 106
                    && !base.cursor.is_poisoned(),
                "immutable base changed",
            )
        })();
        let outcome = drained(outcome, (completion, isolated));
        outcome.map_err(|primary| {
            retention::failed(
                &mut report,
                primary,
                (stream, &full.session, capture.as_ref(), 0),
            )
        })
    })();
    report.finish(result);
    recovery_report::attach(summary, &report);
}

fn fold(
    stream: &StreamForward<'_, '_, '_>,
    sessions: (&Session<'_>, &Session<'_>, &mut Session<'_>),
    capture: (&Capture<'_>, usize),
    report: &mut Report,
) -> Result<()> {
    let (base, full, candidate) = sessions;
    let (capture, prefix) = capture;
    let payload_before = retention::record_hashes(
        (stream, candidate),
        (Some(capture), capture.layout.width),
        report,
    )?;
    stream.fold_gdn(candidate, prefix)?;
    observed(
        stream.recorded.get().is_none(),
        "fold did not consume record",
    )?;
    let payload_after = retention::record_hashes(
        (stream, candidate),
        (Some(capture), capture.layout.width),
        report,
    )?;
    report.compare(
        format!("fold{prefix}/defined_record_hashes"),
        (
            &serde_json::to_vec(&payload_before)?,
            &serde_json::to_vec(&payload_after)?,
        ),
        false,
    )?;
    layers::prefix((stream, candidate), (capture, prefix), report)?;
    state::kv_retention(
        report,
        (base, full, candidate),
        (prefix, capture.layout.width),
    )?;
    rejection(stream, candidate, report)
}

fn rejection(
    stream: &StreamForward<'_, '_, '_>,
    session: &mut Session<'_>,
    report: &mut Report,
) -> Result<()> {
    let before = state::digest(session)?;
    let marker = stream.recorded.get();
    let cursor = (session.cursor.past(), session.cursor.is_poisoned());
    observed(
        stream.fold_gdn(session, 1).is_err(),
        "wrong-session/stale fold was accepted",
    )?;
    observed(
        before == state::digest(session)?
            && marker == stream.recorded.get()
            && cursor == (session.cursor.past(), session.cursor.is_poisoned()),
        "rejected fold mutated state",
    )?;
    report.compare(
        "fold rejection immutable state".to_owned(),
        (
            &serde_json::to_vec(&before)?,
            &serde_json::to_vec(&state::digest(session)?)?,
        ),
        false,
    )
}
