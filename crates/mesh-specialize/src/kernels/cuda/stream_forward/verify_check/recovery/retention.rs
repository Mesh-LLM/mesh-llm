use super::{Capture, Report, Session, StreamForward, state};
use crate::kernels::stream_verify_check::{
    recovery_capture_contract::SIZES,
    recovery_report::{
        failure::{self, Evidence},
        hash,
    },
};
use anyhow::{Context as _, Error, Result};

pub(super) fn failed(
    report: &mut Report,
    primary: Error,
    sources: (
        &StreamForward<'_, '_, '_>,
        &Session<'_>,
        Option<&Capture<'_>>,
        usize,
    ),
) -> Error {
    if report.first_failure.is_some() {
        return primary;
    }
    let (stream, session, capture, ordinal) = sources;
    let mut evidence = Evidence::new(ordinal);
    match capture {
        Some(capture) => evidence.add("capture_layer_with_guards", capture.raw_layer(ordinal)),
        None => evidence.add(
            "capture_layer_with_guards",
            Err(anyhow::anyhow!("capture not yet available")),
        ),
    }
    let physical = ordinal + ordinal / 3;
    evidence.add(
        "actual_state",
        state::read(
            session,
            &format!("layers.{physical:02}.gdn.recurrent"),
            0..SIZES[0],
        ),
    );
    evidence.add(
        "actual_history",
        state::read(
            session,
            &format!("layers.{physical:02}.gdn.history"),
            0..SIZES[1],
        ),
    );
    evidence.add(
        "production_record_with_padding",
        stream
            .record
            .as_ref()
            .context("missing record")
            .and_then(|record| record.raw_recovery_payload(ordinal)),
    );
    failure::retain(report, primary, Ok(evidence.value()))
}

pub(super) fn record_hashes(
    (stream, session): (&StreamForward<'_, '_, '_>, &Session<'_>),
    capture: Option<&Capture<'_>>,
    report: &mut Report,
) -> Result<Vec<[String; 6]>> {
    let record = stream.record.as_ref().context("missing record")?;
    let mut hashes = Vec::with_capacity(48);
    for ordinal in 0..48 {
        match record.recovery_payload(ordinal) {
            Ok(payload) => hashes.push(payload.map(|bytes| hash(&bytes))),
            Err(error) => {
                return Err(failed(
                    report,
                    error.context(format!("layer{ordinal} record payload")),
                    (stream, session, capture, ordinal),
                ));
            }
        }
    }
    Ok(hashes)
}
