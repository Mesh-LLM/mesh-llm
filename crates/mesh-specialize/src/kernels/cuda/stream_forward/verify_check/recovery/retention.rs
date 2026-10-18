use super::{Capture, Report, Session, StreamForward, state};
use crate::kernels::stream_verify_check::{
    recovery_capture_contract::{SIZES, Width},
    recovery_report::{
        failure::{self, Evidence},
        hash,
    },
};
use anyhow::{Context as _, Error, Result};

pub(super) struct TrialSources<'a, 'm, 'w, 'ctx> {
    pub(super) stream: &'a StreamForward<'m, 'w, 'ctx>,
    pub(super) session: &'a Session<'ctx>,
    pub(super) capture: Option<&'a Capture<'ctx>>,
}

impl failure::finalization::TrialReadback for TrialSources<'_, '_, '_, '_> {
    fn drain(&self) -> Result<()> {
        super::super::super::gdn_record::recovery_capture::drain(self.stream)
    }

    fn raw_evidence(&self) -> Result<serde_json::Value> {
        let ordinal = self.capture.map_or(0, Capture::failure_ordinal);
        let mut evidence = raw((self.stream, self.session, self.capture, ordinal));
        evidence["trial_session_extent"] = serde_json::json!(self.session.state.extent());
        evidence["production_record_marker"] =
            self.stream
                .recorded
                .get()
                .map_or(serde_json::Value::Null, |marker| {
                    serde_json::json!({
                        "state": marker.state, "rows": marker.rows, "base_past": marker.base_past
                    })
                });
        evidence["capture_session_extent"] =
            self.capture.map_or(serde_json::Value::Null, |capture| {
                let owner = capture.layers[ordinal].session;
                serde_json::json!([owner.start, owner.bytes])
            });
        Ok(evidence)
    }
}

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
    failure::retain(report, primary, Ok(raw(sources)))
}

fn raw(
    (stream, session, capture, ordinal): (
        &StreamForward<'_, '_, '_>,
        &Session<'_>,
        Option<&Capture<'_>>,
        usize,
    ),
) -> serde_json::Value {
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
    evidence.value()
}

pub(super) fn record_hashes(
    (stream, session): (&StreamForward<'_, '_, '_>, &Session<'_>),
    (capture, width): (Option<&Capture<'_>>, Width),
    report: &mut Report,
) -> Result<Vec<[String; 6]>> {
    let record = stream.record.as_ref().context("missing record")?;
    let mut hashes = Vec::with_capacity(48);
    for ordinal in 0..48 {
        match record.recovery_payload(ordinal, width) {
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
