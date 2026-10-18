use super::{Capture, Report, Session, StreamForward, retention, state};
use crate::kernels::stream_verify_check::{
    recovery_capture_contract::{SIZES, finite},
    recovery_expectations::{self as expected, fbytes, field, hbytes},
    recovery_report::{behavior::failed, hash},
};
use anyhow::{Context as _, Result};
use serde_json::json;

pub(super) fn endpoint(
    (stream, base, session): (&StreamForward<'_, '_, '_>, &Session<'_>, &Session<'_>),
    capture: &Capture<'_>,
    report: &mut Report,
) -> Result<()> {
    for ordinal in 0..48 {
        let result: Result<()> = (|| {
            let width = capture.layout.width;
            let bytes = capture
                .layer(ordinal)
                .with_context(|| format!("layer{ordinal} capture"))?;
            report.captured_layers.push(json!({"physical_layer": capture.layers[ordinal].physical,
            "ordinal": ordinal, "fields": width.names().iter().enumerate().map(|(index, name)| json!({
                "name": name, "bytes": width.sizes()[index], "sha256": hash(field(&capture.layout, &bytes, index))
            })).collect::<Vec<_>>()}));
            let reference = expected::derive(&capture.layout, &bytes)
                .with_context(|| format!("layer{ordinal} independent reference"))?;
            let record = stream
                .record
                .as_ref()
                .context("missing record")?
                .recovery_payload(ordinal, width)?;
            let layer = &capture.layers[ordinal];
            report.compare(
                format!("layer{}/independent_base_S0", layer.physical),
                (
                    &state::read(base, &layer.recurrent_name, 0..SIZES[0])?,
                    field(&capture.layout, &bytes, 0),
                ),
                false,
            )?;
            report.compare(
                format!("layer{}/independent_base_H0", layer.physical),
                (
                    &state::read(base, &layer.history_name, 0..SIZES[1])?,
                    field(&capture.layout, &bytes, 1),
                ),
                false,
            )?;
            for (record_index, captured_index) in [(0, 0), (1, 1), (2, 3), (3, 6)] {
                report.compare(
                    format!("layer{}/record{}", layer.physical, record_index),
                    (
                        field(&capture.layout, &bytes, captured_index),
                        &record[record_index],
                    ),
                    false,
                )?;
            }
            expected::compare_projected(
                report,
                (&capture.layout, &bytes, layer.physical),
                &record[5],
            )?;
            report.compare(
                format!("layer{}/independent_delta", layer.physical),
                (&fbytes(&reference.recurrent.delta), &record[4]),
                false,
            )?;
            for (name, wanted, actual) in [
                (
                    "prefix0",
                    fbytes(&reference.recurrent.states[0]),
                    field(&capture.layout, &bytes, 0).to_vec(),
                ),
                (
                    "history_prefix0",
                    hbytes(&reference.history[0]),
                    field(&capture.layout, &bytes, 1).to_vec(),
                ),
                (
                    "readout_fp32",
                    fbytes(&reference.recurrent.readout),
                    field(&capture.layout, &bytes, 9).to_vec(),
                ),
                (
                    "readout_bf16",
                    hbytes(&reference.recurrent.readout_bf16),
                    field(&capture.layout, &bytes, 8).to_vec(),
                ),
                (
                    "full_final_state",
                    fbytes(&reference.recurrent.states[width.rows()]),
                    state::read(session, &layer.recurrent_name, 0..SIZES[0])?,
                ),
                (
                    "full_final_history",
                    hbytes(&reference.history[width.rows()]),
                    state::read(session, &layer.history_name, 0..SIZES[1])?,
                ),
            ] {
                finite(
                    &actual,
                    if name.contains("history") || name == "readout_bf16" {
                        2
                    } else {
                        4
                    },
                )
                .map_err(failed)?;
                report.compare(
                    format!("layer{}/{name}", layer.physical),
                    (&wanted, &actual),
                    false,
                )?;
            }
            Ok(())
        })();
        result.map_err(|error| {
            retention::failed(report, error, (stream, session, Some(capture), ordinal))
        })?;
    }
    Ok(())
}

pub(super) fn prefix(
    (stream, session): (&StreamForward<'_, '_, '_>, &Session<'_>),
    (capture, prefix): (&Capture<'_>, usize),
    report: &mut Report,
) -> Result<()> {
    for ordinal in 0..48 {
        let result = (|| {
            let bytes = capture.layer(ordinal)?;
            let reference = expected::derive(&capture.layout, &bytes)?;
            let layer = &capture.layers[ordinal];
            let actual_state = state::read(session, &layer.recurrent_name, 0..SIZES[0])?;
            report.compare_finite(
                format!("prefix{prefix}/layer{}/state", layer.physical),
                (&fbytes(&reference.recurrent.states[prefix]), &actual_state),
                4,
            )?;
            let actual_history = state::read(session, &layer.history_name, 0..SIZES[1])?;
            report.compare_finite(
                format!("prefix{prefix}/layer{}/history", layer.physical),
                (&hbytes(&reference.history[prefix]), &actual_history),
                2,
            )
        })();
        result.map_err(|error| {
            retention::failed(report, error, (stream, session, Some(capture), ordinal))
        })?;
    }
    Ok(())
}
