use super::*;

pub(super) fn run<'ctx>(
    (stream, base, full): (
        &StreamForward<'_, '_, 'ctx>,
        &Session<'ctx>,
        &mut Session<'ctx>,
    ),
    request: &crate::kernels::stream_verify_check::recovery_request::Request,
    (report, retained_capture): (&mut Report, &mut Option<Capture<'ctx>>),
) -> Result<()> {
    let width = request.width;
    let tokens = &request.tokens;
    state::equal(report, (base, full), "U/base")?;
    let unrecorded = stream.forward_verify(tokens, full)?;
    let full_hidden = state::hidden(stream)?;
    let record = stream.record.as_ref().context("missing record")?;
    let mut recorded = state::Trial::fork(stream, base, (report, None))?;
    let operation = (|| {
        state::equal(report, (base, &recorded.session), "R/base")?;
        record.poison_recovery_payload()?;
        let output = stream.forward_verify_recorded(tokens, &mut recorded.session)?;
        observed(
            output.tokens == unrecorded.tokens && output.past == unrecorded.past,
            "U/R tokens differ",
        )?;
        state::equal(report, (full, &recorded.session), "U/R")?;
        let hidden = state::hidden(stream)?;
        report.compare(
            "U/R/whole_initialized_hidden".to_owned(),
            (&full_hidden, &hidden),
            false,
        )?;
        Ok((
            retention::record_hashes((stream, &recorded.session), (None, width), report)?,
            state::exports(stream, &hidden, width)?,
        ))
    })();
    let outcome = recorded.finish(operation, (report, None));
    drop(recorded);
    let (record_hashes, recorded_exports) = outcome?;
    let mut captured = state::Trial::fork(stream, base, (report, None))?;
    let operation = (|| {
        state::equal(report, (base, &captured.session), "C/base")?;
        record.poison_recovery_payload()?;
        let mut lease = Lease::new(stream, &mut captured.session, width)?;
        let output = lease.forward(tokens);
        let (output, capture) = lease.finish(output)?;
        *retained_capture = Some(capture);
        let capture = retained_capture.as_ref().context("capture owner missing")?;
        let output = output.map_err(|error| {
            retention::failed(
                report,
                error,
                (
                    stream,
                    &captured.session,
                    Some(capture),
                    capture.failure_ordinal(),
                ),
            )
        })?;
        observed(
            output.tokens == unrecorded.tokens && output.past == unrecorded.past,
            "U/C tokens differ",
        )?;
        report.resources = json!({"capture_bytes": capture.buffer.len() + width.poison_bytes(),
            "capture_limit_bytes": 192 * 1024 * 1024, "independent_S0_bytes": 144 * 1024 * 1024,
            "existing_record_bytes": stream.gdn_record_bytes(), "extra_sessions_peak": 2,
            "extra_session_bytes_peak": 2 * base.state.extent().1,
            "host_layer_working_payload_limit_bytes": 64 * 1024 * 1024,
            "first_failure_raw_limit_bytes": 32 * 1024 * 1024});
        if width == crate::kernels::stream_verify_check::recovery_capture_contract::Width::Five {
            report.resources["physical_rows"] = json!(width.rows());
            report.resources["reference_retained_payload_bytes"] = json!(19550208);
            report.resources["decoded_input_payload_bytes"] = json!(3495328);
            report.resources["endpoint_working_payload_estimate_bytes"] = json!(39966208);
            report.resources["measured_peak"] = json!(false);
        }
        state::equal(report, (full, &captured.session), "U/C")?;
        let hidden = state::hidden(stream)?;
        report.compare(
            "U/C/whole_initialized_hidden".to_owned(),
            (&full_hidden, &hidden),
            false,
        )?;
        let exports = state::exports(stream, &hidden, width)?;
        report.compare(
            "R/C/exports".to_owned(),
            (&recorded_exports, &exports),
            false,
        )?;
        let payload =
            retention::record_hashes((stream, &captured.session), (Some(capture), width), report)?;
        report.compare(
            "R/C/defined_record_hashes".to_owned(),
            (
                &serde_json::to_vec(&record_hashes)?,
                &serde_json::to_vec(&payload)?,
            ),
            false,
        )?;
        layers::endpoint((stream, base, &captured.session), capture, report)?;
        rejection(stream, full, report)?;
        fold(
            stream,
            (base, full, &mut captured.session),
            (capture, 1),
            report,
        )?;
        report.compare(
            "fold1/hidden isolation".to_owned(),
            (&full_hidden, &state::hidden(stream)?),
            false,
        )?;
        Ok(())
    })();
    let outcome = captured.finish(operation, (report, retained_capture.as_ref()));
    drop(captured);
    outcome?;
    let capture = retained_capture
        .as_ref()
        .context("capture owner missing after completed trial")?;
    for prefix in 2..=width.rows() {
        let mut regenerated = state::Trial::fork(stream, base, (report, Some(capture)))?;
        let operation = (|| {
            if width == crate::kernels::stream_verify_check::recovery_capture_contract::Width::Five
            {
                state::equal(report, (base, &regenerated.session), "regenerated/base")?;
            }
            record.poison_recovery_payload()?;
            let output = stream.forward_verify_recorded(tokens, &mut regenerated.session)?;
            observed(
                output.tokens == unrecorded.tokens && output.past == unrecorded.past,
                "regenerated tokens differ",
            )?;
            state::equal(report, (full, &regenerated.session), "regenerated endpoint")?;
            report.compare(
                "regenerated hidden".to_owned(),
                (&full_hidden, &state::hidden(stream)?),
                false,
            )?;
            let exports = state::exports(stream, &full_hidden, width)?;
            report.compare(
                "regenerated exports".to_owned(),
                (&recorded_exports, &exports),
                false,
            )?;
            let payload = retention::record_hashes(
                (stream, &regenerated.session),
                (Some(capture), width),
                report,
            )?;
            report.compare(
                "regenerated defined_record_hashes".to_owned(),
                (
                    &serde_json::to_vec(&record_hashes)?,
                    &serde_json::to_vec(&payload)?,
                ),
                false,
            )?;
            fold(
                stream,
                (base, full, &mut regenerated.session),
                (capture, prefix),
                report,
            )?;
            report.compare(
                format!("fold{prefix}/hidden isolation"),
                (&full_hidden, &state::hidden(stream)?),
                false,
            )
        })();
        let outcome = regenerated.finish(operation, (report, Some(capture)));
        drop(regenerated);
        outcome?;
    }
    Ok(())
}
