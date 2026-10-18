use super::{Report, StreamForward};
use crate::kernels::cuda::resident_model::Session;
use crate::kernels::stream_verify_check::{
    recovery_capture_contract::Width,
    recovery_lease::Completion,
    recovery_report::{behavior::observed, hash},
};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

pub(super) struct Trial<'a, 'm, 'w, 'ctx> {
    stream: &'a StreamForward<'m, 'w, 'ctx>,
    pub(super) session: Session<'ctx>,
    completion: Completion,
}

impl<'a, 'm, 'w, 'ctx> Trial<'a, 'm, 'w, 'ctx> {
    pub(super) fn fork(
        stream: &'a StreamForward<'m, 'w, 'ctx>,
        base: &Session<'ctx>,
        (report, capture): (&mut Report, Option<&super::Capture<'ctx>>),
    ) -> Result<Self> {
        stream.drain()?;
        let session = base.fork(stream.context)?;
        let mut trial = Self {
            stream,
            session,
            completion: Completion::default(),
        };
        if let Err(error) = stream.context.synchronize() {
            return trial.finish(Err(error), (report, capture));
        }
        Ok(trial)
    }

    pub(super) fn finish<T>(
        &mut self,
        operation: Result<T>,
        (report, capture): (&mut Report, Option<&super::Capture<'ctx>>),
    ) -> Result<T> {
        let sources = super::retention::TrialSources {
            stream: self.stream,
            session: &self.session,
            capture,
        };
        crate::kernels::stream_verify_check::recovery_report::failure::finalization::finish_trial(
            &mut self.completion,
            operation,
            (report, &sources),
        )
    }
}

impl Drop for Trial<'_, '_, '_, '_> {
    fn drop(&mut self) {
        if self.completion.closed {
            return;
        }
        if let Err(error) = super::super::super::gdn_record::recovery_capture::drain(self.stream) {
            tracing::error!(%error, "recovery trial cleanup drain failed");
        }
    }
}

pub(super) fn read(
    session: &Session<'_>,
    name: &str,
    range: std::ops::Range<usize>,
) -> Result<Vec<u8>> {
    let mut bytes = vec![0; range.end - range.start];
    session
        .state
        .read_region_at(name, range.start, &mut bytes)?;
    Ok(bytes)
}

pub(super) fn digest(session: &Session<'_>) -> Result<BTreeMap<String, String>> {
    session
        .state
        .layout()
        .regions
        .iter()
        .map(|region| {
            Ok((
                region.name.clone(),
                hash(&read(
                    session,
                    &region.name,
                    0..usize::try_from(region.length)?,
                )?),
            ))
        })
        .collect()
}

pub(super) fn equal(
    report: &mut Report,
    pair: (&Session<'_>, &Session<'_>),
    label: &str,
) -> Result<()> {
    let (left, right) = pair;
    ensure!(
        left.state.layout() == right.state.layout(),
        "{label}: layouts differ"
    );
    observed(
        left.cursor.past() == right.cursor.past()
            && left.cursor.capacity() == right.cursor.capacity()
            && left.cursor.is_poisoned() == right.cursor.is_poisoned()
            && !left.cursor.is_poisoned(),
        &format!("{label}: cursor/poison mismatch"),
    )?;
    for region in &left.state.layout().regions {
        let length = usize::try_from(region.length)?;
        report.compare(
            format!("{label}/{}", region.name),
            (
                &read(left, &region.name, 0..length)?,
                &read(right, &region.name, 0..length)?,
            ),
            false,
        )?;
    }
    Ok(())
}

pub(super) fn hidden(stream: &StreamForward<'_, '_, '_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; stream.max_rows * stream.shapes.hidden * 2];
    stream
        .arena
        .download_at(stream.slots.hidden_offset, &mut bytes)?;
    Ok(bytes)
}

pub(super) fn exports(
    stream: &StreamForward<'_, '_, '_>,
    hidden: &[u8],
    width: Width,
) -> Result<Vec<u8>> {
    let mut combined = Vec::new();
    for rows in 1..=width.rows() {
        let buffer = stream
            .verify_hidden(rows)
            .map_err(crate::kernels::stream_verify_check::recovery_report::behavior::failed)?;
        let mut bytes = vec![0; buffer.len()];
        buffer.download(&mut bytes)?;
        observed(
            bytes == hidden[..rows * 10240],
            "recorded hidden export mismatch",
        )?;
        combined.extend_from_slice(&bytes);
    }
    Ok(combined)
}

pub(super) fn kv_retention(
    report: &mut Report,
    sessions: (&Session<'_>, &Session<'_>, &Session<'_>),
    (prefix, width): (usize, Width),
) -> Result<()> {
    let (base, full, folded) = sessions;
    observed(
        folded.cursor.past() == 106 + prefix && !folded.cursor.is_poisoned(),
        "fold cursor/poison mismatch",
    )?;
    for physical in (3..64).step_by(4) {
        for suffix in ["k", "v"] {
            let name = format!("layers.{physical:02}.attention.{suffix}");
            let before = read(base, &name, 0..106 * 2048)?;
            let preserved = read(folded, &name, 0..106 * 2048)?;
            report.compare(
                format!("prefix{prefix}/{name}/base"),
                (&before, &preserved),
                false,
            )?;
            let endpoint = read(full, &name, 0..width.capacity() * 2048)?;
            let actual = read(folded, &name, 0..width.capacity() * 2048)?;
            let split = (106 + prefix) * 2048;
            report.compare(
                format!("prefix{prefix}/{name}/committed"),
                (&endpoint[..split], &actual[..split]),
                false,
            )?;
            if split < actual.len() {
                report.compare(
                    format!("prefix{prefix}/{name}/uncommitted"),
                    (&endpoint[split..], &actual[split..]),
                    false,
                )?;
            }
        }
    }
    Ok(())
}
