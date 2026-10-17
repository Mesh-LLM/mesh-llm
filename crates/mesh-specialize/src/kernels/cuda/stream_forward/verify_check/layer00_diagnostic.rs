use super::super::{
    StreamForward, complete, layers,
    ops::Enqueue,
    weights::{Block, GdnWeights},
};
use super::layer00_comparison::{Encoding, compare, digest, history_mapping, words};
use crate::kernels::cuda::{driver::graph::ActiveStream, resident_model::Session};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};

mod admission;
mod normalization_capture;
mod normalization_values;
mod operands;
mod report;
mod same_capture;
mod same_fixture;
mod same_launch;
mod same_retention;
mod same_scratch;
mod selected_path;
mod suffix_capture;
use operands::Endpoint as Capture;

impl Capture {
    fn state(session: &Session<'_>, weights: &GdnWeights) -> Result<Self> {
        let read = |name: &str| -> Result<Vec<u8>> {
            let region = session.state.layout().region(name)?;
            let mut bytes = vec![0; usize::try_from(region.length)?];
            session.state.read_region(name, &mut bytes)?;
            Ok(bytes)
        };
        Ok(Self {
            hidden: Vec::new(),
            history: read(&weights.history)?,
            recurrent: read(&weights.recurrent)?,
            past: session.cursor.past(),
            poisoned: session.cursor.is_poisoned(),
        })
    }

    fn report(&self, tokens: &[u32]) -> Result<Value> {
        Ok(json!({"tokens": tokens, "cursor_past": self.past,
            "cursor_poisoned": self.poisoned, "carried_hidden": digest(&self.hidden),
            "history_bf16_bits": words(&self.history)?, "recurrent": digest(&self.recurrent)}))
    }
}

fn weights<'a>(stream: &'a StreamForward<'_, '_, '_>) -> Result<&'a GdnWeights> {
    match &stream
        .bound
        .layers
        .first()
        .context("missing layer00")?
        .block
    {
        Block::Gdn(weights) => Ok(weights),
        Block::Attention(_) => anyhow::bail!("layer00 is not GDN"),
    }
}

pub(super) fn run(
    stream: &StreamForward<'_, '_, '_>,
    base: &Session<'_>,
    (tokens, wrong): ([u32; 2], &[u32]),
) -> Result<Value> {
    stream
        .stream
        .synchronize()
        .context("drain before layer00 diagnostic")?;
    let weights = weights(stream)?;
    let baseline = Capture::state(base, weights)?;
    ensure!(
        baseline.history.len() == stream.shapes.gdn_qkv() * 6
            && baseline.recurrent.len()
                == stream.shapes.gdn_value_heads
                    * stream.shapes.gdn_head_width
                    * stream.shapes.gdn_head_width
                    * 4,
        "layer00 persistent region shapes differ from bound GDN dimensions"
    );
    let mut sequential = base.fork(stream.context)?;
    let mut batched = base.fork(stream.context)?;
    let mut recorded = base.fork(stream.context)?;
    stream.context.synchronize()?;
    let initial: Vec<_> = [&sequential, &batched, &recorded]
        .into_iter()
        .map(|session| Capture::state(session, weights))
        .collect::<Result<_>>()?;
    ensure!(
        initial.iter().all(|state| state == &baseline),
        "layer00 forks differ from base"
    );
    let one = observe(stream, &mut sequential, (&tokens[..1], false))?;
    let two_sequential = observe(stream, &mut sequential, (&tokens[1..], false))?;
    let two = observe(stream, &mut batched, (&tokens, false))?;
    let two_recorded = observe(stream, &mut recorded, (&tokens, true))?;
    let captures = [&one, &two_sequential, &two, &two_recorded];
    let mut result = report::build_report(stream, weights, &baseline, captures, tokens)?;
    result["recurrence_operands"] =
        super::layer00_comparison::outcome(report::paused(stream, base, (tokens, wrong), captures));
    result["normalization_observation"] = super::layer00_comparison::outcome(
        normalization_capture::run(stream, base, tokens, captures),
    );
    Ok(result)
}

fn capture(
    stream: &StreamForward<'_, '_, '_>,
    session: &Session<'_>,
    rows: usize,
) -> Result<Capture> {
    let mut capture = Capture::state(session, weights(stream)?)?;
    capture.hidden.resize(rows * stream.shapes.hidden * 2, 0);
    stream
        .arena
        .download_at(stream.slots.hidden_offset, &mut capture.hidden)?;
    Ok(capture)
}

fn observe(
    stream: &StreamForward<'_, '_, '_>,
    session: &mut Session<'_>,
    input: (&[u32], bool),
) -> Result<Capture> {
    let (tokens, recording) = input;
    ensure!(
        (1..=2).contains(&tokens.len()) && tokens.len() <= stream.max_rows,
        "layer00 diagnostic rows exceed arena capacity"
    );
    ensure!(
        session.state.belongs_to(stream.context),
        "layer00 session context mismatch"
    );
    let token_bytes: Vec<_> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let active = stream.stream.enter()?;
    let enqueued = enqueue(stream, &active, session, (&token_bytes, recording));
    let synchronized = active.synchronize();
    drop(active);
    complete(enqueued, synchronized)?;
    capture(stream, session, tokens.len())
}

fn enqueue<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    active: &ActiveStream<'_, 'ctx>,
    session: &Session<'_>,
    input: (&[u8], bool),
) -> Result<()> {
    let (tokens, recording) = input;
    // SAFETY: Token extent is bounded by max_rows, and bytes and arena outlive the unconditional drain.
    unsafe { active.copy_from_host(stream.slots.tokens, tokens)? };
    // SAFETY: Bound weights, planned slots, state and workspaces outlive complete on errors too.
    let mut enqueue = unsafe { Enqueue::new(active, &stream.kernels) };
    enqueue.tma = stream.swiglu_tma.as_ref();
    enqueue.fp8_tma = stream.fp8_tma.as_ref();
    enqueue.fp8_swiglu_tma = stream.fp8_swiglu_tma.as_ref();
    if recording {
        enqueue.record = Some((
            stream
                .record
                .as_ref()
                .context("missing existing GDN record")?,
            0,
        ));
    }
    let rows = tokens.len() / 4;
    layers::entry(&enqueue, &stream.bound, &stream.slots, &stream.shapes, rows)?;
    layers::gdn(
        &enqueue,
        weights(stream)?,
        &stream.slots,
        &stream.shapes,
        &session.state,
        rows,
        stream.paired_ab.as_ref(),
    )
}

fn observe_paused(
    stream: &StreamForward<'_, '_, '_>,
    session: &mut Session<'_>,
    input: (&[u32], bool, Option<&mut Option<same_fixture::Fixture>>),
) -> Result<(Capture, operands::Operands)> {
    let (tokens, recording, fixture) = input;
    let rows = tokens.len();
    admission::admit(stream, session, rows)?;
    let token_bytes: Vec<_> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let active = stream.stream.enter()?;
    // SAFETY: Admission checks row/context/extents; token storage stays live through both drains.
    let upload = unsafe { active.copy_from_host(stream.slots.tokens, &token_bytes) };
    // SAFETY: The stream borrows all arena/weights/state/record/workspace owners through both drains.
    let mut enqueue = unsafe { Enqueue::new(&active, &stream.kernels) };
    enqueue.tma = stream.swiglu_tma.as_ref();
    enqueue.fp8_tma = stream.fp8_tma.as_ref();
    enqueue.fp8_swiglu_tma = stream.fp8_swiglu_tma.as_ref();
    let prepared = (|| {
        upload?;
        if recording {
            enqueue.record = Some((stream.record.as_ref().context("missing GDN record")?, 0));
        }
        layers::entry(&enqueue, &stream.bound, &stream.slots, &stream.shapes, rows)?;
        selected_path::prepare(&enqueue, stream, session, rows)
    })();
    let drained = active.synchronize();
    complete(prepared, drained)?;
    // Synchronous readback is forbidden while an ActiveStream guard is installed.
    drop(active);
    let operands = operands::read(stream, rows)?;
    if let Some(destination) = fixture {
        *destination = Some(same_capture::read(stream, session)?);
    }
    let active = stream.stream.enter()?;
    // SAFETY: All owners remain borrowed and live through the unconditional continuation drain.
    let mut enqueue = unsafe { Enqueue::new(&active, &stream.kernels) };
    enqueue.tma = stream.swiglu_tma.as_ref();
    enqueue.fp8_tma = stream.fp8_tma.as_ref();
    enqueue.fp8_swiglu_tma = stream.fp8_swiglu_tma.as_ref();
    if recording {
        enqueue.record = Some((stream.record.as_ref().context("missing GDN record")?, 0));
    }
    let continued = selected_path::continuation(&enqueue, stream, session, rows);
    let drained = active.synchronize();
    drop(active);
    complete(continued, drained)?;
    Ok((capture(stream, session, rows)?, operands))
}
