use super::super::{
    StreamForward, complete, layers,
    ops::Enqueue,
    weights::{Block, GdnWeights},
};
use super::layer00_comparison::{Encoding, compare, digest, history_mapping, words};
use crate::kernels::cuda::{driver::graph::ActiveStream, resident_model::Session};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};

struct Capture {
    hidden: Vec<u8>,
    history: Vec<u8>,
    recurrent: Vec<u8>,
    past: usize,
    poisoned: bool,
}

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

pub(super) fn run(
    stream: &StreamForward<'_, '_, '_>,
    base: &Session<'_>,
    tokens: [u32; 2],
) -> Result<Value> {
    stream
        .stream
        .synchronize()
        .context("drain before layer00 diagnostic")?;
    let weights = match &stream
        .bound
        .layers
        .first()
        .context("missing layer00")?
        .block
    {
        Block::Gdn(weights) => weights,
        Block::Attention(_) => anyhow::bail!("layer00 is not GDN"),
    };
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
        initial.iter().all(|state| state.history == baseline.history
            && state.recurrent == baseline.recurrent
            && state.past == baseline.past
            && state.poisoned == baseline.poisoned),
        "layer00 forks differ from base"
    );
    let one = observe(stream, &mut sequential, (&tokens[..1], false))?;
    let two_sequential = observe(stream, &mut sequential, (&tokens[1..], false))?;
    let two = observe(stream, &mut batched, (&tokens, false))?;
    let two_recorded = observe(stream, &mut recorded, (&tokens, true))?;
    build_report(
        stream,
        weights,
        &baseline,
        [&one, &two_sequential, &two, &two_recorded],
        tokens,
    )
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
    let weights = match &stream.bound.layers[0].block {
        Block::Gdn(weights) => weights,
        Block::Attention(_) => anyhow::bail!("layer00 is not GDN"),
    };
    let mut capture = Capture::state(session, weights)?;
    capture
        .hidden
        .resize(tokens.len() * stream.shapes.hidden * 2, 0);
    stream
        .arena
        .download_at(stream.slots.hidden_offset, &mut capture.hidden)?;
    Ok(capture)
}

fn enqueue<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    active: &ActiveStream<'_, 'ctx>,
    session: &Session<'_>,
    input: (&[u8], bool),
) -> Result<()> {
    let (tokens, recording) = input;
    // SAFETY: The token extent is checked against max_rows before entry; this owned
    // arena and token_bytes remain alive through the unconditional stream drain.
    unsafe { active.copy_from_host(stream.slots.tokens, tokens)? };
    // SAFETY: These are the same bound weights, planned slots, persistent state,
    // and workspaces as enqueue_body. All owners outlive complete, on errors too.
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
    match &stream.bound.layers[0].block {
        Block::Gdn(weights) => layers::gdn(
            &enqueue,
            weights,
            &stream.slots,
            &stream.shapes,
            &session.state,
            rows,
            stream.paired_ab.as_ref(),
        ),
        Block::Attention(_) => anyhow::bail!("layer00 is not GDN"),
    }
}

fn persistent(left: &Capture, right: &Capture) -> Result<Value> {
    Ok(
        json!({"history": compare(&left.history, &right.history, Encoding::Bf16)?,
        "recurrent": compare(&left.recurrent, &right.recurrent, Encoding::Fp32)?}),
    )
}

fn build_report(
    stream: &StreamForward<'_, '_, '_>,
    weights: &GdnWeights,
    base: &Capture,
    captures: [&Capture; 4],
    tokens: [u32; 2],
) -> Result<Value> {
    let [one, sequential, two, recorded] = captures;
    let shapes = &stream.shapes;
    let row_bytes = shapes.hidden * 2;
    let cursor_unchanged = captures
        .iter()
        .all(|capture| capture.past == base.past && capture.poisoned == base.poisoned);
    let neutral = persistent(two, recorded)?;
    let input_neutral = compare(&two.hidden, &recorded.hidden, Encoding::Bf16)?;
    let recording_neutral = neutral["history"]["equal_bits"] == true
        && neutral["recurrent"]["equal_bits"] == true
        && input_neutral["equal_bits"] == true;
    let prefill = stream.kernels.gdn_prefill_schedule.select(2);
    let live_ninfer = !prefill.is_chunked()
        && !prefill.is_ninfer()
        && stream
            .kernels
            .gdn_decode_schedule
            .uses_ninfer(2, shapes.gdn_head_width);
    Ok(json!({
        "scope": "isolated entry and layer00 GDN only; stop before MLP",
        "execution": "eager isolated calls even when original strict cases use graphs",
        "initial_states_equal_base": true, "cursors_unchanged": cursor_unchanged,
        "required_neutrality_checks": {"recording_persistent_state": neutral,
            "recording_input_both_rows": input_neutral,
            "passed": recording_neutral && cursor_unchanged},
        "observations_are_not_recovery_criteria": true,
        "base": base.report(&[])?, "A_one_step": one.report(&tokens[..1])?,
        "A2_sequential_two_steps": sequential.report(&tokens[1..])?,
        "B_two_steps": two.report(&tokens)?, "R_recorded_two_steps": recorded.report(&tokens)?,
        "shapes": {"carried_hidden_A": [1, shapes.hidden], "carried_hidden_B_R": [2, shapes.hidden],
            "history": [3, shapes.gdn_qkv()], "recurrent": [shapes.gdn_value_heads,
                shapes.gdn_head_width, shapes.gdn_head_width]},
        "regions": {"history": weights.history, "recurrent": weights.recurrent},
        "schedules": {"stream": stream.report(), "verify_fusion_selected": super::super::gdn_fusion_schedule::verify_rows(2)?,
            "record_mode_M2": format!("{:?}", stream.record.as_ref().context("missing GDN record")?.mode(live_ninfer)),
            "position": "none", "record_ordinal_R": 0},
        "observations": {
            "input_A_B_row0": compare(&one.hidden, &two.hidden[..row_bytes], Encoding::Bf16)?,
            "input_A_R_row0": compare(&one.hidden, &recorded.hidden[..row_bytes], Encoding::Bf16)?,
            "input_B_R_both_rows": compare(&two.hidden, &recorded.hidden, Encoding::Bf16)?,
            "A2_B_same_two_tokens": persistent(sequential, two)?,
            "A2_R_same_two_tokens": persistent(sequential, recorded)?,
            "A_B_ONE_vs_TWO_recurrent_steps": compare(&one.recurrent, &two.recurrent, Encoding::Fp32)?,
            "A_R_ONE_vs_TWO_recurrent_steps": compare(&one.recurrent, &recorded.recurrent, Encoding::Fp32)?,
            "history_B": history_mapping([&base.history, &one.history, &two.history], shapes.gdn_qkv())?,
            "history_R": history_mapping([&base.history, &one.history, &recorded.history], shapes.gdn_qkv())?,
        },
        "full_recorded_marker_created": false, "disposable_cursors_advanced": false,
        "intermediate_arena_readback": false, "timing_claim": false,
        "sanitizer_claim": false, "native_mtp_admitted": false,
    }))
}
