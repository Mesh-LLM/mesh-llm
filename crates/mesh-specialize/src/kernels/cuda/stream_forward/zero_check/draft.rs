//! Native draft KV-only prefill, final-row forward, and one-token decode.
use super::{Harness, bytes, compare_state};
use crate::{
    engine::session::Cursor,
    kernels::{
        DecoderConfig,
        cuda::{
            driver::{Buffer, Context},
            resident_mtp::Session,
        },
        mtp_q8_prefill_schedule::Choices,
        session_zero::Mode,
    },
};
use anyhow::Result;
use serde_json::{Value, json};

pub(super) struct Pair<'ctx> {
    control: Session<'ctx>,
    candidate: Session<'ctx>,
    capacity: usize,
}

impl<'ctx> Pair<'ctx> {
    pub(super) fn new(context: &'ctx Context, config: &DecoderConfig, poison: u8) -> Result<Self> {
        let mut pair = Self {
            control: Session::new(context, config)?,
            candidate: Session::new(context, config)?,
            capacity: config.capacity,
        };
        pair.control
            .state
            .poison_and_initialize(poison, Mode::Host)?;
        pair.candidate
            .state
            .poison_and_initialize(poison, Mode::Selective)?;
        Ok(pair)
    }

    pub(super) fn reset(&mut self, poison: u8) -> Result<()> {
        self.control
            .state
            .poison_and_initialize(poison, Mode::Host)?;
        self.candidate.state.reset_mtp_request()?;
        self.control.cursor = Cursor::new(self.capacity)?;
        crate::kernels::mtp_session_reuse::reset_cursor(&mut self.candidate.cursor)
    }

    pub(super) fn step(
        &mut self,
        h: &Harness<'_, '_, '_, 'ctx>,
        tokens: &[u32],
        next: u32,
        hidden: &Buffer<'_>,
        prefill: bool,
    ) -> Result<Value> {
        let normalized = h
            .draft
            .target_hidden_wide(h.context, h.module, hidden, tokens.len())?;
        let mut shifted = tokens[1..].to_vec();
        shifted.push(next);
        let prefix = if prefill { tokens.len() - 1 } else { 0 };
        let row_bytes = h.config.hidden * 2;
        if prefix != 0 {
            let input = Buffer::new(h.context, prefix * row_bytes)?;
            input.copy_from_at(0, &normalized, 0, input.len())?;
            h.draft.forward_kv_wide(
                h.context,
                h.module,
                &shifted[..prefix],
                &input,
                &mut self.control,
                Choices::WINDOW,
            )?;
            h.draft.forward_kv_wide(
                h.context,
                h.module,
                &shifted[..prefix],
                &input,
                &mut self.candidate,
                Choices::WINDOW,
            )?;
        }
        let input = Buffer::new(h.context, row_bytes)?;
        input.copy_from_at(0, &normalized, prefix * row_bytes, row_bytes)?;
        let reference = h.draft.forward(
            h.context,
            h.module,
            &shifted[prefix..],
            &input,
            &mut self.control,
        )?;
        let actual = h.draft.forward(
            h.context,
            h.module,
            &shifted[prefix..],
            &input,
            &mut self.candidate,
        )?;
        let hidden_equal = bytes(&reference.hidden)? == bytes(&actual.hidden)?;
        let logits_equal = reference.logits == actual.logits && !reference.logits.is_empty();
        let state = compare_state(
            &self.control.state,
            &self.candidate.state,
            reference.past,
            self.capacity,
        )?;
        Ok(
            json!({"passed": hidden_equal && logits_equal && state["passed"] == true
            && reference.token == actual.token && reference.past == actual.past,
            "hidden_equal": hidden_equal, "logits_equal": logits_equal,
            "control_token": reference.token, "candidate_token": actual.token,
            "control_past": reference.past, "candidate_past": actual.past,
            "kv_only_rows": prefix, "state": state}),
        )
    }
}
