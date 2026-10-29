//! Alternating real session owners on the same decode and verify graph slots.
use super::Engines;
use crate::kernels::{
    cuda::{resident_model::Session, stream_forward::prefill_boundary_check::capture},
    prefill_boundary_check::{BoundaryCheckRequest, compare},
};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};

impl Engines<'_, '_, '_, '_, '_> {
    pub(in crate::kernels::cuda) fn boundary_interleaving(
        &self,
        case: &BoundaryCheckRequest,
        sidecars: &std::path::Path,
    ) -> Result<Value> {
        let prefilled = self.prefill(&case.tokens[..case.tokens.len().min(9)], None)?;
        let snapshot = |session: &Session<'_>| {
            capture::snapshot(
                sidecars,
                &session.state,
                session.cursor.past(),
                session.cursor.capacity(),
                session.cursor.is_poisoned(),
                case.kv,
            )
        };
        // Each control completes with no foreign session between its forwards.
        let mut expected = [Vec::new(), Vec::new()];
        for (owner, records) in expected.iter_mut().enumerate() {
            let mut session = prefilled.target.fork(self.context)?;
            for rows in [1, 2, 3, 4, 5, 1] {
                for turn in [owner, owner + 2] {
                    let tokens = vec![u32::try_from(owner + turn + 1)?; rows];
                    let output = self.interleaved_step(&tokens, &mut session)?;
                    records.push((output, snapshot(&session)?));
                }
            }
            self.stream.retire_boundary_readers()?;
        }
        let mut alternating = [prefilled.target.fork(self.context)?, prefilled.target];
        let mut indices = [0, 0];
        let mut observations = Vec::new();
        // Every width executes A,B,A,B, rebinding each real graph slot repeatedly.
        for rows in [1, 2, 3, 4, 5, 1] {
            for turn in 0..4 {
                let owner = turn % 2;
                let tokens = vec![u32::try_from(owner + turn + 1)?; rows];
                let actual = self.interleaved_step(&tokens, &mut alternating[owner])?;
                let (output, state) = &expected[owner][indices[owner]];
                ensure!(*output == actual, "interleaved hidden/logit/ID mismatch");
                compare::states("interleaved step", state, &snapshot(&alternating[owner])?)?;
                indices[owner] += 1;
                observations.push(json!({"rows":rows,"owner":owner,
                    "past":alternating[owner].cursor.past(),"tokens":tokens}));
            }
        }
        let mut states = Vec::new();
        for owner in 0..2 {
            let control = &expected[owner].last().context("missing control step")?.1;
            let actual = snapshot(&alternating[owner])?;
            compare::states("interleaved owner", control, &actual)?;
            states.push(json!({"owner":owner,"control":control,"actual":actual}));
        }
        self.stream.drain()?;
        self.context.synchronize()?;
        let graphs = self.stream.report();
        self.stream.retire_boundary_readers()?;
        Ok(
            json!({"all_passed":true,"observations":observations,"states":states,
            "decode_graph":graphs["decode_graph"],"verify_graph":graphs["verify_graph"],
            "scope":"same-schedule session isolation; not ordinary/MTP arithmetic identity"}),
        )
    }

    fn interleaved_step(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<(Vec<u32>, Vec<u8>, Vec<u16>)> {
        let (ids, logits) = if tokens.len() == 1 {
            let output = self.stream.forward(tokens, session, true)?;
            (
                vec![output.token],
                output.logits.context("interleaved logits missing")?,
            )
        } else {
            let output = self.stream.forward_verify(tokens, session)?;
            ensure!(
                self.stream.kernels.head_batched(),
                "interleaving requires batched head"
            );
            let count = tokens.len() * self.config.vocabulary;
            let offset = usize::try_from(
                self.stream
                    .slots
                    .head
                    .values
                    .checked_sub(self.stream.arena.pointer())
                    .context("head before arena")?,
            )?;
            let mut bytes = vec![0; count * 2];
            self.stream.arena.download_at(offset, &mut bytes)?;
            (
                output.tokens,
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect(),
            )
        };
        Ok((ids, self.stream.read_hidden(0, tokens.len())?, logits))
    }
}
