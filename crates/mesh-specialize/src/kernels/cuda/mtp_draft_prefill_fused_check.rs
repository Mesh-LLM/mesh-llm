//! Compare the unchanged separate KV pass with the production interleaved appender.
use super::{
    driver::{Buffer, Context, Module},
    mtp_draft_prefill_fused::{self, Input},
    resident_native_mtp::ResidentNativeMtp,
    resident_native_mtp_forward::{Model, Session},
    resident_speculation::{copy_hidden_rows, shifted_prompt},
    resident_weights::ResidentWeights,
};
use crate::{
    artifact::{model_source::ModelArtifact, schema::Object},
    kernels::{DecoderConfig, mtp_q8_prefill_schedule::Choices},
};
use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};

pub(in crate::kernels) const CAPACITY: usize = 4096;
const HIDDEN: usize = 5120;
const KV_ROW: usize = 1024;
const WIDTH: usize = 2048;

pub(in crate::kernels) struct Request<'a> {
    pub artifact: &'a mut ModelArtifact,
    pub objects: &'a [Object],
    pub config: &'a DecoderConfig,
    pub ptx: &'a str,
    pub device: i32,
}

struct Engine<'a, 'ctx> {
    context: &'ctx Context,
    module: &'a Module<'ctx>,
    model: &'a Model<'a, 'ctx>,
}

struct Prompt<'ctx> {
    tokens: Vec<u32>,
    pending: u32,
    raw: Buffer<'ctx>,
}

#[derive(PartialEq, Eq)]
struct Cache {
    key: Vec<u8>,
    value: Vec<u8>,
    tail_hidden: Vec<u8>,
    proposal: u32,
}

pub(in crate::kernels) fn run(request: Request<'_>) -> Result<Value> {
    let context = Context::new(request.device)?;
    let module = Module::load(&context, request.ptx)?;
    let weights = ResidentWeights::load(&context, request.artifact, request.objects)?;
    let ModelArtifact::Ninfer(source) = &mut *request.artifact else {
        bail!("fused draft check requires a verified NInfer source");
    };
    let native = ResidentNativeMtp::load(&context, source)?;
    let model = Model::new(&weights, &native, request.config)?.with_host_selection();
    let engine = Engine {
        context: &context,
        module: &module,
        model: &model,
    };
    let mut cases = Vec::new();
    for rows in [1, 2, 3, 4, 5, 6, 512, 2048, 2049, 2051, 4093] {
        let prompt = fixture(&context, rows, 0xf3_d4af7)?;
        let next_prompt = fixture(&context, rows, 0xf3_d4af8)?;
        let mut reference_session = Session::new(&context, request.config)?;
        let reference = engine.separate(&prompt, &mut reference_session)?;
        crate::kernels::mtp_session_reuse::reset_cursor(&mut reference_session.cursor)?;
        let next_reference = engine.separate(&next_prompt, &mut reference_session)?;
        for target_rows in [127, 512, 2048] {
            let mut candidate_session = Session::new(&context, request.config)?;
            let candidate = engine.interleaved(&prompt, target_rows, &mut candidate_session)?;
            // Same lifecycle as MTP_SESSION_REUSE: old KV remains, only the cursor resets.
            crate::kernels::mtp_session_reuse::reset_cursor(&mut candidate_session.cursor)?;
            let reused = engine.interleaved(&next_prompt, target_rows, &mut candidate_session)?;
            let passed = reference == candidate && next_reference == reused;
            cases.push(json!({
                "rows": rows, "target_chunk_rows": target_rows,
                "key_bit_exact": reference.key == candidate.key,
                "value_bit_exact": reference.value == candidate.value,
                "tail_hidden_bit_exact": reference.tail_hidden == candidate.tail_hidden,
                "tail_proposal_equal": reference.proposal == candidate.proposal,
                "reused_bit_exact": next_reference == reused, "passed": passed,
            }));
        }
    }
    Ok(json!({
        "kind": "mtp-draft-prefill-fused-v1", "class": "EXACT",
        "flag": crate::kernels::mtp_draft_prefill_fused::ENV,
        "device": context.info(), "jit_log": module.jit_log(),
        "tolerance": 0, "draft_chunk_rows": WIDTH,
        "all_passed": cases.iter().all(|case| case["passed"] == true), "cases": cases,
    }))
}

impl Engine<'_, '_> {
    fn separate(&self, prompt: &Prompt<'_>, session: &mut Session<'_>) -> Result<Cache> {
        // Independent control: the original draft_prefill.rs range calculation and
        // shifted_prompt, not the candidate readiness planner or token slicing.
        let rows = prompt.tokens.len();
        let head = rows - ((rows - 1) % 5 + 1);
        let shifted = shifted_prompt(&prompt.tokens, prompt.pending);
        for first in (0..head).step_by(WIDTH) {
            let count = WIDTH.min(head - first);
            let raw = copy_hidden_rows(self.context, &prompt.raw, rows, first, count, HIDDEN)?;
            let normalized =
                self.model
                    .target_hidden_wide(self.context, self.module, &raw, count)?;
            self.model.forward_kv_wide(
                self.context,
                self.module,
                &shifted[first..first + count],
                &normalized,
                session,
                Choices::WINDOW,
            )?;
        }
        self.tail(prompt, session)
    }

    fn interleaved(
        &self,
        prompt: &Prompt<'_>,
        target_rows: usize,
        session: &mut Session<'_>,
    ) -> Result<Cache> {
        let rows = prompt.tokens.len();
        let exported = Buffer::new(self.context, prompt.raw.len())?;
        // Future hidden rows are poison, exposing an append before its target export.
        exported.upload(&vec![0xff; prompt.raw.len()])?;
        for first in (0..rows).step_by(target_rows) {
            let count = target_rows.min(rows - first);
            exported.copy_from_at(
                first * HIDDEN * 2,
                &prompt.raw,
                first * HIDDEN * 2,
                count * HIDDEN * 2,
            )?;
            mtp_draft_prefill_fused::append_ready(
                self.context,
                self.module,
                self.model,
                session,
                Input {
                    prompt: &prompt.tokens,
                    raw: &exported,
                    available: first + count,
                    chunk_rows: WIDTH,
                    schedule: Choices::WINDOW,
                },
            )?;
        }
        ensure!(
            session.cursor.past() == rows - ((rows - 1) % 5 + 1),
            "fused head cursor mismatch"
        );
        self.tail(prompt, session)
    }

    fn tail(&self, prompt: &Prompt<'_>, session: &mut Session<'_>) -> Result<Cache> {
        let rows = prompt.tokens.len();
        let first = session.cursor.past();
        let raw = copy_hidden_rows(self.context, &prompt.raw, rows, first, rows - first, HIDDEN)?;
        let normalized = self
            .model
            .target_hidden(self.context, self.module, &raw, rows - first)?;
        let shifted = shifted_prompt(&prompt.tokens, prompt.pending);
        let output = self.model.forward(
            self.context,
            self.module,
            &shifted[first..],
            &normalized,
            session,
        )?;
        self.context.synchronize()?;
        ensure!(session.cursor.past() == rows, "draft tail cursor mismatch");
        let mut key = vec![0; rows * KV_ROW * 2];
        let mut value = vec![0; rows * KV_ROW * 2];
        session
            .state
            .read_region_at("mtp.attention.k", 0, &mut key)?;
        session
            .state
            .read_region_at("mtp.attention.v", 0, &mut value)?;
        let mut tail_hidden = vec![0; output.hidden.len()];
        output.hidden.download(&mut tail_hidden)?;
        Ok(Cache {
            key,
            value,
            tail_hidden,
            proposal: output.token,
        })
    }
}

fn fixture(context: &Context, rows: usize, seed: u64) -> Result<Prompt<'_>> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };
    let tokens = (0..rows)
        .map(|_| u32::try_from(next() % 248320))
        .collect::<Result<Vec<_>, _>>()?;
    let pending = u32::try_from(next() % 248320)?;
    let mut bytes = Vec::with_capacity(rows * HIDDEN * 2);
    for _ in 0..rows * HIDDEN {
        let integer = i16::try_from(next() % 1536)? - 768;
        let value = f32::from(integer) / 256.0;
        let bits = value.to_bits();
        let word = u16::try_from((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)?;
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    let raw = Buffer::new(context, bytes.len())?;
    raw.upload(&bytes)?;
    Ok(Prompt {
        tokens,
        pending,
        raw,
    })
}
