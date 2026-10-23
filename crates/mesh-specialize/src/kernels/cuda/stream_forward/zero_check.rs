//! Real-weight full-zero control versus poisoned selective persistent state.
use super::StreamForward;
use crate::{
    artifact::model_source::ModelArtifact,
    engine::session::Cursor,
    kernels::{
        DecoderConfig,
        cuda::{
            driver::{Buffer, Context, Module},
            resident_model::Session,
            resident_native_mtp::ResidentNativeMtp,
            resident_native_mtp_forward::Model as DraftModel,
            resident_state::ResidentState,
            resident_weights::ResidentWeights,
        },
        kv_dtype,
        session_zero::{self, Mode},
    },
    packages::qwen3_8_27b::{decoder, inventory, schedule},
};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

mod draft;

const CAPACITY: usize = 128;
const DECODE_STEPS: usize = 3;
const POISONS: [u8; 2] = [0xab, 0xff];
const PROMPT: [u32; 4] = [9707, 11, 358, 1079];

pub(in crate::kernels) fn run(path: &Path, ptx: &str, device: i32) -> Result<Value> {
    ensure!(
        ptx.contains(".target sm_120a"),
        "poison check requires SM120a PTX"
    );
    let mut artifact = ModelArtifact::open(path)?;
    inventory::validate(artifact.directory())?;
    let objects = schedule::text_objects(artifact.directory())?;
    let config = decoder::config(CAPACITY)?;
    let context = Context::new(device)?;
    let info = context.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "poison check requires SM120"
    );
    let module = Module::load(&context, ptx)?;
    let weights = ResidentWeights::load(&context, &mut artifact, &objects)?;
    let native = match &mut artifact {
        ModelArtifact::Ninfer(source) => ResidentNativeMtp::load(&context, source)?,
        ModelArtifact::Mspec(_) => anyhow::bail!("poison check requires native MTP weights"),
    };
    let stream = StreamForward::new(&weights, &module, &config, 65)?;
    let draft_model = DraftModel::new(&weights, &native, &config)?.with_host_selection();
    let harness = Harness {
        context: &context,
        module: &module,
        stream: &stream,
        draft: &draft_model,
        config: &config,
    };
    let mut trials = Vec::new();
    for poison in POISONS {
        for rows in [1, 17, 65] {
            trials.push(harness.trial(rows, poison)?);
        }
    }
    let zeroed: Vec<_> = session_zero::initial_regions(&config.state_layout)
        .map(|r| json!({"name": r.name, "offset": r.offset, "bytes": r.length}))
        .collect();
    Ok(json!({
        "schema_version": 1, "kind": "session-selective-zero-poison-model", "class": "EXACT",
        "device": info, "identity": artifact.identity(), "kv_dtype": kv_dtype::current()?.name(),
        "capacity": CAPACITY, "decode_steps": DECODE_STEPS, "poison_patterns": POISONS,
        "target_zeroed_regions": zeroed, "draft_zeroed_regions": [],
        "comparison": "Full BF16 logits, hidden bytes, selected tokens, cursors and all live state bytes; no tolerance",
        "trials": trials, "all_passed": trials.iter().all(|v| v["passed"] == true),
        "timing_claim": false,
    }))
}

struct Harness<'a, 'm, 'w, 'ctx> {
    context: &'ctx Context,
    module: &'m Module<'ctx>,
    stream: &'a StreamForward<'m, 'w, 'ctx>,
    draft: &'a DraftModel<'w, 'ctx>,
    config: &'a DecoderConfig,
}

impl<'ctx> Harness<'_, '_, '_, 'ctx> {
    fn trial(&self, rows: usize, poison: u8) -> Result<Value> {
        let mut control = Session::new(self.context, self.config)?;
        let mut candidate = Session::new(self.context, self.config)?;
        control.state.poison_and_initialize(poison, Mode::Host)?;
        candidate
            .state
            .poison_and_initialize(poison, Mode::Selective)?;
        let mut draft = draft::Pair::new(self.context, self.config, poison)?;
        let mut requests = Vec::new();
        for request in 0..2 {
            if request != 0 {
                control.state.poison_and_initialize(poison, Mode::Host)?;
                candidate.state.reset_mtp_request()?;
                control.cursor = Cursor::new(self.config.capacity)?;
                crate::kernels::mtp_session_reuse::reset_cursor(&mut candidate.cursor)?;
                draft.reset(poison)?;
            }
            let prompt_rows = if request == 0 { rows } else { 3 };
            let mut tokens: Vec<_> = PROMPT.into_iter().cycle().take(prompt_rows).collect();
            let mut steps = Vec::new();
            for step in 0..=DECODE_STEPS {
                let output = self.step(&tokens, &mut control, &mut candidate)?;
                let draft_report =
                    draft.step(self, &tokens, output.token, &output.hidden, step == 0)?;
                let passed = output.report["passed"] == true && draft_report["passed"] == true;
                steps.push(json!({"step": step, "target": output.report, "draft": draft_report, "passed": passed}));
                tokens = vec![output.token];
            }
            requests.push(
                json!({"request": request, "prompt_rows": prompt_rows, "after_reset": request != 0,
                "passed": steps.iter().all(|v| v["passed"] == true), "steps": steps}),
            );
        }
        Ok(
            json!({"poison": poison, "prompt_rows": rows, "requests": requests,
            "passed": requests.iter().all(|v| v["passed"] == true)}),
        )
    }

    fn step(
        &self,
        tokens: &[u32],
        control: &mut Session<'_>,
        candidate: &mut Session<'_>,
    ) -> Result<TargetStep<'ctx>> {
        let reference = self.stream.forward(tokens, control, true)?;
        let hidden = self.stream.export_hidden(0, tokens.len())?;
        let output = self.stream.forward(tokens, candidate, true)?;
        let actual_hidden = self.stream.export_hidden(0, tokens.len())?;
        let reference_logits = reference.logits.context("control omitted logits")?;
        let candidate_logits = output.logits.context("candidate omitted logits")?;
        let hidden_equal = bytes(&hidden)? == bytes(&actual_hidden)?;
        let state = compare_state(
            &control.state,
            &candidate.state,
            control.cursor.past(),
            self.config.capacity,
        )?;
        let logits_equal = reference_logits == candidate_logits;
        let passed = hidden_equal
            && logits_equal
            && state["passed"] == true
            && reference.token == output.token
            && reference.past == output.past;
        Ok(TargetStep {
            token: reference.token,
            hidden,
            report: json!({
                "passed": passed, "hidden_equal": hidden_equal, "logits_equal": logits_equal,
                "control_token": reference.token, "candidate_token": output.token,
                "control_past": reference.past, "candidate_past": output.past, "state": state,
                "control_logits_sha256": super::check::logit_sha256(&reference_logits),
                "candidate_logits_sha256": super::check::logit_sha256(&candidate_logits),
            }),
        })
    }
}

struct TargetStep<'ctx> {
    token: u32,
    hidden: Buffer<'ctx>,
    report: Value,
}

fn bytes(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.download(&mut bytes)?;
    Ok(bytes)
}

/// Unexposed KV suffixes intentionally differ. All recurrence and every live
/// KV byte, including FP8 scales and status, must match the full-zero control.
fn compare_state(
    control: &ResidentState<'_>,
    candidate: &ResidentState<'_>,
    past: usize,
    capacity: usize,
) -> Result<Value> {
    ensure!(
        control.layout() == candidate.layout(),
        "poison check layouts differ"
    );
    let mut mismatches = Vec::new();
    let mut compared = 0;
    for region in &control.layout().regions {
        let extent = usize::try_from(region.length)?;
        let length = if kv_dtype::is_kv_region(&region.name) {
            ensure!(
                extent % capacity == 0 && past <= capacity,
                "invalid live KV extent"
            );
            extent / capacity * past
        } else {
            extent
        };
        let mut reference = vec![0; length];
        let mut actual = vec![0; length];
        control.read_region_at(&region.name, 0, &mut reference)?;
        candidate.read_region_at(&region.name, 0, &mut actual)?;
        compared += length;
        if let Some(first) = reference.iter().zip(&actual).position(|(a, b)| a != b) {
            mismatches.push(json!({"region": region.name, "first_mismatch_byte": first}));
        }
    }
    Ok(
        json!({"passed": mismatches.is_empty(), "bytes_compared": compared, "mismatches": mismatches}),
    )
}
