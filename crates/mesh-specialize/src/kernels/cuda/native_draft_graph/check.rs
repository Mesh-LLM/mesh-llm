//! The independent control is Model::forward_chained, not this program's enqueue.
use super::{DraftGraph, HIDDEN};
use crate::{
    artifact::model_source::ModelArtifact,
    kernels::{
        DecoderConfig,
        cuda::{
            driver::{Buffer, Context, Module},
            resident_model::{LogitsSelection, Model as TargetModel},
            resident_mtp::Session,
            resident_native_mtp::ResidentNativeMtp,
            resident_native_mtp_forward::{ChainCompletion, Model, drain_chain_context},
            resident_weights::ResidentWeights,
            stream_forward::StreamForward,
        },
        kv_dtype::{self, KvDtype},
    },
    packages::qwen3_8_27b::{decoder, inventory, schedule},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

const PROMPT: [u32; 4] = [9707, 11, 358, 1079];
const ROUNDS: usize = 8;

mod pdl;
mod single_launch;

pub(in crate::kernels) fn run(path: &Path, ptx: &str, device: i32) -> Result<Value> {
    let mut artifact = ModelArtifact::open(path)?;
    inventory::validate(artifact.directory())?;
    let objects = schedule::text_objects(artifact.directory())?;
    let config = decoder::config(128)?;
    let context = Context::new(device)?;
    let module = Module::load(&context, ptx)?;
    let weights = ResidentWeights::load(&context, &mut artifact, &objects)?;
    let native = match &mut artifact {
        ModelArtifact::Ninfer(source) => ResidentNativeMtp::load(&context, source)?,
        ModelArtifact::Mspec(_) => anyhow::bail!("draft graph check requires native MTP artifact"),
    };
    let model = Model::new(&weights, &native, &config)?;
    let (hidden, next) = target_prefill(&context, &module, &weights, &config)?;
    let normalized = model.target_hidden(&context, &module, &hidden, PROMPT.len())?;
    let mut base = Session::new(&context, &config)?;
    let mut shifted = PROMPT[1..].to_vec();
    shifted.push(next);
    let mut cached = None;
    for (row, token) in shifted.into_iter().enumerate() {
        let input = Buffer::new(&context, HIDDEN * 2)?;
        input.copy_from_at(0, &normalized, row * HIDDEN * 2, HIDDEN * 2)?;
        cached = Some(model.forward(&context, &module, &[token], &input, &mut base)?);
    }
    let cached = cached.ok_or_else(|| anyhow::anyhow!("short prefill produced no seed"))?;
    let comparison = Comparison {
        context: &context,
        module: &module,
        model: &model,
        config: &config,
    };
    let single_launch = comparison.single_launch_rounds(&base, cached.token, &cached.hidden)?;
    // The candidate forces `draft`, which explicit modes validate strictly at load;
    // `auto` never selects or validates the draft chain, so it skips like `off`.
    let pdl = if matches!(
        crate::kernels::pdl::current()?,
        crate::kernels::pdl::Mode::Off | crate::kernels::pdl::Mode::Auto
    ) {
        json!({"enabled":false,"all_passed":true})
    } else {
        comparison.pdl_rounds(&base, cached.token, &cached.hidden)?
    };
    let result = comparison.rounds(&base, cached.token, cached.hidden)?;
    Ok(
        json!({"schema_version": 1, "kind": "mtp-draft-graph-exact", "class": "EXACT",
        "device": context.info(), "prompt_tokens": PROMPT, "rounds": ROUNDS,
        "identity": artifact.identity(), "all_passed": result["all_passed"] == true && single_launch["all_passed"] == true && pdl["all_passed"] == true,
        "pdl": pdl,
        "comparison": result, "single_launch": single_launch,
        "timing_claim": false, "qualification": "Carrack qualification pending until this check and sanitizers pass"}),
    )
}

/// Target prompt hidden rows and last-row token. The legacy resident forward accepts only
/// BF16 KV (`kv_dtype::ensure_bf16`), so FP8 KV (and with it the FP8 draft cache) seeds
/// through the stream forward; BF16 keeps the legacy seed of earlier evidence.
fn target_prefill<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    weights: &ResidentWeights<'ctx>,
    config: &DecoderConfig,
) -> Result<(Buffer<'ctx>, u32)> {
    let mut target = crate::kernels::cuda::resident_model::Session::new(context, config)?;
    if kv_dtype::current()? == KvDtype::Fp8 {
        let stream = StreamForward::new(weights, module, config, PROMPT.len())?;
        let output = stream.forward(&PROMPT, &mut target, false)?;
        return Ok((stream.export_hidden(0, PROMPT.len())?, output.token));
    }
    let output = TargetModel::new(weights, config)?.forward_detailed(
        context,
        module,
        &PROMPT,
        &mut target,
        LogitsSelection::All,
        None,
    )?;
    let next = *output
        .tokens
        .last()
        .ok_or_else(|| anyhow::anyhow!("target prefill produced no token"))?;
    Ok((output.hidden, next))
}

struct Comparison<'a, 'w, 'ctx> {
    context: &'ctx Context,
    module: &'a Module<'ctx>,
    model: &'a Model<'w, 'ctx>,
    config: &'a DecoderConfig,
}

impl<'ctx> Comparison<'_, '_, 'ctx> {
    fn rounds(
        &self,
        base: &Session<'ctx>,
        mut seed: u32,
        mut hidden: Buffer<'ctx>,
    ) -> Result<Value> {
        let mut eager = base.fork(self.context)?;
        let mut candidate = base.fork(self.context)?;
        let mut eager_chain = self.model.token_chain(self.context, 4)?;
        let mut graph_chain = self.model.token_chain(self.context, 4)?;
        let mut graph = DraftGraph::new(
            self.context,
            self.module,
            self.model,
            self.config,
            &candidate,
        )?;
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        let mut reports = Vec::new();
        for round in 0..ROUNDS {
            let past = eager.cursor.past();
            ensure!(
                candidate.cursor.past() == past,
                "comparison cursor mismatch"
            );
            eager_chain.validate_suffix_round(4)?;
            graph_chain.validate_suffix_round(4)?;
            let eager_start = {
                let route = self
                    .model
                    .route_chain_suffix(self.context, &mut eager_chain)?;
                let output =
                    self.model
                        .forward(self.context, self.module, &[seed], &hidden, &mut eager)?;
                route.complete();
                output.hidden
            };
            let graph_start = {
                let route = self
                    .model
                    .route_chain_suffix(self.context, &mut graph_chain)?;
                let output = self.model.forward(
                    self.context,
                    self.module,
                    &[seed],
                    &hidden,
                    &mut candidate,
                )?;
                route.complete();
                output.hidden
            };
            self.context.synchronize()?;
            let start_equal = bytes(&eager_start)? == bytes(&graph_start)?;
            graph.begin_round(candidate.cursor.past(), &graph_start)?;
            let mut previous = eager_start;
            let mut steps = Vec::new();
            for step in 0..2 {
                // Equal completion boundaries; initial graph capture is reported separately.
                let start = Instant::now();
                let (next, _) = self.model.forward_chained(
                    self.context,
                    self.module,
                    &previous,
                    &mut eager,
                    &mut eager_chain,
                )?;
                self.context.synchronize()?;
                let eager_seconds = start.elapsed().as_secs_f64();
                let captures_before = graph.captures;
                let start = Instant::now();
                graph.recurse(self.model, &mut candidate, &mut graph_chain)?;
                graph.finish_round()?;
                let graph_seconds = start.elapsed().as_secs_f64();
                let control = bytes(&next)?;
                let candidate_bits = bytes(graph.program.buffer("hidden")?)?;
                let first_mismatch = control
                    .iter()
                    .zip(&candidate_bits)
                    .position(|(a, b)| a != b);
                steps.push(json!({"step": step, "hidden_bytes_compared": control.len(), "hidden_equal": first_mismatch.is_none(),
                    "first_mismatch_byte": first_mismatch, "eager_seconds": eager_seconds, "graph_seconds": graph_seconds,
                    "includes_capture": graph.captures != captures_before}));
                previous = next;
            }
            let eager_tokens = self.model.read_chain(&mut eager_chain, 3)?;
            let graph_tokens = self.model.read_chain(&mut graph_chain, 3)?;
            reports.push(json!({"round": round, "past": past, "seed": seed, "start_hidden_equal": start_equal,
                "tokens_equal": eager_tokens == graph_tokens, "eager_tokens": eager_tokens,
                "graph_tokens": graph_tokens, "steps": steps}));
            eager.cursor.rewind(past)?;
            candidate.cursor.rewind(past)?;
            // Identical teacher input advances both caches one row, varying replay positions.
            let left =
                self.model
                    .forward(self.context, self.module, &[seed], &hidden, &mut eager)?;
            let right =
                self.model
                    .forward(self.context, self.module, &[seed], &hidden, &mut candidate)?;
            ensure!(
                left.token == right.token && bytes(&left.hidden)? == bytes(&right.hidden)?,
                "teacher states diverged after rewind"
            );
            seed = left.token;
            hidden = left.hidden;
        }
        let all_passed = reports.len() == ROUNDS
            && reports.iter().all(|r| {
                r["tokens_equal"] == true
                    && r["start_hidden_equal"] == true
                    && r["steps"].as_array().is_some_and(|steps| {
                        steps.len() == 2 && steps.iter().all(|step| step["hidden_equal"] == true)
                    })
            });
        graph.finish_round()?;
        completion.complete();
        Ok(
            json!({"all_passed": all_passed, "captures": graph.captures, "replays": graph.replays,
            "proposal_tokens_compared": ROUNDS * 3, "hidden_words_compared": ROUNDS * 3 * HIDDEN,
            "rounds": reports}),
        )
    }
}

fn bytes(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.download(&mut bytes)?;
    Ok(bytes)
}
