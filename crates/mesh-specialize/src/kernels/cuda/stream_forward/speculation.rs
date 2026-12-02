//! Stream native-MTP speculative decode check (increment 4 host, unqualified).
//!
//! Loads the target and the native MTP draft on one context, prefills the
//! prompt once with a stream forward, then decodes `output_tokens` twice from
//! that prefilled state: ordinary M=1 greedy (reference) and the speculative
//! loop in `decode`. Increment 3 rolls back with record+fold. The report gates on
//! the verify-argmax chain and cursors; equality with plain greedy is reported only.
//! It admits nothing.

mod accounting;
mod bench;
pub(in crate::kernels::cuda) mod bench_summary;
pub(in crate::kernels::cuda) mod decode;
mod request_clock;
mod reuse;

pub(in crate::kernels::cuda) use bench::{SpeculativeDecode, Speculator};

use super::{StreamForward, program::VERIFY_ROWS, verify_check::profile_env};
use crate::{
    artifact::model_source::ModelArtifact,
    kernels::{
        DecoderConfig,
        cuda::{
            driver::{Context, Module},
            resident_native_mtp::ResidentNativeMtp,
            resident_native_mtp_forward::Model as NativeModel,
            resident_speculation::Draft,
            resident_weights::ResidentWeights,
        },
        kv_dtype::{self, KvDtype},
        stream_verify_check::speculation::{
            StreamSpeculationLoadRequest, required_capacity,
            stop::{self, Stop},
        },
    },
};
use accounting::{Totals, first_divergence, per_second};
use anyhow::{Result, bail, ensure};
use decode::{Decoded, Engines, Speculated};
use serde_json::{Value, json};

pub(in crate::kernels) fn run(request: StreamSpeculationLoadRequest<'_>) -> Result<Value> {
    ensure!(
        request.ptx.contains(".target sm_120a"),
        "stream speculation check requires SM120a PTX"
    );
    let kv = kv_dtype::current()?;
    ensure!(
        kv == KvDtype::Bf16 || kv_dtype::direct_requested()?,
        "stream speculation requires {}=bf16 or direct FP8 KV (found {})",
        kv_dtype::ENV,
        kv.name()
    );
    let output_tokens = request.output_tokens.get();
    let stop = stop::current()?;
    let capacity = required_capacity(request.tokens.len(), request.output_tokens)?;
    ensure!(
        request.config.capacity >= capacity,
        "stream speculation check needs capacity {capacity}"
    );
    let context = Context::new(request.device)?;
    let info = context.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "stream speculation check requires SM120"
    );
    let module = Module::load(&context, request.ptx)?;
    let weights = ResidentWeights::load(&context, request.artifact, request.objects)?;
    let native = load_native(&context, request.artifact)?;
    let draft = NativeModel::new(&weights, &native, request.config)?;
    let stream = recorded_stream(&weights, &module, request.config, request.tokens.len())?;
    let engines = Engines::for_stream(&stream, Draft::Native(&draft), request.config);
    let base = engines.prefill(request.tokens, None)?;
    let reference_session = base.target.fork(&context)?;
    let prefill_seconds = base.seconds;
    let reference = engines.reference(
        reference_session,
        base.pending,
        output_tokens,
        stop.tokens(),
    )?;
    let depth = request.depth.get();
    let speculated = engines.speculate(
        base,
        request.tokens,
        depth,
        output_tokens,
        stop.tokens(),
        None,
    )?;
    context.synchronize()?;
    Ok(report(&Summary {
        device: serde_json::to_value(info)?,
        stream: stream.report(),
        prompt: request.tokens,
        depth,
        output_tokens,
        stop,
        record_bytes: stream.gdn_record_bytes(),
        prefill_seconds,
        reference: &reference,
        speculated: &speculated,
    }))
}

/// Native MTP draft weights from the same verified NInfer source as the target.
pub(in crate::kernels::cuda) fn load_native<'ctx>(
    context: &'ctx Context,
    artifact: &mut ModelArtifact,
) -> Result<ResidentNativeMtp<'ctx>> {
    match artifact {
        ModelArtifact::Ninfer(source) => ResidentNativeMtp::load(context, source),
        ModelArtifact::Mspec(_) => bail!("stream speculation requires a verified NInfer source"),
    }
}

/// Target stream sized for the prompt and every verify window, with the GDN
/// record and per-prefix verify export the speculative loop needs.
pub(in crate::kernels::cuda) fn recorded_stream<'m, 'w, 'ctx>(
    weights: &'w ResidentWeights<'ctx>,
    module: &'m Module<'ctx>,
    config: &DecoderConfig,
    prompt_rows: usize,
) -> Result<StreamForward<'m, 'w, 'ctx>> {
    let mut stream = StreamForward::new(
        weights,
        module,
        config,
        prompt_rows
            .min(super::max_rows::current()?)
            .max(VERIFY_ROWS),
    )?;
    stream.enable_gdn_record()?;
    Ok(stream)
}

const TIMING_METHOD: &str = "host Instant intervals; target forwards complete their stream; default native host-seed-device-suffix reads each prefill/teacher seed on the host and reads exactly count-1 recursive slots once before verify, with no recursive launch or read at count=1; opt-in device-seed keeps the genuine prefill/teacher selection in slot 0 and validates count slots once, plus any unused terminal seed; both native chain modes include initial and final whole-context completion in the original timing intervals; host mode retains per-forward selection readbacks and target-stream final drain; GDN fold measures enqueue time on its independent stream, and opt-in device teacher work can complete in the next draft interval, so compare draft plus teacher and full decode/request time; reference runs first on a fork of the prefilled session, speculation on the original; no warmup, so a default decode graph (re)binds inside each timed decode on its first M=1 forward and each verify graph key captures on its first use (see stream_forward.decode_graph and verify_graph counters)";

/// Per-round host work of the speculative loop after increment 4.
const HOST_PER_ROUND: [&str; 4] = [
    "verify: one token/ingress HtoD, one eager enqueue or cuGraphLaunch, one stream synchronize, rows*16-byte selection DtoH; no target logits",
    "fold (partial accept): enqueue only, no synchronize",
    "teacher: reads persistent verify prefix export and uploads teacher input tokens; host-seed-device-suffix reads the seed on the host; opt-in device-seed writes next slot 0 without selection readback; no added hot-loop context completion",
    "draft: host-seed-device-suffix embeds the actual host seed then preceding suffix IDs, downloads (count-1)*32 bytes once; device-seed embeds preceding IDs and downloads count*32 bytes once including seed; host mode and Legacy retain per-forward host behavior",
];

struct Summary<'a> {
    device: Value,
    stream: Value,
    prompt: &'a [u32],
    depth: usize,
    output_tokens: usize,
    stop: Stop,
    record_bytes: usize,
    prefill_seconds: f64,
    reference: &'a Decoded,
    speculated: &'a Speculated,
}

/// Decode throughput counts generated tokens after the prefill-selected one.
fn throughput(output_tokens: usize, seconds: f64) -> Value {
    let decoded = output_tokens.saturating_sub(1);
    json!({
        "decoded_tokens": decoded,
        "seconds": seconds,
        "tokens_per_second": per_second(decoded, seconds),
    })
}

fn report(summary: &Summary<'_>) -> Value {
    let reference = summary.reference;
    let speculated = summary.speculated;
    let totals: &Totals = &speculated.totals;
    let divergence = first_divergence(&reference.tokens, &speculated.tokens);
    let tokens_equal = divergence.is_none();
    // The last kept token is never consumed; a mid-round stop leaves the target
    // past the rows it consumed after the stop token.
    let reference_past = summary.prompt.len() + reference.tokens.len() - 1;
    let speculative_past =
        summary.prompt.len() + speculated.tokens.len() - 1 + speculated.discarded_after_stop;
    let cursors_equal =
        reference.past == reference_past && speculated.target_past == speculative_past;
    let speedup = (speculated.seconds > 0.0).then_some(reference.seconds / speculated.seconds);
    let chain_equal = totals.chain_mismatched_rounds == 0;
    let tokens_equal_to_greedy = tokens_equal;
    let acceptance = json!({
        "rounds": totals.rounds,
        "accepted_per_round": Totals::accepted_counts(&speculated.rounds),
        "drafted": totals.drafted,
        "accepted": totals.accepted,
        "acceptance_rate": totals.acceptance_rate(),
        "all_accepted_rounds": totals.all_accepted_rounds,
        "verify_rows": totals.verify_rows,
        "fold_rows": totals.fold_rows,
        "verify_chain_mismatched_rounds": totals.chain_mismatched_rounds,
    });
    let timing = json!({
        "prefill_seconds": summary.prefill_seconds,
        "draft_prefill_seconds": speculated.draft_prefill_seconds,
        "reference_decode": throughput(reference.tokens.len(), reference.seconds),
        "speculative_decode": throughput(speculated.tokens.len(), speculated.seconds),
        "reference_over_speculative_seconds": speedup,
        "speculative_phase_seconds": totals.phase_seconds,
        "gdn_record_bytes": summary.record_bytes,
        "method": TIMING_METHOD,
        "host_per_round": HOST_PER_ROUND,
    });
    let mut report = json!({
        "schema_version": 1,
        "kind": "stream-native-mtp-speculative-decode",
        "increment": 4,
        "rollback": "fold",
        "device": summary.device,
        "profile_env": profile_env(),
        "kv_dtype": kv_dtype::current().map_or("invalid", KvDtype::name),
        "draft": "native MTP (131072-row proposal head, signed remap to 248320 target IDs)",
        "draft_token_mode": speculated.token_mode.name(),
        "depth": summary.depth,
        "prompt_tokens": summary.prompt.len(),
        "prompt_token_ids": summary.prompt,
        "output_tokens": summary.output_tokens,
        "stop": summary.stop.name(),
        "stop_token_ids": summary.stop.tokens(),
        "reference_stopped": reference.stopped,
        "speculative_stopped": speculated.stopped,
        "speculative_discarded_after_stop": speculated.discarded_after_stop,
        "reference_tokens": reference.tokens,
        "speculative_tokens": speculated.tokens,
        "verify_argmax_chain_equal": chain_equal,
        "tokens_equal_to_greedy": tokens_equal_to_greedy,
        "tokens_equal": tokens_equal,
        "first_divergence": divergence,
        "first_divergence_from_greedy": divergence,
        "cursors_equal": cursors_equal,
        "reference_past": reference.past,
        "speculative_target_past": speculated.target_past,
        "speculative_draft_past": speculated.draft_past,
    });
    report["acceptance"] = acceptance;
    report["timing"] = timing;
    report["round_details"] = json!(speculated.rounds);
    report["verify_graph"] = summary.stream["verify_graph"].clone();
    report["stream_forward"] = summary.stream.clone();
    report["all_passed"] = json!(chain_equal && cursors_equal && tokens_equal_to_greedy);
    for claim in ["native_mtp_admitted", "timing_claim", "qualified"] {
        report[claim] = json!(false);
    }
    report
}

#[cfg(test)]
mod report_tests {
    use super::*;

    #[test]
    fn valid_verify_chain_and_cursors_cannot_mask_wrong_greedy_ids() {
        let reference = Decoded {
            tokens: vec![7, 8],
            stopped: false,
            seconds: 1.0,
            past: 2,
        };
        let mut speculated = Speculated {
            gdn_state_digest: None,
            gdn_alternate_bank_bytes: None,
            committed_output_timing:
                crate::kernels::committed_output_timing::CommittedOutputTiming::default().report(),
            tokens: vec![7, 9],
            rounds: vec![],
            totals: Totals::default(),
            draft_prefill_seconds: 0.0,
            seconds: 1.0,
            target_past: 2,
            draft_past: 1,
            stopped: false,
            discarded_after_stop: 0,
            token_mode: crate::kernels::cuda::resident_native_mtp_forward::TokenMode::Host,
        };
        let make = |speculated: &Speculated| {
            report(&Summary {
                device: Value::Null,
                stream: Value::Null,
                prompt: &[1],
                depth: 1,
                output_tokens: 2,
                stop: Stop::None,
                record_bytes: 0,
                prefill_seconds: 0.0,
                reference: &reference,
                speculated,
            })
        };
        let wrong = make(&speculated);
        assert_eq!(wrong["verify_argmax_chain_equal"], true);
        assert_eq!(wrong["cursors_equal"], true);
        assert_eq!(wrong["all_passed"], false);
        assert_eq!(wrong["first_divergence"], 1);
        speculated.tokens[1] = 8;
        assert_eq!(make(&speculated)["all_passed"], true);
    }
}
