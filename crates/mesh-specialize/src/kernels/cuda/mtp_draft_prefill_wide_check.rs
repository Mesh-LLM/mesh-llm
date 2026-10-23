//! Device check for `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8`: the KV-only wide
//! draft prefill runs on the same random chunks under the 5-row window Q8 schedule
//! (control) and the wide R64T128/C128 schedule, and the produced draft K/V cache rows
//! are compared. The wide GEMMs change the accumulation order, so this is a tolerance
//! check (class CHANGED), not bit identity. Timing is synthetic kernel time of the
//! KV-only chunk call only, never model prefill.

use super::{
    driver::{Buffer, Context, Module},
    resident_native_mtp::ResidentNativeMtp,
    resident_native_mtp_forward::{Model, Session},
    resident_weights::ResidentWeights,
};
use crate::{
    artifact::{model_source::ModelArtifact, schema::Object},
    kernels::{
        DecoderConfig,
        mtp_q8_prefill_schedule::{Choices, FC_WIDE, KV_PAIR},
    },
};
use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};
use std::time::Instant;

const HIDDEN: usize = 5_120;
/// BF16 values per draft cache row (`KV_HEADS * HEAD_WIDTH`).
const KV_ROW: usize = 4 * 256;
const VOCABULARY: u64 = 248_320;
/// Rows of each KV-only chunk, in order: one full 2048-row chunk at past 0, then a
/// 1000-row chunk (partial 128-row tile) at a nonzero RoPE offset.
const CHUNKS: [usize; 2] = [2_048, 1_000];
/// Draft session capacity; holds both chunks.
pub(in crate::kernels) const CAPACITY: usize = 4_096;
/// Runs per schedule; the first absorbs JIT and allocation warmup.
const REPEATS: usize = 2;
const MEAN_RELATIVE_LIMIT: f64 = 1e-3;
/// Per-value bound in BF16 steps, measured at max(|reference|, reference RMS). The stored
/// K/V rows pass through two BF16 roundings (projection output, then key/value prep), so a
/// different FP32 accumulation order may move a value by about one step at each. A fixed
/// absolute bound rejects large values (one step is 0.0625 for |x| in [8, 16)), and a pure
/// step count rejects values that cancel to near zero, where a sign flip is thousands of
/// steps but a tiny error relative to the row's operands (Carrack rerun, 2026-10-22).
const MAX_STEP_LIMIT: f64 = 2.0;
const SEED: u64 = 0x6d35_6472_6166_7471;

pub(in crate::kernels) struct Request<'a> {
    pub artifact: &'a mut ModelArtifact,
    pub objects: &'a [Object],
    pub config: &'a DecoderConfig,
    pub ptx: &'a str,
    pub device: i32,
}

struct Chunk<'ctx> {
    tokens: Vec<u32>,
    raw: Buffer<'ctx>,
}

struct Run {
    key: Vec<u16>,
    value: Vec<u16>,
    milliseconds: Vec<f64>,
}

struct Engine<'a, 'w, 'ctx> {
    context: &'ctx Context,
    module: &'a Module<'ctx>,
    model: &'a Model<'w, 'ctx>,
    config: &'a DecoderConfig,
}

pub(in crate::kernels) fn run(request: Request<'_>) -> Result<Value> {
    ensure!(request.device >= 0, "device ordinal must be nonnegative");
    ensure!(
        request.config.capacity == CAPACITY,
        "wide Q8 draft prefill check requires capacity {CAPACITY}"
    );
    let context = Context::new(request.device)?;
    let info = context.info();
    ensure!(info.major >= 8, "wide Q8 entries require sm80+");
    let module = Module::load(&context, request.ptx)?;
    for entry in [FC_WIDE, KV_PAIR] {
        module.function(entry)?;
    }
    let weights = ResidentWeights::load(&context, request.artifact, request.objects)?;
    let ModelArtifact::Ninfer(source) = &mut *request.artifact else {
        bail!("wide Q8 draft prefill check requires a verified NInfer source");
    };
    let native = ResidentNativeMtp::load(&context, source)?;
    let model = Model::new(&weights, &native, request.config)?.with_host_selection();
    let engine = Engine {
        context: &context,
        module: &module,
        model: &model,
        config: request.config,
    };
    let chunks = random_chunks(&context)?;
    let window = engine.run_schedule(&chunks, Choices::WINDOW)?;
    let wide = engine.run_schedule(&chunks, Choices::WIDE)?;
    let key = compare(&window[0].key, &wide[0].key);
    let value = compare(&window[0].value, &wide[0].value);
    let repeat_identical = repeat_identical(&window) && repeat_identical(&wide);
    let passed = key["passed"] == true && value["passed"] == true && repeat_identical;
    Ok(json!({
        "kind": "mtp-draft-prefill-wide-q8-v1",
        "flag": "MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8",
        "class": "CHANGED",
        "device": info,
        "jit_log": module.jit_log(),
        "control": {"fc": "native_mtp_q8_sliced_k_fc_c8", "kv": "native_mtp_q8_projection_kv_c8"},
        "candidate": {"fc": FC_WIDE, "kv": KV_PAIR},
        "chunks": CHUNKS,
        "seed": SEED,
        "limits": {"mean_abs_over_reference_rms": MEAN_RELATIVE_LIMIT, "max_steps_at_max_abs_or_rms": MAX_STEP_LIMIT},
        "key_cache": key,
        "value_cache": value,
        "repeat_bit_identical": repeat_identical,
        "timing_ms": {
            "scope": "synthetic: one KV-only wide chunk call (stem, K/V projections, key prep, append) per entry; not model prefill",
            "window": window.iter().map(|run| &run.milliseconds).collect::<Vec<_>>(),
            "wide": wide.iter().map(|run| &run.milliseconds).collect::<Vec<_>>(),
        },
        "all_passed": passed,
    }))
}

impl Engine<'_, '_, '_> {
    /// `REPEATS` fresh sessions, each prefilled with every chunk under `schedule`.
    fn run_schedule(&self, chunks: &[Chunk<'_>], schedule: Choices) -> Result<Vec<Run>> {
        (0..REPEATS)
            .map(|_| self.run_once(chunks, schedule))
            .collect()
    }

    fn run_once(&self, chunks: &[Chunk<'_>], schedule: Choices) -> Result<Run> {
        let mut session = Session::new(self.context, self.config)?;
        let mut milliseconds = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let rows = chunk.tokens.len();
            let before = session.cursor.past();
            let normalized =
                self.model
                    .target_hidden_wide(self.context, self.module, &chunk.raw, rows)?;
            self.context.synchronize()?;
            let start = Instant::now();
            let past = self.model.forward_kv_wide(
                self.context,
                self.module,
                &chunk.tokens,
                &normalized,
                &mut session,
                schedule,
            )?;
            self.context.synchronize()?;
            milliseconds.push(start.elapsed().as_secs_f64() * 1e3);
            ensure!(past == before + rows, "KV-only chunk cursor mismatch");
        }
        let bytes = session.cursor.past() * KV_ROW * 2;
        let mut key = vec![0_u8; bytes];
        let mut value = vec![0_u8; bytes];
        session
            .state
            .read_region_at("mtp.attention.k", 0, &mut key)?;
        session
            .state
            .read_region_at("mtp.attention.v", 0, &mut value)?;
        Ok(Run {
            key: words(&key),
            value: words(&value),
            milliseconds,
        })
    }
}

fn random_chunks(context: &Context) -> Result<Vec<Chunk<'_>>> {
    let mut state = SEED;
    CHUNKS
        .iter()
        .map(|&rows| -> Result<Chunk<'_>> {
            let tokens = (0..rows)
                .map(|_| u32::try_from(next(&mut state) % VOCABULARY))
                .collect::<Result<Vec<_>, _>>()?;
            let mut bytes = Vec::with_capacity(rows * HIDDEN * 2);
            for _ in 0..rows * HIDDEN {
                // Uniform in [-3, 3): the target final norm rescales each row.
                let unit = (next(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
                bytes.extend_from_slice(&bf16((unit * 6.0 - 3.0) as f32).to_le_bytes());
            }
            let raw = Buffer::new(context, bytes.len())?;
            raw.upload(&bytes)?;
            Ok(Chunk { tokens, raw })
        })
        .collect()
}

/// SplitMix64.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Round-to-nearest-even BF16 of a finite `value`.
fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect()
}

fn repeat_identical(runs: &[Run]) -> bool {
    runs.windows(2)
        .all(|pair| pair[0].key == pair[1].key && pair[0].value == pair[1].value)
}

fn widen(word: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(word) << 16))
}

/// Max/mean absolute difference of `candidate` against `reference`, with the mean
/// relative to the reference RMS.
fn compare(reference: &[u16], candidate: &[u16]) -> Value {
    if reference.len() != candidate.len() || reference.is_empty() {
        return json!({"passed": false, "error": "cache extents differ or are empty"});
    }
    let finite = |bits: u16| widen(bits).is_finite();
    let count = reference.len() as f64;
    let reference_rms = (reference
        .iter()
        .filter(|&&bits| finite(bits))
        .map(|&bits| widen(bits) * widen(bits))
        .sum::<f64>()
        / count)
        .sqrt();
    let (mut max_abs, mut sum_abs, mut nonfinite, mut differing) =
        (0.0_f64, 0.0_f64, 0_usize, 0_usize);
    let (mut max_ulp, mut ulp_histogram) = (0_u32, [0_usize; 4]);
    let (mut max_steps, mut over_limit) = (0.0_f64, 0_usize);
    for (&expected_bits, &observed_bits) in reference.iter().zip(candidate) {
        let (expected, observed) = (widen(expected_bits), widen(observed_bits));
        if !expected.is_finite() || !observed.is_finite() {
            nonfinite += 1;
            continue;
        }
        let error = (observed - expected).abs();
        differing += usize::from(error != 0.0);
        let ulp = ulp_distance(expected_bits, observed_bits);
        max_ulp = max_ulp.max(ulp);
        ulp_histogram[ulp.min(3) as usize] += 1;
        let steps = error / bf16_step(expected.abs().max(reference_rms));
        max_steps = max_steps.max(steps);
        over_limit += usize::from(steps > MAX_STEP_LIMIT);
        max_abs = max_abs.max(error);
        sum_abs += error;
    }
    let mean_abs = sum_abs / count;
    let mean_relative = mean_abs / reference_rms;
    json!({
        "values": reference.len(),
        "differing_values": differing,
        "nonfinite_values": nonfinite,
        "max_abs": max_abs,
        "max_bf16_ulp": max_ulp,
        "bf16_ulp_histogram_0_1_2_3plus": ulp_histogram,
        "max_steps_at_max_abs_or_rms": max_steps,
        "values_over_step_limit": over_limit,
        "mean_abs": mean_abs,
        "reference_rms": reference_rms,
        "mean_abs_over_reference_rms": mean_relative,
        "passed": nonfinite == 0
            && reference_rms > 0.0
            && mean_relative <= MEAN_RELATIVE_LIMIT
            && over_limit == 0,
    })
}

/// One BF16 step (8 significand bits) at magnitude `x` > 0.
fn bf16_step(x: f64) -> f64 {
    2_f64.powi(x.log2().floor() as i32 - 7)
}

/// Distance between two finite BF16 values in representable steps (signed zeros equal).
fn ulp_distance(a: u16, b: u16) -> u32 {
    let ordinal = |bits: u16| {
        let magnitude = i32::from(bits & 0x7fff);
        if bits & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    ordinal(a).abs_diff(ordinal(b))
}

#[cfg(test)]
mod tests {
    use super::{bf16, compare, ulp_distance, widen};

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(-2.0), 0xc000);
        assert_eq!(widen(bf16(0.5)), 0.5);
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
    }

    #[test]
    fn identical_caches_pass_and_large_errors_fail() {
        let reference = [bf16(1.0), bf16(-1.0), bf16(0.5), bf16(2.0)];
        assert_eq!(compare(&reference, &reference)["passed"], true);
        let shifted = [bf16(1.5), bf16(-1.0), bf16(0.5), bf16(2.0)];
        assert_eq!(compare(&reference, &shifted)["passed"], false);
        assert_eq!(compare(&reference, &reference[..3])["passed"], false);
    }

    #[test]
    fn bf16_steps_bound_each_value() {
        assert_eq!(ulp_distance(bf16(8.0), bf16(8.0625)), 1);
        assert_eq!(ulp_distance(0x0000, 0x8000), 0);
        assert_eq!(ulp_distance(0x0001, 0x8001), 2);
        // One differing value among many keeps the mean bound satisfied, so only the
        // per-value step bound decides the result.
        let reference = vec![bf16(8.0); 64];
        let mut one_step = reference.clone();
        one_step[0] = bf16(8.0625);
        let result = compare(&reference, &one_step);
        assert_eq!(result["passed"], true);
        assert_eq!(result["max_bf16_ulp"], 1);
        let mut three_steps = reference.clone();
        three_steps[0] = bf16(8.1875);
        let result = compare(&reference, &three_steps);
        assert_eq!(result["passed"], false);
        assert_eq!(result["max_bf16_ulp"], 3);
        // A sign flip near zero is many ordinal steps but within one step of the RMS scale.
        let mut near_zero = reference.clone();
        near_zero[1] = bf16(1e-4);
        let mut flipped = near_zero.clone();
        flipped[1] = bf16(-1e-4);
        let result = compare(&near_zero, &flipped);
        assert!(result["max_bf16_ulp"].as_u64().unwrap() > 1000);
        assert_eq!(result["passed"], true);
    }
}
