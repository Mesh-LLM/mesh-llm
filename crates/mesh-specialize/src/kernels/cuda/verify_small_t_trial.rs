//! Standalone FP64 oracle check of the stream verify small-T projection kernels
//! (`kernels/nvptx/a16_verify/{fp8,nvfp4,simt}.rs`).
//!
//! Synthetic, deterministic operands at each entry's real K, multi-CTA N (the last CTA
//! included; every entry requires whole CTAs), and every token count 2..=5 the entry
//! serves. Each case is launched twice into freshly poisoned output planes.
//!
//! Error bound (per output, against the independent FP64 oracle
//! `stream_verify_small_t_reference`): the kernels form every product exactly (BF16 x
//! E4M3 or BF16 x (E2M1 x E4M3) fits in FP32) and only rounding of additions and the
//! final scale multiply contributes. A recursive FP32 sum in which no term passes through
//! more than `c` rounded operations satisfies `|fl(s) - s| <= gamma(c) * sum|terms|`,
//! `gamma(c) = c u / (1 - c u)` (Higham, Accuracy and Stability, 2nd ed., 4.2-4.3); using
//! `u = eps_f32 = 2^-23` instead of 2^-24 also covers an MMA accumulator that truncates.
//! `c` per schedule:
//! - sliced-K, `W` K warps: `K / W` (each warp's MMA chain, an m16n8k16 counted as 16
//!   sequential additions) `+ W / 2` (split-K reduction) `+ 1` (scale or alpha);
//! - SIMT: `K / 32` (one FMA chain per lane) `+ 1` (`add_rn(0, chain)`) `+ 5` (warp
//!   shuffle tree) `+ 1` (scale).
//!
//! The oracle's own FP64 summation adds `K * 2^-52` relative. The check is
//! `|raw - oracle| <= (gamma(c) + K * 2^-52) * |scale| * sum_j |a_j w_j|`. SwiGLU has no raw
//! plane; its BF16 output is bounded by propagating both projection bounds through SiLU
//! (slope <= 1.1) and the product, then adding the BF16 half-ulp (`bound::swiglu`).
//! Plain entries must also store BF16 equal to the RNE of their raw value, every value
//! must be finite, no output word may keep its poison, no guard word past the outputs may
//! change, and the two launches must be bitwise identical.

mod bound;
pub(super) mod fixture;
pub(super) mod launch;

use super::driver::{Context, Module};
use crate::{
    entry_reference::{bf16_to_f32, round_bf16},
    stream_verify_small_t_reference::{self as reference, Dot, Fp8Projection, Shape},
};
use anyhow::{Result, ensure};
use fixture::Stream;
use launch::{Launch, Planes};
use serde_json::{Value, json};

const DOWN_ALPHA: f32 = 1.0 / 128.0;
const GATE_ALPHA: f32 = 1.0 / 64.0;
const UP_ALPHA: f32 = 1.0 / 32.0;

/// How one output's FP32 value is accumulated; sets the bound's operation count.
#[derive(Clone, Copy)]
enum Accumulation {
    SlicedK { warps: usize },
    Simt,
}

#[derive(Clone, Copy)]
enum Family {
    Fp8,
    Nvfp4Down,
    Nvfp4Swiglu,
}

/// One device entry and its documented launch contract.
#[derive(Clone, Copy)]
struct Entry {
    name: &'static str,
    family: Family,
    threads: u32,
    rows_per_cta: usize,
    accumulation: Accumulation,
    /// Admitted `(K, N, token counts)` exercised by this check.
    shapes: Shapes,
    /// Dynamic shared bytes (0: the entry declares static shared).
    shared: u32,
}

type Shapes = &'static [(usize, usize, &'static [usize])];

const SLICED_TOKENS: &[usize] = &[2, 3, 4, 5];

/// FP8 SIMT entry: 8 row warps (256 threads), `rows` output rows per CTA.
const fn simt(name: &'static str, rows: usize, shapes: Shapes) -> Entry {
    Entry {
        name,
        family: Family::Fp8,
        threads: 256,
        rows_per_cta: rows,
        accumulation: Accumulation::Simt,
        shapes,
        shared: 0,
    }
}

/// FP8 prefill sliced-K instance (`fp8_sliced.rs`): `warps * 32` threads, 16 rows per CTA.
const fn sliced(name: &'static str, warps: usize, shared: u32, shapes: Shapes) -> Entry {
    Entry {
        name,
        family: Family::Fp8,
        threads: warps as u32 * 32,
        rows_per_cta: 16,
        accumulation: Accumulation::SlicedK { warps },
        shapes,
        shared,
    }
}

const ENTRIES: [Entry; 17] = [
    sliced(
        "fp8_a16_sliced_t8_w4s1",
        4,
        8_192,
        &[(5120, 48, &[1, 6, 8])],
    ),
    sliced(
        "fp8_a16_sliced_t16_w4s1",
        4,
        12_288,
        &[
            (5120, 48, &[6, 9, 11, 16]),
            (5120, 10_240, &[6, 7, 8, 9, 10]),
            (5120, 6144, &[6, 7, 8, 9, 10]),
        ],
    ),
    sliced(
        "fp8_a16_sliced_t16_w8s2",
        8,
        49_152,
        &[(6144, 48, &[6, 13, 16]), (17_408, 48, &[9, 16])],
    ),
    sliced(
        "fp8_a16_sliced_t16_w4s2",
        4,
        24_576,
        &[(6144, 48, &[1, 16])],
    ),
    sliced(
        "fp8_a16_sliced_t32_w8s1",
        8,
        40_960,
        &[(17_408, 48, &[17, 24, 32])],
    ),
    Entry {
        name: "fp8_a16_small_t_w16s1",
        family: Family::Fp8,
        threads: 512,
        rows_per_cta: 16,
        accumulation: Accumulation::SlicedK { warps: 16 },
        shapes: &[(5120, 48, SLICED_TOKENS)],
        shared: 0,
    },
    Entry {
        name: "fp8_a16_small_t_w8s2",
        family: Family::Fp8,
        threads: 256,
        rows_per_cta: 16,
        accumulation: Accumulation::SlicedK { warps: 8 },
        shapes: &[(6144, 48, SLICED_TOKENS), (17_408, 48, SLICED_TOKENS)],
        shared: 0,
    },
    Entry {
        name: "nvfp4_a16_small_t_w4s2",
        family: Family::Nvfp4Down,
        threads: 128,
        rows_per_cta: 16,
        accumulation: Accumulation::SlicedK { warps: 4 },
        shapes: &[(17_408, 48, SLICED_TOKENS)],
        shared: 0,
    },
    Entry {
        name: "nvfp4_swiglu_small_t_w8s2",
        family: Family::Nvfp4Swiglu,
        threads: 256,
        rows_per_cta: 8,
        accumulation: Accumulation::SlicedK { warps: 8 },
        shapes: &[(5120, 24, SLICED_TOKENS)],
        shared: 0,
    },
    simt("fp8_a16_simt_r2v16s_t2", 16, &[(5120, 48, &[2])]),
    simt("fp8_a16_simt_r2v16s_t3", 16, &[(5120, 48, &[3])]),
    simt("fp8_a16_simt_r2v16s_t4", 16, &[(5120, 48, &[4])]),
    simt("fp8_a16_simt_r2v16p_t2", 16, &[(5120, 48, &[2])]),
    simt("fp8_a16_simt_r2v8p_t4", 16, &[(5120, 48, &[4])]),
    simt(
        "fp8_a16_simt_r1v16p_t2",
        8,
        &[(6144, 24, &[2]), (17_408, 24, &[2])],
    ),
    simt(
        "fp8_a16_simt_r1v16p_t3",
        8,
        &[(6144, 24, &[3]), (17_408, 24, &[3])],
    ),
    simt(
        "fp8_a16_simt_r1v16p_t4",
        8,
        &[(6144, 24, &[4]), (17_408, 24, &[4])],
    ),
];

struct Case {
    entry: Entry,
    shape: Shape,
    seed: u64,
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let context = Context::new(device)?;
    let info = context.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "verify small-T probe requires SM120"
    );
    let module = Module::load(&context, ptx)?;
    let cases = cases()
        .iter()
        .map(|case| check(&context, &module, case))
        .collect::<Result<Vec<_>>>()?;
    let resources = ENTRIES
        .iter()
        .map(|entry| {
            let resources = module.function(entry.name)?.resources()?;
            Ok((entry.name.to_owned(), json!(resources)))
        })
        .collect::<Result<serde_json::Map<_, _>>>()?;
    let all_passed = cases.iter().all(|case| case["passed"] == true);
    Ok(json!({
        "all_passed": all_passed,
        "kind": "verify-small-t-probe",
        "device": info,
        "resources": resources,
        "bound": {
            "formula": "|raw - oracle| <= (gamma(c) + K * 2^-52) * |scale| * sum_j |a_j * w_j|, gamma(c) = c * eps / (1 - c * eps), eps = 2^-23",
            "c_sliced_k": "K / W + W / 2 + 1 (W = K warps; one m16n8k16 counted as 16 additions)",
            "c_simt": "K / 32 + 7 (lane FMA chain, add to zero, 5 shuffle adds, scale)",
            "swiglu": "projection bounds propagated through SiLU (slope <= 1.1) and the FP32 product, plus the BF16 half-ulp 2^-8 * (|value| + E) and one FP32 minimum normal",
        },
        "cases": cases,
        "scope": "synthetic deterministic operands at the admitted K and multi-CTA N; FP64 oracle from decoded operands; poisoned outputs, guard words, BF16 == RNE(raw), finite, two bitwise-identical launches; not model accuracy or timing",
    }))
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut seed = 0x5eed_0000_u64;
    for entry in ENTRIES {
        for &(k, n, tokens) in entry.shapes {
            for &count in tokens {
                seed += 1;
                cases.push(Case {
                    entry,
                    shape: Shape {
                        n,
                        k,
                        tokens: count,
                    },
                    seed,
                });
            }
        }
    }
    cases
}

fn check(context: &Context, module: &Module<'_>, case: &Case) -> Result<Value> {
    let Shape { n, k, tokens } = case.shape;
    ensure!(
        n.is_multiple_of(case.entry.rows_per_cta),
        "{} needs whole CTAs",
        case.entry.name
    );
    let dims = [u32::try_from(n)?, u32::try_from(k)?, u32::try_from(tokens)?];
    let mut stream = Stream::new(case.seed);
    let activations = stream.activations(tokens * k);
    let input = bytes(&activations);
    let launch_with = |inputs: &[&[u8]], raw: bool, scalars: &[u32]| -> Result<[Planes; 2]> {
        let launch = Launch {
            kernel: case.entry.name,
            grid: u32::try_from(n / case.entry.rows_per_cta)?,
            threads: case.entry.threads,
            inputs,
            outputs: tokens * n,
            raw,
            scalars,
            shared: case.entry.shared,
        };
        Ok([
            launch::run(context, module, &launch)?,
            launch::run(context, module, &launch)?,
        ])
    };
    match case.entry.family {
        Family::Fp8 => {
            let weight = stream.e4m3_weights(n * k);
            let scale = stream.bf16_scales(n);
            let expected = reference::fp8_projection(&Fp8Projection {
                input: &activations,
                weight: &weight,
                scale: &scale,
                shape: case.shape,
            })?;
            let scale_bytes = bytes(&scale);
            let inputs: [&[u8]; 3] = [&input, &weight, &scale_bytes];
            let planes = launch_with(&inputs, true, &dims)?;
            judge_plain(case, &expected, &planes)
        }
        Family::Nvfp4Down => {
            let matrix = stream.nvfp4_matrix([n, k], DOWN_ALPHA);
            let expected =
                reference::nvfp4_projection(&matrix.projection(&activations, case.shape))?;
            let scalars = [dims[0], dims[1], dims[2], DOWN_ALPHA.to_bits()];
            let scales = matrix.swizzled_scales([n, k]);
            let inputs: [&[u8]; 3] = [&input, &matrix.codes, &scales];
            let planes = launch_with(&inputs, true, &scalars)?;
            judge_plain(case, &expected, &planes)
        }
        Family::Nvfp4Swiglu => {
            let gate = stream.nvfp4_matrix([n, k], GATE_ALPHA);
            let up = stream.nvfp4_matrix([n, k], UP_ALPHA);
            let gate_dots =
                reference::nvfp4_projection(&gate.projection(&activations, case.shape))?;
            let up_dots = reference::nvfp4_projection(&up.projection(&activations, case.shape))?;
            let alphas = [GATE_ALPHA.to_bits(), UP_ALPHA.to_bits()];
            let scalars = [dims[0], dims[1], dims[2], alphas[0], alphas[1]];
            let (gate_scales, up_scales) =
                (gate.swizzled_scales([n, k]), up.swizzled_scales([n, k]));
            let inputs: [&[u8]; 5] = [&input, &gate.codes, &gate_scales, &up.codes, &up_scales];
            let planes = launch_with(&inputs, false, &scalars)?;
            judge_swiglu(case, [&gate_dots, &up_dots], &planes)
        }
    }
}

/// Bound comparison of one case's first launch.
struct Comparison {
    relative: f64,
    summary: bound::Summary,
    /// Plain entries only: every BF16 word equals RNE of its raw value.
    bf16_matches_raw: Option<bool>,
}

/// Plain entries: raw FP32 against the oracle, BF16 equal to RNE(raw).
fn judge_plain(case: &Case, expected: &[Dot], planes: &[Planes; 2]) -> Result<Value> {
    let first = &planes[0];
    ensure!(
        expected.len() == first.raw.len(),
        "oracle and raw extents differ"
    );
    let relative = bound::relative(case.entry.accumulation, case.shape.k)?;
    let errors = expected.iter().zip(&first.raw).map(|(&dot, &raw)| {
        let (value, limit) = bound::projection(dot, relative);
        ((f64::from(raw) - value).abs(), limit)
    });
    let bf16_matches_raw = first
        .values
        .iter()
        .zip(&first.raw)
        .all(|(&word, &raw)| word == round_bf16(raw));
    let comparison = Comparison {
        relative,
        summary: bound::summarize(errors),
        bf16_matches_raw: Some(bf16_matches_raw),
    };
    Ok(verdict(case, &comparison, planes))
}

/// Fused SwiGLU: BF16 output against the propagated gate/up bound.
fn judge_swiglu(case: &Case, [gate, up]: [&[Dot]; 2], planes: &[Planes; 2]) -> Result<Value> {
    let first = &planes[0];
    ensure!(
        gate.len() == first.values.len() && up.len() == first.values.len(),
        "oracle and output extents differ"
    );
    let relative = bound::relative(case.entry.accumulation, case.shape.k)?;
    let errors = gate
        .iter()
        .zip(up)
        .zip(&first.values)
        .map(|((&g, &u), &word)| {
            let (value, limit) = bound::swiglu(g, u, relative);
            ((f64::from(bf16_to_f32(word)) - value).abs(), limit)
        });
    let comparison = Comparison {
        relative,
        summary: bound::summarize(errors),
        bf16_matches_raw: None,
    };
    Ok(verdict(case, &comparison, planes))
}

fn verdict(case: &Case, comparison: &Comparison, [first, second]: &[Planes; 2]) -> Value {
    let Comparison {
        relative,
        summary,
        bf16_matches_raw,
    } = comparison;
    let finite = first.raw.iter().all(|v| v.is_finite())
        && first.values.iter().all(|&w| bf16_to_f32(w).is_finite());
    let repeat = first.values == second.values && bits(&first.raw) == bits(&second.raw);
    let unwritten = first.unwritten() + second.unwritten();
    let guard_intact = first.guard_intact && second.guard_intact;
    let passed = summary.within
        && finite
        && repeat
        && unwritten == 0
        && guard_intact
        && bf16_matches_raw.unwrap_or(true);
    let Shape { n, k, tokens } = case.shape;
    json!({
        "kernel": case.entry.name,
        "n": n,
        "k": k,
        "tokens": tokens,
        "ctas": n / case.entry.rows_per_cta,
        "compared": match case.entry.family {
            Family::Fp8 | Family::Nvfp4Down => "raw_fp32",
            Family::Nvfp4Swiglu => "bf16_output",
        },
        "c": case.entry.accumulation.depth(k),
        "relative_bound": relative,
        "max_error": summary.max_error,
        "bound": summary.max_bound,
        "worst_error_over_bound": summary.worst_ratio,
        "within_bound": summary.within,
        "bf16_matches_raw_rne": bf16_matches_raw,
        "finite": finite,
        "unwritten_words": unwritten,
        "guard_intact": guard_intact,
        "repeat_bit_identical": repeat,
        "passed": passed,
    })
}

fn bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
