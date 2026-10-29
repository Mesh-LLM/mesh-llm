//! Explicit GPU operator only; never installed in target decode/verify dispatch.
use super::driver::{Buffer, Context, Function, Module};
use crate::kernels::canonical_fp8_rows::{self as candidate, reference as oracle};
use anyhow::{Result, ensure};
use oracle::{Fixture, Pattern};
use serde_json::{Value, json};
use std::ffi::c_void;

#[path = "canonical_fp8_rows_timing.rs"]
mod timing;

const GUARD: usize = 256; // Preserves vector-load alignment at every rebased pointer.
const UNUSED_ROWS: usize = 6;

#[derive(Clone, Copy, Debug)]
enum Variant {
    TokenRows,
    Shared,
    SharedR80,
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "canonical FP8 check requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let ordinary = module.function(candidate::CONTROL)?;
    let lifted = module.function(candidate::KERNEL)?;
    let shared = module.function(candidate::SHARED_KERNEL)?;
    let shared_r80 = module.function(candidate::SHARED_KERNEL_R80)?;
    let mut cases = Vec::new();
    for k in [256, 512, 5120, 6144, 17408] {
        for n in [1, 2, 15, 16, 17, 31, 33] {
            for tokens in 1..=5 {
                for pattern in [
                    Pattern::RandomFinite,
                    Pattern::Cancellation,
                    Pattern::Bf16Boundary,
                ] {
                    for (variant, candidate) in [
                        (Variant::TokenRows, &lifted),
                        (Variant::Shared, &shared),
                        (Variant::SharedR80, &shared_r80),
                    ] {
                        cases.push(case(
                            &ctx,
                            [&ordinary, candidate],
                            variant,
                            Fixture::new(n, k, tokens, pattern),
                            pattern,
                        )?);
                    }
                }
            }
        }
    }
    // Full GPU comparison at real channel counts; only 17 CPU dots per token.
    for n in [6144, 10240] {
        for tokens in 1..=5 {
            let pattern = Pattern::RandomFinite;
            for (variant, candidate) in [
                (Variant::TokenRows, &lifted),
                (Variant::Shared, &shared),
                (Variant::SharedR80, &shared_r80),
            ] {
                cases.push(case(
                    &ctx,
                    [&ordinary, candidate],
                    variant,
                    Fixture::new(n, 5120, tokens, pattern),
                    pattern,
                )?);
            }
        }
    }
    Ok(json!({
        "kind":"canonical-fp8-rows-check", "inactive_default":true,
        "classification":"EXACT candidate against ordinary fp8_a16_decode; GPU qualification required",
        "device":ctx.info(), "jit_log":module.jit_log(),
        "ordinary_kernel":candidate::CONTROL, "candidate_kernel":candidate::KERNEL,
        "ordinary_resources":ordinary.resources()?, "candidate_resources":lifted.resources()?,
        "shared_kernel":candidate::SHARED_KERNEL, "shared_resources":shared.resources()?,
        "shared_r80_kernel":candidate::SHARED_KERNEL_R80, "shared_r80_resources":shared_r80.resources()?,
        "block":[candidate::THREADS,1,1], "dynamic_shared_bytes":0,
        "guard_bytes_each_side":GUARD, "allocated_output_rows":UNUSED_ROWS,
        "case_count":cases.len(), "all_passed":cases.iter().all(|c| c["all_passed"] == true),
        "cases":cases,
        "timing":timing::run(&ctx, &module)?,
        "scope":"synthetic operator only; no runtime identity, performance, or sanitizer qualification"
    }))
}

struct Guarded<'a> {
    buffer: Buffer<'a>,
    original: Vec<u8>,
}

impl<'a> Guarded<'a> {
    fn new(ctx: &'a Context, payload: &[u8], poison: u8) -> Result<Self> {
        let mut original = vec![poison; payload.len() + 2 * GUARD];
        original[GUARD..GUARD + payload.len()].copy_from_slice(payload);
        let buffer = Buffer::new(ctx, original.len())?;
        buffer.upload(&original)?;
        Ok(Self { buffer, original })
    }

    fn pointer(&self) -> u64 {
        self.buffer.pointer() + GUARD as u64
    }

    fn read(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; self.original.len()];
        self.buffer.download(&mut bytes)?;
        Ok(bytes)
    }

    fn unchanged(&self) -> Result<bool> {
        Ok(self.read()? == self.original)
    }

    fn outside_active(&self, bytes: &[u8], active: usize) -> bool {
        bytes[..GUARD] == self.original[..GUARD]
            && bytes[GUARD + active..] == self.original[GUARD + active..]
    }
}

fn words(input: &[u16]) -> Vec<u8> {
    input.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Planes {
    values: Vec<u16>,
    raw: Vec<f32>,
    guards: bool,
    inputs_unchanged: bool,
}

fn launch(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    fixture: &Fixture,
    candidate_variant: Option<Variant>,
    poison: u8,
) -> Result<Planes> {
    let Fixture { n, k, tokens, .. } = fixture;
    let grid = candidate::geometry(*n, *k, *tokens)?;
    let mut input_bytes = vec![poison; UNUSED_ROWS * k * 2];
    input_bytes[..tokens * k * 2].copy_from_slice(&words(&fixture.input));
    let input = Guarded::new(ctx, &input_bytes, poison)?;
    let weights = Guarded::new(ctx, &fixture.weight, poison)?;
    let scales = Guarded::new(ctx, &words(&fixture.scale), poison)?;
    let values = Guarded::new(ctx, &vec![poison; UNUSED_ROWS * n * 2], poison)?;
    let raw = Guarded::new(ctx, &vec![poison; UNUSED_ROWS * n * 4], poison)?;
    // Control is deliberately separate ordinary M1 launches, not a CPU copy or
    // a second invocation of the candidate. This diagnostic loop is not runtime dispatch.
    let lifted = candidate_variant.is_some();
    let launches = if lifted { 1 } else { *tokens };
    for token in 0..launches {
        let mut pointers = [
            input.pointer() + u64::try_from(token * k * 2)?,
            weights.pointer(),
            scales.pointer(),
            values.pointer() + u64::try_from(token * n * 2)?,
            raw.pointer() + u64::try_from(token * n * 4)?,
        ];
        let mut dimensions = [
            u32::try_from(*n)?,
            u32::try_from(*k)?,
            u32::try_from(*tokens)?,
        ];
        let count = if lifted { 3 } else { 2 };
        let mut args = pointers
            .iter_mut()
            .map(|v| std::ptr::from_mut(v).cast::<c_void>())
            .chain(
                dimensions[..count]
                    .iter_mut()
                    .map(|v| std::ptr::from_mut(v).cast::<c_void>()),
            )
            .collect::<Vec<_>>();
        // SAFETY: Guarded aligned allocations cover each dense ABI plane; pointers
        // and scalar storage live through launch, buffers through synchronization.
        // One extra X/Y CTA exercises warp/channel and inactive-token early exits.
        unsafe {
            functions[usize::from(lifted)].launch(
                [
                    grid[0] + 1,
                    match candidate_variant {
                        Some(Variant::TokenRows) => grid[1] + 1,
                        Some(Variant::Shared | Variant::SharedR80) | None => 1,
                    },
                    1,
                ],
                [candidate::THREADS, 1, 1],
                0,
                &mut args,
            )?;
        }
    }
    ctx.synchronize()?;
    let vb = values.read()?;
    let rb = raw.read()?;
    let count = tokens * n;
    Ok(Planes {
        values: vb[GUARD..GUARD + count * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect(),
        raw: rb[GUARD..GUARD + count * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        guards: values.outside_active(&vb, count * 2) && raw.outside_active(&rb, count * 4),
        inputs_unchanged: input.unchanged()? && weights.unchanged()? && scales.unchanged()?,
    })
}

fn case(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    variant: Variant,
    mut fixture: Fixture,
    pattern: Pattern,
) -> Result<Value> {
    let mut variants = Vec::new();
    let mut previous: Option<Planes> = None;
    for (reverse, poison) in [(false, 0xff), (true, 0xa5)] {
        if reverse {
            let original = fixture.input.clone();
            for t in 0..fixture.tokens {
                fixture.input[t * fixture.k..(t + 1) * fixture.k].copy_from_slice(
                    &original
                        [(fixture.tokens - 1 - t) * fixture.k..(fixture.tokens - t) * fixture.k],
                );
            }
        }
        let control = launch(ctx, functions, &fixture, None, poison)?;
        let actual = launch(ctx, functions, &fixture, Some(variant), poison)?;
        let mut rows = Vec::new();
        for t in 0..fixture.tokens {
            rows.push(compare_row(
                &fixture,
                t,
                &control,
                &actual,
                previous.as_ref(),
            )?);
        }
        let intact = actual.guards && control.guards;
        let immutable = actual.inputs_unchanged && control.inputs_unchanged;
        let poison16 = u16::from_le_bytes([poison; 2]);
        let poison32 = u32::from_le_bytes([poison; 4]);
        let unwritten = [&actual, &control]
            .into_iter()
            .map(|p| {
                p.values.iter().filter(|&&v| v == poison16).count()
                    + p.raw.iter().filter(|v| v.to_bits() == poison32).count()
            })
            .sum::<usize>();
        let passed =
            intact && immutable && unwritten == 0 && rows.iter().all(|r| r["passed"] == true);
        variants.push(json!({"reversed_tokens":reverse,"poison_byte":poison,
            "guards_and_unused_rows_intact":intact,"inputs_unchanged":immutable,
            "unwritten_words":unwritten,
            "ordinary_launches":fixture.tokens,"candidate_launches":1,
            "candidate_ctas":(fixture.n.div_ceil(16)+1)*match variant {Variant::TokenRows => fixture.tokens+1, Variant::Shared | Variant::SharedR80 => 1},
            "ordinary_ctas":(fixture.n.div_ceil(16)+1)*fixture.tokens,
            "rows":rows,"all_passed":passed}));
        previous = Some(actual);
    }
    Ok(
        json!({"candidate":format!("{variant:?}"),"n":fixture.n,"k":fixture.k,"tokens":fixture.tokens,
        "pattern":format!("{pattern:?}"),"variants":variants,
        "all_passed":variants.iter().all(|v|v["all_passed"]==true)}),
    )
}

fn compare_row(
    f: &Fixture,
    t: usize,
    control: &Planes,
    actual: &Planes,
    previous: Option<&Planes>,
) -> Result<Value> {
    let range = t * f.n..(t + 1) * f.n;
    let bf16_mismatches = range
        .clone()
        .filter(|&i| actual.values[i] != control.values[i])
        .count();
    let raw_mismatches = range
        .clone()
        .filter(|&i| actual.raw[i].to_bits() != control.raw[i].to_bits())
        .count();
    let finite = range.clone().all(|i| {
        actual.raw[i].is_finite()
            && oracle::bf16(actual.values[i]).is_finite()
            && control.raw[i].is_finite()
            && oracle::bf16(control.values[i]).is_finite()
    });
    let rne = range.clone().all(|i| {
        actual.values[i] == oracle::round_bf16(actual.raw[i])
            && control.values[i] == oracle::round_bf16(control.raw[i])
    });
    let permutation = previous.is_none_or(|p| {
        (0..f.n).all(|c| {
            let old = (f.tokens - 1 - t) * f.n + c;
            actual.values[t * f.n + c] == p.values[old]
                && actual.raw[t * f.n + c].to_bits() == p.raw[old].to_bits()
        })
    });
    let channels = f.sampled_channels();
    let relative = oracle::relative_bound(f.k)?;
    let (mut failures, mut max_error, mut worst_ratio) = (0, 0.0_f64, 0.0_f64);
    for &c in &channels {
        let dot = f.dot(t, c)?;
        let bound = relative * dot.absolute;
        for value in [actual.raw[t * f.n + c], control.raw[t * f.n + c]] {
            let error = (f64::from(value) - dot.value).abs();
            failures += usize::from(!error.is_finite() || error > bound);
            max_error = max_error.max(error);
            worst_ratio = worst_ratio.max(if error == 0.0 { 0.0 } else { error / bound });
        }
    }
    let passed = bf16_mismatches == 0
        && raw_mismatches == 0
        && finite
        && rne
        && permutation
        && failures == 0;
    Ok(
        json!({"token":t,"compared_channels":f.n,"raw_bit_mismatches":raw_mismatches,
        "bf16_bit_mismatches":bf16_mismatches,"finite":finite,"bf16_rne":rne,
        "permutation_and_unused_suffix_invariant":permutation,
        "oracle_channels":channels,"oracle_values_checked":channels.len()*2,
        "oracle_over_bound":failures,"relative_bound":relative,
        "max_oracle_error":max_error,"worst_error_over_bound":worst_ratio,"passed":passed}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_when_one_raw_bit_changes_below_bf16_resolution() {
        // Given a valid boundary dot and a candidate differing in one FP32 bit.
        let f = Fixture::new(1, 256, 1, Pattern::Bf16Boundary);
        let value = f.dot(0, 0).unwrap().value as f32;
        let control = Planes {
            values: vec![oracle::round_bf16(value)],
            raw: vec![value],
            guards: true,
            inputs_unchanged: true,
        };
        let actual = Planes {
            values: control.values.clone(),
            raw: vec![f32::from_bits(value.to_bits() + 1)],
            guards: true,
            inputs_unchanged: true,
        };
        // When both independent tolerance and exact-control checks are evaluated.
        let report = compare_row(&f, 0, &control, &actual, None).unwrap();
        // Then tolerance cannot waive a single differing raw bit.
        assert_eq!(report["oracle_over_bound"], 0);
        assert_eq!(report["raw_bit_mismatches"], 1);
        assert_eq!(report["passed"], false);
    }

    #[test]
    fn comparison_when_bf16_changes_but_raw_is_identical() {
        // Given the same raw dot and a corrupted rounded output.
        let f = Fixture::new(1, 256, 1, Pattern::Bf16Boundary);
        let value = f.dot(0, 0).unwrap().value as f32;
        let control = Planes {
            values: vec![oracle::round_bf16(value)],
            raw: vec![value],
            guards: true,
            inputs_unchanged: true,
        };
        let actual = Planes {
            values: vec![control.values[0] ^ 1],
            raw: vec![value],
            guards: true,
            inputs_unchanged: true,
        };
        // When comparing the row, then the rounded plane independently fails.
        let report = compare_row(&f, 0, &control, &actual, None).unwrap();
        assert_eq!(report["raw_bit_mismatches"], 0);
        assert_eq!(report["bf16_bit_mismatches"], 1);
        assert_eq!(report["passed"], false);
    }
}
