//! Synthetic standalone comparison only. No production target dispatch.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::kernels::canonical_fp8_add_rows::{self as candidate, Policy, reference as oracle};
use anyhow::{Result, ensure};
use oracle::{Fixture, Pattern};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 256;
const ROWS: usize = 6;
mod shared;
pub(crate) use shared::run as run_shared;

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut cases = Vec::new();
    let mut resources = Vec::new();
    for policy in [Policy::Dynamic, Policy::Static6144, Policy::Static17408] {
        let symbols = policy.symbols();
        let control = module.function(symbols[0])?;
        let lifted = module.function(symbols[1])?;
        for function in [&control, &lifted] {
            let resource = function.resources()?;
            ensure!(
                resource.max_threads_per_block >= 256,
                "insufficient block capacity"
            );
            ensure!(
                resource.local_bytes == 0 && resource.static_shared_bytes == 0,
                "canonical add requires zero local and shared bytes"
            );
        }
        resources.push(json!({"policy":format!("{policy:?}"),"ordinary_symbol":symbols[0],
            "candidate_symbol":symbols[1],"ordinary":control.resources()?,"candidate":lifted.resources()?}));
        let ks: &[usize] = match policy {
            Policy::Dynamic => &[256, 6144, 17408],
            Policy::Static6144 => &[6144],
            Policy::Static17408 => &[17408],
        };
        let ns: &[usize] = if policy == Policy::Dynamic {
            &[1, 15, 16, 17, 33]
        } else {
            &[16, 32]
        };
        for &k in ks {
            for &n in ns {
                for tokens in 1..=5 {
                    for pattern in [
                        Pattern::RandomFinite,
                        Pattern::Cancellation,
                        Pattern::Bf16Boundary,
                    ] {
                        cases.push(case(
                            &ctx,
                            [&control, &lifted],
                            policy,
                            Fixture::new(n, k, tokens, pattern),
                            pattern,
                        )?);
                    }
                }
            }
            if k != 256 {
                for tokens in [1, 3, 5] {
                    cases.push(case(
                        &ctx,
                        [&control, &lifted],
                        policy,
                        Fixture::new(5120, k, tokens, Pattern::RandomFinite),
                        Pattern::RandomFinite,
                    )?);
                }
            }
        }
    }
    Ok(
        json!({"kind":"canonical-fp8-add-rows-check","inactive_default":true,
        "scope":"synthetic operator, not model throughput or quality",
        "device":ctx.info(),"jit_log":module.jit_log(),"resources":resources,
        "block":[256,1,1],"dynamic_shared_bytes":0,"guard_bytes_each_side":GUARD,
        "allocated_rows":ROWS,"case_count":cases.len(),
        "all_passed":!cases.is_empty() && cases.iter().all(|c|c["all_passed"]==true),
        "cases":cases,"verify_epilogue_timing":"not applicable: existing fused verify down-add is NVFP4, not FP8"}),
    )
}

struct Guarded<'a> {
    buffer: Buffer<'a>,
    original: Vec<u8>,
}
impl<'a> Guarded<'a> {
    fn new(ctx: &'a Context, payload: &[u8], poison: u8) -> Result<Self> {
        let mut original = vec![poison; payload.len() + GUARD * 2];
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
    fn outside(&self, bytes: &[u8], active: usize) -> bool {
        bytes[..GUARD] == self.original[..GUARD]
            && bytes[GUARD + active..] == self.original[GUARD + active..]
    }
}
fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Output {
    values: Vec<u16>,
    intact: bool,
    milliseconds: Option<f32>,
}

struct Launch<'a, 'm, 'ctx> {
    function: &'a Function<'m, 'ctx>,
    pointers: [u64; 5],
    dimensions: [u32; 3],
    grid: [u32; 3],
    lifted: bool,
}

impl Launch<'_, '_, '_> {
    fn enqueue(&self) -> Result<()> {
        let count = if self.lifted { 1 } else { self.dimensions[2] };
        for t in 0..count {
            let mut pointers = self.pointers;
            pointers[0] += u64::from(t) * u64::from(self.dimensions[1]) * 2;
            for i in [3, 4] {
                pointers[i] += u64::from(t) * u64::from(self.dimensions[0]) * 2;
            }
            let mut dimensions = self.dimensions;
            let scalars = if self.lifted { 3 } else { 2 };
            let mut args = [std::ptr::null_mut::<c_void>(); 8];
            for (slot, pointer) in args[..5].iter_mut().zip(&mut pointers) {
                *slot = std::ptr::from_mut(pointer).cast::<c_void>();
            }
            for (slot, scalar) in args[5..5 + scalars].iter_mut().zip(&mut dimensions) {
                *slot = std::ptr::from_mut(scalar).cast::<c_void>();
            }
            // SAFETY: Caller retains aligned guarded planes through synchronization;
            // scalar layout is five u64 pointers, N/K u32 and candidate-only T u32.
            unsafe {
                self.function.launch(
                    self.grid,
                    [candidate::THREADS, 1, 1],
                    0,
                    &mut args[..5 + scalars],
                )?;
            }
        }
        Ok(())
    }
}

fn launch(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    f: &Fixture,
    policy: Policy,
    lifted: bool,
    alias: bool,
    poison: u8,
) -> Result<Output> {
    let p = &f.projection;
    let grid = candidate::geometry(p.n, p.k, p.tokens, policy)?;
    let mut inputs = vec![poison; ROWS * p.k * 2];
    inputs[..p.tokens * p.k * 2].copy_from_slice(&words(&p.input));
    let mut residuals = vec![poison; ROWS * p.n * 2];
    residuals[..p.tokens * p.n * 2].copy_from_slice(&words(&f.residual));
    let input = Guarded::new(ctx, &inputs, poison)?;
    let weight = Guarded::new(ctx, &p.weight, poison)?;
    let scale = Guarded::new(ctx, &words(&p.scale), poison)?;
    let residual = Guarded::new(ctx, &residuals, poison)?;
    let output = Guarded::new(ctx, &vec![poison; ROWS * p.n * 2], poison)?;
    let target = if alias { &residual } else { &output };
    let launch = Launch {
        function: functions[usize::from(lifted)],
        pointers: [
            input.pointer(),
            weight.pointer(),
            scale.pointer(),
            residual.pointer(),
            target.pointer(),
        ],
        dimensions: [
            u32::try_from(p.n)?,
            u32::try_from(p.k)?,
            u32::try_from(p.tokens)?,
        ],
        grid: [grid[0] + 1, if lifted { grid[1] + 1 } else { 1 }, 1],
        lifted,
    };
    launch.enqueue()?;
    ctx.synchronize()?;
    let bytes = target.read()?;
    let active = p.tokens * p.n * 2;
    let intact = target.outside(&bytes, active)
        && input.unchanged()?
        && weight.unchanged()?
        && scale.unchanged()?
        && (alias || residual.unchanged()?);
    let values = bytes[GUARD..GUARD + active]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| u16::from_le_bytes(*v))
        .collect();
    // Time disjoint representative shapes only, after correctness readback.
    // No uploads, allocations, or synchronization inside the event interval.
    let milliseconds = if p.n == 5120 && !alias && poison == 0xff {
        Some(timed(
            ctx,
            &Launch {
                grid: [grid[0], if lifted { grid[1] } else { 1 }, 1],
                ..launch
            },
        )?)
    } else {
        None
    };
    Ok(Output {
        values,
        intact,
        milliseconds,
    })
}

fn timed(ctx: &Context, launch: &Launch<'_, '_, '_>) -> Result<f32> {
    for _ in 0..3 {
        launch.enqueue()?;
    }
    ctx.synchronize()?;
    let start = Event::new(ctx)?;
    let end = Event::new(ctx)?;
    start.record()?;
    for _ in 0..20 {
        launch.enqueue()?;
    }
    end.record()?;
    end.synchronize()?;
    Ok(end.elapsed_since(&start)? / 20.0)
}

fn case(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    policy: Policy,
    mut f: Fixture,
    pattern: Pattern,
) -> Result<Value> {
    let mut variants = Vec::new();
    let mut previous: Option<Vec<u16>> = None;
    for (reverse, poison) in [(false, 0xff), (true, 0xa5)] {
        if reverse {
            f.reverse();
        }
        for alias in [false, true] {
            let control = launch(ctx, functions, &f, policy, false, alias, poison)?;
            let actual = launch(ctx, functions, &f, policy, true, alias, poison)?;
            let rows = (0..f.projection.tokens)
                .map(|t| {
                    compare_row(
                        &f,
                        t,
                        &control.values,
                        &actual.values,
                        if reverse { previous.as_deref() } else { None },
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let alias_equal = reverse || previous.as_ref().is_none_or(|p| *p == actual.values);
            let passed = control.intact
                && actual.intact
                && alias_equal
                && rows.iter().all(|r| r["passed"] == true);
            variants.push(json!({"reversed_tokens":reverse,"poison_byte":poison,"in_place":alias,
                "guards_unused_rows_inputs_intact":control.intact && actual.intact,
                "alias_equals_disjoint":alias_equal,"rows":rows,"all_passed":passed,
                "ordinary_launches":f.projection.tokens,"candidate_launches":1,
                "ordinary_ms_per_window":control.milliseconds,"candidate_ms_per_window":actual.milliseconds,
                "timing_repeats":20,"timing_warmups":3}));
            if !reverse && !alias {
                previous = Some(actual.values);
            }
        }
    }
    Ok(
        json!({"n":f.projection.n,"k":f.projection.k,"tokens":f.projection.tokens,
        "policy":format!("{policy:?}"),"pattern":format!("{pattern:?}"),
        "all_passed":variants.iter().all(|v|v["all_passed"]==true),"variants":variants}),
    )
}

fn compare_row(
    f: &Fixture,
    t: usize,
    control: &[u16],
    actual: &[u16],
    previous: Option<&[u16]>,
) -> Result<Value> {
    let p = &f.projection;
    let range = t * p.n..(t + 1) * p.n;
    let mismatches = range.clone().filter(|&i| control[i] != actual[i]).count();
    let finite = range
        .clone()
        .all(|i| oracle::bf16(control[i]).is_finite() && oracle::bf16(actual[i]).is_finite());
    let permutation = previous.is_none_or(|old| {
        (0..p.n).all(|c| actual[t * p.n + c] == old[(p.tokens - 1 - t) * p.n + c])
    });
    let channels = p.sampled_channels();
    let mut over_bound = 0;
    let mut worst_ratio = 0.0_f64;
    for &c in &channels {
        let (expected, bound) = f.oracle(t, c)?;
        for bits in [control[t * p.n + c], actual[t * p.n + c]] {
            let error = (f64::from(oracle::bf16(bits)) - expected).abs();
            over_bound += usize::from(!error.is_finite() || error > bound);
            worst_ratio = worst_ratio.max(if error == 0.0 { 0.0 } else { error / bound });
        }
    }
    Ok(
        json!({"token":t,"compared_channels":p.n,"bf16_bit_mismatches":mismatches,
        "finite":finite,"permutation_and_unused_suffix_invariant":permutation,
        "oracle_channels":channels,"oracle_values_checked":channels.len()*2,
        "oracle_over_bound":over_bound,"worst_error_over_bound":worst_ratio,
        "passed":mismatches==0 && finite && permutation && over_bound==0}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn comparison_when_single_bf16_bit_changes_within_tolerance() {
        // Given a rounded tie whose adjacent BF16 value remains within the bound.
        let f = Fixture::new(1, 256, 1, Pattern::Bf16Boundary);
        // When the candidate differs by one BF16 bit.
        let report = compare_row(&f, 0, &[0x4000], &[0x4001], None).unwrap();
        // Then mathematical tolerance cannot waive ordinary bitwise identity.
        assert_eq!(report["oracle_over_bound"], 0);
        assert_eq!(report["bf16_bit_mismatches"], 1);
        assert_eq!(report["passed"], false);
    }
}
