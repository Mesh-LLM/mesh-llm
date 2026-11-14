//! Three-way zero-tolerance operator check: the per-row single-token M1 kernel,
//! the token-row lift and the shared-token candidate must agree on every output
//! bit for every shape, active row count and capacity. No timing, no model claim.
use super::super::driver::Module;
use super::{Context, Device, Fixture, Function, Operator, Output, Pattern, execute, rejected};
use crate::entry_reference::bf16_to_f32;
use crate::kernels::canonical_nvfp4_rows as candidate;
use anyhow::Result;
use serde_json::{Value, json};

/// Edge shapes: one channel CTA, one past the first 128-row scale swizzle tile, model.
fn shapes(op: Operator) -> [usize; 3] {
    match op {
        Operator::SwiGlu => [8, 136, 17408],
        Operator::DownAdd => [16, 144, 5120],
    }
}

pub(crate) fn run(ptx: &str, device: i32, op: Operator) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = Module::load(&ctx, ptx)?;
    let [control, lifted] = op.symbols();
    let ordinary = module.function(control)?;
    let token_row = module.function(lifted)?;
    let (symbols, kind) = match op {
        Operator::SwiGlu => (candidate::SHARED_SWIGLU, "verify-shared-swiglu-exact-check"),
        Operator::DownAdd => (candidate::SHARED_DOWN, "verify-shared-down-exact-check"),
    };
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let mut resources = vec![
        json!({"role":"m1","symbol":control,"resources":ordinary.resources()?}),
        json!({"role":"token-row","symbol":lifted,"resources":token_row.resources()?}),
    ];
    let mut cases = Vec::new();
    let mut rejected_cases = Vec::new();
    for capacity in 1..=5 {
        let name = symbols[capacity - 1];
        let shared = module.function(name)?;
        resources.push(json!({"role":"candidate","symbol":name,"capacity":capacity,
            "resources":shared.resources()?}));
        let mut guard = rejected::check(&ctx, &shared, op, capacity)?;
        guard["symbol"] = json!(name);
        rejected_cases.push(guard);
        for tokens in 1..=capacity {
            for n in shapes(op) {
                if safety && n != op.channels_per_cta() {
                    continue;
                }
                for pattern in [Pattern::Random, Pattern::Cancellation, Pattern::Boundary] {
                    let mut fixture = Fixture::new(op, n, tokens, pattern);
                    if op == Operator::SwiGlu && matches!(pattern, Pattern::Random) {
                        fixture.up.divisor = 32.0;
                    }
                    let functions = [&ordinary, &token_row, &shared];
                    let mut row = case(&ctx, functions, &mut fixture, false)?;
                    row["capacity"] = json!(capacity);
                    row["pattern"] = json!(format!("{pattern:?}"));
                    cases.push(row);
                }
            }
        }
    }
    let all_passed = cases
        .iter()
        .chain(&rejected_cases)
        .all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":kind,"all_passed":all_passed,"device":ctx.info(),
        "jit_log":module.jit_log(),"tolerance":"zero: every output BF16 bit",
        "authority":"per-row single-token M1 launched once per active row",
        "case_count":cases.len(),"cases":cases,"resources":resources,
        "rejected_launches":rejected_cases,
        "scope":if safety {"bounded sanitizer cases: one channel CTA, all capacities/rows/patterns"}
            else {"standalone exact operator, all model and edge shapes; no timing or model claim"}}),
    )
}

fn mismatches(a: &Output, b: &Output) -> usize {
    a.bits.iter().zip(&b.bits).filter(|(x, y)| x != y).count() + a.bits.len().abs_diff(b.bits.len())
}

fn intact(outputs: &[&Output]) -> bool {
    outputs.iter().all(|o| o.guards && o.immutable)
}

/// One shared-entry launch (grid Y collapsed); `split` doubles the channel CTAs.
fn launch_shared(
    ctx: &Context,
    function: &Function<'_, '_>,
    f: &Fixture,
    alias: bool,
    poison: u8,
    split: bool,
) -> Result<Output> {
    let mut device = Device::new(ctx, f, poison)?;
    device.x_factor = if split { 2 } else { 1 };
    device.enqueue_mode(function, f, true, alias, true, true)?;
    ctx.synchronize()?;
    device.result(f, alias)
}

/// M1 vs token-row vs the two-warps-per-channel T5 entry, both operators,
/// active rows 1..5, every edge and model shape, plus guard launches.
pub(crate) fn run_split(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = Module::load(&ctx, ptx)?;
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let mut cases = Vec::new();
    let mut resources = Vec::new();
    let mut rejected_cases = Vec::new();
    for op in [Operator::SwiGlu, Operator::DownAdd] {
        let [control, lifted] = op.symbols();
        let name = candidate::SHARED_SPLIT[op as usize];
        let (ordinary, token_row) = (module.function(control)?, module.function(lifted)?);
        let split = module.function(name)?;
        let single = module.function(match op {
            Operator::SwiGlu => candidate::SHARED_SWIGLU[4],
            Operator::DownAdd => candidate::SHARED_DOWN[4],
        })?;
        for (role, symbol, function) in [
            ("m1", control, &ordinary),
            ("token-row", lifted, &token_row),
            ("candidate", name, &split),
        ] {
            resources.push(json!({"role":role,"symbol":symbol,"resources":function.resources()?}));
        }
        let mut guard = rejected::check(&ctx, &split, op, 5)?;
        guard["symbol"] = json!(name);
        rejected_cases.push(guard);
        for tokens in 1..=5 {
            for n in shapes(op) {
                if safety && n != op.channels_per_cta() {
                    continue;
                }
                for pattern in [Pattern::Random, Pattern::Cancellation, Pattern::Boundary] {
                    let mut fixture = Fixture::new(op, n, tokens, pattern);
                    if op == Operator::SwiGlu && matches!(pattern, Pattern::Random) {
                        fixture.up.divisor = 32.0;
                    }
                    let mut row = case(&ctx, [&ordinary, &token_row, &split], &mut fixture, true)?;
                    // The single-warp T5 entry is a fourth bitwise witness.
                    let t5 = launch_shared(&ctx, &single, &fixture, false, 0xff, false)?;
                    let split_now = launch_shared(&ctx, &split, &fixture, false, 0xff, true)?;
                    row["split_vs_single_warp_t5_bf16_mismatches"] =
                        json!(mismatches(&split_now, &t5));
                    if mismatches(&split_now, &t5) != 0 {
                        row["all_passed"] = json!(false);
                    }
                    row["symbol"] = json!(name);
                    row["pattern"] = json!(format!("{pattern:?}"));
                    cases.push(row);
                }
            }
        }
    }
    let all_passed = cases
        .iter()
        .chain(&rejected_cases)
        .all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"verify-shared-nvfp4-split-exact-check","all_passed":all_passed,
        "device":ctx.info(),"jit_log":module.jit_log(),"tolerance":"zero: every output BF16 bit",
        "authority":"per-row single-token M1 launched once per active row",
        "case_count":cases.len(),"cases":cases,"resources":resources,
        "rejected_launches":rejected_cases,
        "scope":if safety {"bounded sanitizer cases: one channel CTA pair, rows 1..5, all patterns"}
            else {"standalone exact operator, all model and edge shapes; no timing or model claim"}}),
    )
}

fn case(
    ctx: &Context,
    functions: [&Function<'_, '_>; 3],
    f: &mut Fixture,
    split: bool,
) -> Result<Value> {
    let [ordinary, token_row, shared] = functions;
    let mut variants = Vec::new();
    let mut previous: Option<Vec<u16>> = None;
    for (reverse, poison) in [(false, 0xff), (true, 0xa5)] {
        if reverse {
            f.reverse();
        }
        let m1 = execute(ctx, ordinary, f, false, false, poison, false)?;
        let rows = execute(ctx, token_row, f, true, false, poison, false)?;
        let candidate = launch_shared(ctx, shared, f, false, poison, split)?;
        let mut alias = Value::Null;
        let mut alias_passed = true;
        if f.op == Operator::DownAdd {
            // Exact residual alias: each kernel writes over a fresh residual plane.
            let am = execute(ctx, ordinary, f, false, true, poison, false)?;
            let ar = execute(ctx, token_row, f, true, true, poison, false)?;
            let ac = launch_shared(ctx, shared, f, true, poison, split)?;
            let counts = [
                mismatches(&am, &m1),
                mismatches(&ar, &m1),
                mismatches(&ac, &m1),
            ];
            alias_passed = counts == [0; 3] && intact(&[&am, &ar, &ac]);
            alias = json!({"m1_vs_unaliased":counts[0],"token_row_vs_m1":counts[1],
                "candidate_vs_m1":counts[2],"passed":alias_passed});
        }
        let poison_word = u16::from_le_bytes([poison; 2]);
        let unwritten = [&m1, &rows, &candidate]
            .iter()
            .flat_map(|o| o.bits.iter())
            .filter(|&&b| b == poison_word)
            .count();
        let finite = [&m1, &rows, &candidate]
            .iter()
            .flat_map(|o| o.bits.iter())
            .all(|&b| bf16_to_f32(b).is_finite());
        let permuted = previous.as_ref().is_none_or(|p| {
            (0..f.tokens).all(|t| {
                candidate.bits[t * f.n..(t + 1) * f.n]
                    == p[(f.tokens - 1 - t) * f.n..(f.tokens - t) * f.n]
            })
        });
        let mut oracle_failures = 0;
        for token in 0..f.tokens {
            for channel in f.channels() {
                let expected = f.expected(token, channel)?;
                let value = f64::from(bf16_to_f32(candidate.bits[token * f.n + channel]));
                oracle_failures += usize::from(
                    !value.is_finite() || (value - expected.value).abs() > expected.limit,
                );
            }
        }
        let counts = [
            mismatches(&rows, &m1),
            mismatches(&candidate, &m1),
            mismatches(&candidate, &rows),
        ];
        let passed = counts == [0; 3]
            && intact(&[&m1, &rows, &candidate])
            && unwritten == 0
            && finite
            && permuted
            && oracle_failures == 0
            && alias_passed;
        variants.push(json!({"reversed_tokens":reverse,"poison_byte":poison,
            "token_row_vs_m1_bf16_mismatches":counts[0],
            "candidate_vs_m1_bf16_mismatches":counts[1],
            "candidate_vs_token_row_bf16_mismatches":counts[2],
            "guards_and_inputs_intact":intact(&[&m1, &rows, &candidate]),
            "unwritten_words":unwritten,"finite":finite,"permutation_exact":permuted,
            "oracle_failures":oracle_failures,"residual_alias":alias,"all_passed":passed}));
        previous = Some(candidate.bits);
    }
    Ok(
        json!({"operator":format!("{:?}",f.op),"n":f.n,"k":f.op.width(),"tokens":f.tokens,
        "all_passed":variants.iter().all(|v|v["all_passed"]==true),"variants":variants}),
    )
}
