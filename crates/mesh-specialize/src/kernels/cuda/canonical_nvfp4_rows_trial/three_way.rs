//! Three-way zero-tolerance operator check: the per-row single-token M1 kernel,
//! the token-row lift and the shared-token candidate must agree on every output
//! bit for every shape, active row count and capacity. No timing, no model claim.
use super::super::driver::Module;
use super::{Context, Fixture, Function, Operator, Output, Pattern, execute, rejected};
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
                    let mut row = case(&ctx, [&ordinary, &token_row, &shared], &mut fixture)?;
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

fn case(ctx: &Context, functions: [&Function<'_, '_>; 3], f: &mut Fixture) -> Result<Value> {
    let [ordinary, token_row, shared] = functions;
    let mut variants = Vec::new();
    let mut previous: Option<Vec<u16>> = None;
    for (reverse, poison) in [(false, 0xff), (true, 0xa5)] {
        if reverse {
            f.reverse();
        }
        let m1 = execute(ctx, ordinary, f, false, false, poison, false)?;
        let rows = execute(ctx, token_row, f, true, false, poison, false)?;
        let candidate = execute(ctx, shared, f, true, false, poison, true)?;
        let mut alias = Value::Null;
        let mut alias_passed = true;
        if f.op == Operator::DownAdd {
            // Exact residual alias: each kernel writes over a fresh residual plane.
            let am = execute(ctx, ordinary, f, false, true, poison, false)?;
            let ar = execute(ctx, token_row, f, true, true, poison, false)?;
            let ac = execute(ctx, shared, f, true, true, poison, true)?;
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
