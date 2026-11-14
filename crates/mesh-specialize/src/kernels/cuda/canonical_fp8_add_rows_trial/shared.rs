//! Three-way zero-tolerance shared FP8 add check: per-row single-token M1
//! (`fp8_a16_linear_add_decode_k*`), the token-row lift (`fp8_a16_add_token_rows_k*`)
//! and the shared entry (`fp8_a16_add_shared_tokens_k*`) must agree on every BF16
//! bit, disjoint and with the exact residual alias. No timing or model claim.
use super::{Context, Fixture, Function, GUARD, Guarded, Launch, Module, Pattern, ROWS, words};
use crate::kernels::canonical_fp8_add_rows::{self as candidate, Policy};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ordinary,
    TokenRow,
    Shared,
}

struct Planes {
    values: Vec<u16>,
    intact: bool,
}

fn launch(
    ctx: &Context,
    function: &Function<'_, '_>,
    f: &Fixture,
    policy: Policy,
    kind: Kind,
    alias: bool,
    poison: u8,
) -> Result<Planes> {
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
    // Extra X CTAs, and extra Y/Z CTAs for the shared entry, must exit untouched.
    let grid = match kind {
        Kind::Ordinary => [grid[0] + 1, 1, 1],
        Kind::TokenRow => [grid[0] + 1, grid[1] + 1, 1],
        Kind::Shared => [grid[0] + 1, 2, 2],
    };
    Launch {
        function,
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
        grid,
        lifted: kind != Kind::Ordinary,
    }
    .enqueue()?;
    ctx.synchronize()?;
    let bytes = target.read()?;
    let active = p.tokens * p.n * 2;
    let intact = target.outside(&bytes, active)
        && input.unchanged()?
        && weight.unchanged()?
        && scale.unchanged()?
        && (alias || residual.unchanged()?)
        && (!alias || output.unchanged()?);
    let values = bytes[GUARD..GUARD + active]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| u16::from_le_bytes(*v))
        .collect();
    Ok(Planes { values, intact })
}

fn mismatches(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

fn shapes(safety: bool) -> Vec<(usize, Pattern)> {
    let mut shapes = Vec::new();
    for n in [16, 32] {
        if safety && n != 16 {
            continue;
        }
        for pattern in [
            Pattern::RandomFinite,
            Pattern::Cancellation,
            Pattern::Bf16Boundary,
        ] {
            shapes.push((n, pattern));
        }
    }
    if !safety {
        shapes.push((5120, Pattern::RandomFinite));
    }
    shapes
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let mut cases = Vec::new();
    let mut resources = Vec::new();
    for (index, policy) in [Policy::Static6144, Policy::Static17408]
        .into_iter()
        .enumerate()
    {
        let [control, lifted] = policy.symbols();
        let name = candidate::SHARED[index];
        let functions = [
            module.function(control)?,
            module.function(lifted)?,
            module.function(name)?,
        ];
        for (role, symbol, function) in [
            ("m1", control, &functions[0]),
            ("token-row", lifted, &functions[1]),
            ("candidate", name, &functions[2]),
        ] {
            resources.push(json!({"role":role,"symbol":symbol,"resources":function.resources()?}));
        }
        let k = if index == 0 { 6144 } else { 17408 };
        for tokens in 1..=5 {
            for &(n, pattern) in &shapes(safety) {
                let fixture = Fixture::new(n, k, tokens, pattern);
                let mut row = case(&ctx, &functions, policy, fixture)?;
                row["symbol"] = json!(name);
                row["pattern"] = json!(format!("{pattern:?}"));
                cases.push(row);
            }
        }
    }
    Ok(json!({"kind":"verify-shared-fp8-add-exact-check",
        "all_passed":!cases.is_empty() && cases.iter().all(|c|c["all_passed"]==true),
        "device":ctx.info(),"jit_log":module.jit_log(),
        "tolerance":"zero: every output BF16 bit",
        "authority":"per-row single-token M1 launched once per active row",
        "case_count":cases.len(),"cases":cases,"resources":resources,
        "scope":if safety {"bounded sanitizer cases: N=16, both K, rows 1..5, all patterns"}
            else {"standalone exact operator, model N=5120 and edge N at K6144/K17408; no timing or model claim"}}))
}

fn case(
    ctx: &Context,
    functions: &[Function<'_, '_>; 3],
    policy: Policy,
    mut f: Fixture,
) -> Result<Value> {
    let mut variants = Vec::new();
    let mut previous: Option<Vec<u16>> = None;
    for (reverse, poison) in [(false, 0xff), (true, 0xa5)] {
        if reverse {
            f.reverse();
        }
        for alias in [false, true] {
            let run = |function, kind| launch(ctx, function, &f, policy, kind, alias, poison);
            let m1 = run(&functions[0], Kind::Ordinary)?;
            let rows = run(&functions[1], Kind::TokenRow)?;
            let shared = run(&functions[2], Kind::Shared)?;
            let counts = [
                mismatches(&rows.values, &m1.values),
                mismatches(&shared.values, &m1.values),
                mismatches(&shared.values, &rows.values),
            ];
            // Oracle bound, finiteness and the permutation against the first variant.
            let old = if reverse { previous.as_deref() } else { None };
            let oracle = (0..f.projection.tokens)
                .map(|t| super::compare_row(&f, t, &m1.values, &shared.values, old))
                .collect::<Result<Vec<_>>>()?;
            let unwritten = [&m1, &rows, &shared]
                .iter()
                .flat_map(|p| p.values.iter())
                .filter(|&&v| v == u16::from_le_bytes([poison; 2]))
                .count();
            let intact = m1.intact && rows.intact && shared.intact;
            let passed = counts == [0; 3]
                && intact
                && unwritten == 0
                && oracle.iter().all(|r| r["passed"] == true);
            variants.push(
                json!({"reversed_tokens":reverse,"poison_byte":poison,"in_place":alias,
                "token_row_vs_m1_bf16_mismatches":counts[0],
                "candidate_vs_m1_bf16_mismatches":counts[1],
                "candidate_vs_token_row_bf16_mismatches":counts[2],
                "guards_unused_rows_inputs_intact":intact,"unwritten_words":unwritten,
                "rows":oracle,"all_passed":passed}),
            );
            if !reverse && !alias {
                previous = Some(shared.values);
            }
        }
    }
    Ok(
        json!({"n":f.projection.n,"k":f.projection.k,"tokens":f.projection.tokens,
        "all_passed":variants.iter().all(|v|v["all_passed"]==true),"variants":variants}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_cover_model_and_edge_widths_and_safety_stays_bounded() {
        let full = shapes(false);
        assert_eq!(full.len(), 7);
        assert!(full.iter().any(|&(n, _)| n == 5120));
        assert!(shapes(true).iter().all(|&(n, _)| n == 16));
    }

    #[test]
    fn mismatch_count_includes_length_difference() {
        assert_eq!(mismatches(&[1, 2, 3], &[1, 2, 3]), 0);
        assert_eq!(mismatches(&[1, 2, 3], &[1, 0, 3]), 1);
        assert_eq!(mismatches(&[1, 2], &[1, 2, 3]), 1);
    }
}
