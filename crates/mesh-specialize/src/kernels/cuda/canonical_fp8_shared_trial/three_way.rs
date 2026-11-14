//! Three-way zero-tolerance FP8 projection check: per-row single-token M1
//! (`fp8_a16_decode`), the token-row lift and both shared builds must agree on
//! every raw FP32 and BF16 bit for every shape, active row count and capacity.
use super::{
    CONTROL, Context, Fixture, Kind, Module, Pattern, Planes, ROW_LIFT, candidate, launch,
};
use crate::kernels::canonical_fp8_rows;
use anyhow::Result;
use serde_json::{Value, json};

/// Every ordinary-verify FP8 projection shape at K5120, plus the K6144 add width.
const MODEL: [(usize, usize); 7] = [
    (10240, 5120),
    (6144, 5120),
    (17408, 5120),
    (12288, 5120),
    (1024, 5120),
    (5120, 5120),
    (5120, 6144),
];
const EDGE_N: [usize; 7] = [1, 2, 15, 16, 17, 31, 33];
const EDGE_K: [usize; 5] = [256, 512, 5120, 6144, 17408];
const PATTERNS: [Pattern; 3] = [
    Pattern::RandomFinite,
    Pattern::Cancellation,
    Pattern::Bf16Boundary,
];

fn shapes(safety: bool) -> Vec<(usize, usize, Pattern)> {
    let mut shapes = Vec::new();
    for k in EDGE_K {
        for n in EDGE_N {
            if safety && (n > 17 || k > 512) {
                continue;
            }
            shapes.extend(PATTERNS.map(|p| (n, k, p)));
        }
    }
    if !safety {
        shapes.extend(MODEL.map(|(n, k)| (n, k, Pattern::RandomFinite)));
    }
    shapes
}

/// The `.maxnreg 80` directive belongs to the r80 entry header in the loaded PTX.
fn r80_capped(ptx: &str) -> bool {
    let header = format!(".entry {}(", canonical_fp8_rows::SHARED_KERNEL_R80);
    ptx.find(&header).is_some_and(|start| {
        let body = ptx[start..].find('{').map_or(ptx.len(), |end| start + end);
        ptx[start..body].contains(".maxnreg 80")
    })
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    anyhow::ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let ordinary = module.function(CONTROL)?;
    let token_row = module.function(ROW_LIFT)?;
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let builds = [
        canonical_fp8_rows::SHARED_KERNEL,
        canonical_fp8_rows::SHARED_KERNEL_R80,
    ];
    let mut resources = vec![
        json!({"role":"m1","symbol":CONTROL,"resources":ordinary.resources()?}),
        json!({"role":"token-row","symbol":ROW_LIFT,"resources":token_row.resources()?}),
    ];
    let mut cases = Vec::new();
    for build in builds {
        let shared = module.function(build)?;
        resources.push(json!({"role":"candidate","symbol":build,"resources":shared.resources()?}));
        let functions = [&ordinary, &token_row, &shared];
        // One entry serves every row count at runtime; the six allocated token
        // slots keep the inactive suffix poisoned and checked for each count.
        for tokens in 1..=5 {
            for &(n, k, pattern) in &shapes(safety) {
                let fixture = Fixture::new(n, k, tokens, pattern);
                let mut row = case(&ctx, functions, fixture)?;
                row["symbol"] = json!(build);
                row["pattern"] = json!(format!("{pattern:?}"));
                cases.push(row);
            }
        }
    }
    Ok(json!({"kind":"verify-shared-fp8-exact-check",
        "all_passed":cases.iter().all(|c|c["all_passed"]==true),
        "device":ctx.info(),"jit_log":module.jit_log(),
        "tolerance":"zero: every raw FP32 and BF16 bit",
        "authority":"per-row single-token M1 launched once per active row",
        "r80_maxnreg_80_in_loaded_ptx":r80_capped(ptx),
        "capacity":"single runtime-token entry per build; rows 1..5 over 6 poisoned slots",
        "case_count":cases.len(),"cases":cases,"resources":resources,
        "scope":if safety {"bounded sanitizer cases: N<=17, K<=512, all builds/capacities/rows/patterns"}
            else {"standalone exact operator, all model and edge shapes; no timing or model claim"}}))
}

fn case(ctx: &Context, functions: [&super::Function<'_, '_>; 3], mut f: Fixture) -> Result<Value> {
    let [ordinary, token_row, shared] = functions;
    let mut variants = Vec::new();
    let mut previous: Option<[Planes; 2]> = None;
    for (reverse, poison) in [(false, 0xff), (true, 0xa5)] {
        if reverse {
            let original = f.input.clone();
            for t in 0..f.tokens {
                f.input[t * f.k..(t + 1) * f.k]
                    .copy_from_slice(&original[(f.tokens - 1 - t) * f.k..(f.tokens - t) * f.k]);
            }
        }
        let m1 = launch(ctx, ordinary, &f, Kind::Ordinary, poison)?;
        let rows = launch(ctx, token_row, &f, Kind::RowLift, poison)?;
        let actual = launch(ctx, shared, &f, Kind::Shared, poison)?;
        let old = |index: usize| {
            previous
                .as_ref()
                .map(|p: &[Planes; 2]| (&p[index].values[..], &p[index].raw[..]))
        };
        let control = (&m1.values[..], &m1.raw[..]);
        let lift = candidate::compare(&f, control, (&rows.values, &rows.raw), old(0))?;
        let shared_vs_m1 = candidate::compare(&f, control, (&actual.values, &actual.raw), old(1))?;
        let shared_vs_rows = candidate::compare(
            &f,
            (&rows.values, &rows.raw),
            (&actual.values, &actual.raw),
            None,
        )?;
        let poison_raw = u32::from_le_bytes([poison; 4]);
        let unwritten = [&m1, &rows, &actual]
            .iter()
            .map(|p| {
                p.values
                    .iter()
                    .filter(|&&v| v == u16::from_le_bytes([poison; 2]))
                    .count()
                    + p.raw.iter().filter(|v| v.to_bits() == poison_raw).count()
            })
            .sum::<usize>();
        let intact = m1.intact && rows.intact && actual.intact;
        let passed = intact
            && unwritten == 0
            && lift["passed"] == true
            && shared_vs_m1["passed"] == true
            && shared_vs_rows["passed"] == true;
        variants.push(json!({"reversed_tokens":reverse,"poison_byte":poison,
            "guards_unused_slots_and_inputs_intact":intact,"unwritten_words":unwritten,
            "token_row_vs_m1":lift,"candidate_vs_m1":shared_vs_m1,
            "candidate_vs_token_row":shared_vs_rows,"all_passed":passed}));
        previous = Some([rows, actual]);
    }
    Ok(
        json!({"n":f.n,"k":f.k,"tokens":f.tokens,"variants":variants,
        "all_passed":variants.iter().all(|v|v["all_passed"]==true)}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r80_cap_is_read_from_its_own_entry_header_only() {
        let capped = ".entry fp8_a16_shared_tokens_r80(\n.param .u64 a\n)\n.maxnreg 80\n{\nret;\n}";
        assert!(r80_capped(capped));
        let uncapped = ".entry fp8_a16_shared_tokens_r80(\n)\n{\n}\n.entry x()\n.maxnreg 80\n{\n}";
        assert!(!r80_capped(uncapped));
        assert!(!r80_capped(
            ".entry fp8_a16_shared_tokens(\n)\n.maxnreg 80\n{\n}"
        ));
    }

    #[test]
    fn shapes_cover_every_model_width_and_the_edge_grid() {
        let full = shapes(false);
        assert_eq!(
            full.len(),
            EDGE_K.len() * EDGE_N.len() * PATTERNS.len() + MODEL.len()
        );
        for (n, k) in MODEL {
            assert!(full.iter().any(|&(sn, sk, _)| (sn, sk) == (n, k)));
        }
        assert!(shapes(true).iter().all(|&(n, k, _)| n <= 17 && k <= 512));
    }
}
