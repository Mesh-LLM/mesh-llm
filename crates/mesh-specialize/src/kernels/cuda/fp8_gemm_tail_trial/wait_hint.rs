//! Suspend-hinted pair (`MESH_SPECIALIZE_FP8_PREFILL_WAIT_HINT=on`) against the default
//! `fp8_a8_prefill_tma_mxf8_pair` in one module on the same operands: bitwise BF16 and FP32-plane
//! equality per output word of both matrices, plus the independent host FP64 oracle at the tail
//! tolerance. Shapes are the pairs `fp8_prefill_pair` launches at prefill: GDN `qkv`+`z`
//! (10240+6144, K=5120) and attention `k`+`v` (1024+1024, K=5120).
use super::super::driver::{Buffer, Context, Function, Module};
use super::{Guarded, bf16, codes, map, oracle, upload};
use crate::kernels::fp8_gemm_tail::tolerance;
use crate::kernels::fp8_prefill_wait_hint::{BASE_KERNEL, KERNEL, SHARED, THREADS};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const TOKENS: usize = 64;
const TILE_ROWS: usize = 128;
const ROWS: [usize; 8] = [1, 64, 65, 106, 128, 129, 192, 2048];
const K: usize = 5120;
const SHAPES: [(&str, [usize; 2]); 2] = [
    ("gdn_qkv_z", [10_240, 6144]),
    ("attention_k_v", [1024, 1024]),
];
const CASE_COUNT: usize = 2 * SHAPES.len() * ROWS.len();

#[derive(Clone, Copy)]
struct Case {
    m: usize,
    name: &'static str,
    n: [usize; 2],
    /// Non-unit row scales, adjacent distinct BF16 weight scales and both FP32 planes on.
    scaled: bool,
}

fn case_inventory() -> Vec<Case> {
    let mut cases = Vec::with_capacity(CASE_COUNT);
    for scaled in [false, true] {
        for (name, n) in SHAPES {
            for m in ROWS {
                cases.push(Case { m, name, n, scaled });
            }
        }
    }
    cases
}

const fn grid(m: usize, n: [usize; 2]) -> usize {
    m.div_ceil(TOKENS) * ((n[0] + n[1]) / TILE_ROWS)
}

fn activation_scale(scaled: bool, row: usize) -> f32 {
    if scaled {
        f32::from_bits([0x3f80_0001, 0xbf40_0003, 0x3f00_0001, 0x3f90_0001][row % 4])
    } else {
        1.0
    }
}

fn weight_scale(scaled: bool, column: usize) -> u16 {
    if scaled {
        [
            0x3f81, 0xbf03, 0x3e7f, 0xc001, 0x3e81, 0xbf01, 0x4001, 0xbffe,
        ][column % 8]
    } else {
        0x3f80
    }
}

/// Shared operands; matrix 1 is the fixture's rows `n0..`, so its column `c` is global `n0 + c`.
struct Operands<'a> {
    _a: Buffer<'a>,
    _w: [Buffer<'a>; 2],
    amap: Buffer<'a>,
    wmaps: [Buffer<'a>; 2],
    scales: Buffer<'a>,
    weights: [Buffer<'a>; 2],
}

impl<'a> Operands<'a> {
    fn new(ctx: &'a Context, case: Case) -> Result<Self> {
        let Case { m, n, scaled, .. } = case;
        let fixture = codes((n[0] + n[1]) * K, 11);
        let (first, second) = fixture.split_at(n[0] * K);
        let a = upload(ctx, &codes(m * K, 3))?;
        let w = [upload(ctx, first)?, upload(ctx, second)?];
        let scales: Vec<u8> = (0..m)
            .flat_map(|row| activation_scale(scaled, row).to_le_bytes())
            .collect();
        let columns = |offset: usize, count: usize| -> Vec<u8> {
            (offset..offset + count)
                .flat_map(|c| weight_scale(scaled, c).to_le_bytes())
                .collect()
        };
        Ok(Self {
            amap: map(ctx, &a, [m, K, TOKENS])?,
            wmaps: [
                map(ctx, &w[0], [n[0], K, TILE_ROWS])?,
                map(ctx, &w[1], [n[1], K, TILE_ROWS])?,
            ],
            scales: upload(ctx, &scales)?,
            weights: [
                upload(ctx, &columns(0, n[0]))?,
                upload(ctx, &columns(n[0], n[1]))?,
            ],
            _a: a,
            _w: w,
        })
    }
}

/// One matrix's poisoned BF16 output and FP32 unrounded plane.
struct Plane<'a> {
    bf16: Guarded<'a>,
    raw: Guarded<'a>,
}

/// Runs one pair entry into fresh poisoned planes (the shared flat pair ABI).
fn run_entry<'a>(
    ctx: &'a Context,
    function: &Function<'_, '_>,
    case: Case,
    operands: &Operands<'_>,
) -> Result<[Plane<'a>; 2]> {
    let Case { m, n, scaled, .. } = case;
    let plane = |n: usize| -> Result<Plane<'a>> {
        Ok(Plane {
            bf16: Guarded::new(ctx, m * n * 2)?,
            raw: Guarded::new(ctx, m * n * 4)?,
        })
    };
    let planes = [plane(n[0])?, plane(n[1])?];
    let mut slots = vec![
        operands.scales.pointer(),
        u64::try_from(m)?,
        u64::try_from(K)?,
        operands.amap.pointer(),
    ];
    for matrix in 0..2 {
        let raw = if scaled {
            planes[matrix].raw.pointer()
        } else {
            0
        };
        slots.extend([
            operands.weights[matrix].pointer(),
            planes[matrix].bf16.pointer(),
            raw,
            u64::try_from(n[matrix])?,
            operands.wmaps[matrix].pointer(),
        ]);
    }
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let blocks = u32::try_from(grid(m, n))?;
    // SAFETY: Slots pack the flat pair ABI (row_scales, m, k, map_a, then per matrix
    // weight_scales, out, unrounded, n, map_w; 8-byte pointers, u32 in low bytes). Operands,
    // maps and planes outlive the synchronize below; the two outputs are disjoint.
    unsafe {
        function.launch([blocks, 1, 1], [THREADS, 1, 1], SHARED, &mut args)?;
    }
    ctx.synchronize()?;
    Ok(planes)
}

#[derive(Default)]
struct Tally {
    mismatches: usize,
    raw_mismatches: usize,
    raw_values: usize,
    failures: usize,
    max_oracle: f64,
    finite: bool,
    guards: bool,
    raw_untouched: bool,
}

impl Tally {
    fn passed(&self, expected_raw: usize) -> bool {
        self.finite
            && self.guards
            && self.raw_untouched
            && self.mismatches == 0
            && self.raw_mismatches == 0
            && self.raw_values == expected_raw
            && self.failures == 0
    }
}

/// Compares matrix `matrix` of both entries word by word and against the FP64 oracle.
fn compare(case: Case, matrix: usize, base: &Plane<'_>, candidate: &Plane<'_>) -> Result<Tally> {
    let n = case.n[matrix];
    let offset = if matrix == 0 { 0 } else { case.n[0] };
    let ((old, old_guard), (new, new_guard)) = (base.bf16.read()?, candidate.bf16.read()?);
    let ((old_raw, old_raw_guard), (new_raw, new_raw_guard)) =
        (base.raw.read()?, candidate.raw.read()?);
    let mut tally = Tally {
        finite: true,
        guards: old_guard && new_guard && old_raw_guard && new_raw_guard,
        raw_untouched: case.scaled || old_raw.iter().chain(&new_raw).all(|&byte| byte == 0xa5),
        ..Tally::default()
    };
    let (old_raw, new_raw) = (old_raw.as_chunks::<4>().0, new_raw.as_chunks::<4>().0);
    let mut memo = vec![f64::NAN; 208 * 208];
    let words = old.as_chunks::<2>().0.iter().zip(new.as_chunks::<2>().0);
    for (index, (x, y)) in words.enumerate() {
        let (row, col) = (index / n, offset + index % n);
        let key = (row * K % 208) * 208 + col * K % 208;
        if memo[key].is_nan() {
            memo[key] = oracle(row, col, K);
        }
        let weight = f32::from_bits(u32::from(weight_scale(case.scaled, col)) << 16);
        let expected =
            memo[key] * f64::from(activation_scale(case.scaled, row)) * f64::from(weight);
        let (prev, cand) = (bf16(x), bf16(y));
        tally.mismatches += usize::from(x != y);
        tally.finite &= prev.is_finite() && cand.is_finite();
        tally.max_oracle = tally.max_oracle.max((expected - cand).abs());
        tally.failures += usize::from((expected - cand).abs() > tolerance(expected));
        if case.scaled {
            tally.raw_values += 1;
            tally.raw_mismatches += usize::from(old_raw[index] != new_raw[index]);
        }
    }
    Ok(tally)
}

fn run_case(ctx: &Context, functions: [&Function<'_, '_>; 2], case: Case) -> Result<Value> {
    let operands = Operands::new(ctx, case)?;
    let base = run_entry(ctx, functions[0], case, &operands)?;
    let candidate = run_entry(ctx, functions[1], case, &operands)?;
    let mut matrices = Vec::with_capacity(2);
    for matrix in 0..2 {
        let tally = compare(case, matrix, &base[matrix], &candidate[matrix])?;
        let expected_raw = if case.scaled {
            case.m * case.n[matrix]
        } else {
            0
        };
        matrices.push(json!({"matrix":matrix,"n":case.n[matrix],
            "bit_mismatch_count":tally.mismatches,"raw_bit_mismatch_count":tally.raw_mismatches,
            "raw_compared_values":tally.raw_values,"expected_raw_values":expected_raw,
            "raw_null_untouched":tally.raw_untouched,"max_abs_fp64":tally.max_oracle,
            "fp64_tolerance_failures":tally.failures,"finite":tally.finite,
            "guards":tally.guards,"all_passed":tally.passed(expected_raw)}));
    }
    let passed = matrices.iter().all(|m| m["all_passed"] == true);
    Ok(
        json!({"pair":case.name,"rows":case.m,"k":K,"n":case.n,"scaled_raw":case.scaled,
        "grid":grid(case.m, case.n),"matrices":matrices,"all_passed":passed}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let base = module.function(BASE_KERNEL)?;
    let candidate = module.function(KERNEL)?;
    base.set_max_dynamic_shared(SHARED)?;
    candidate.set_max_dynamic_shared(SHARED)?;
    let resources = [base.resources()?, candidate.resources()?];
    let mut cases = Vec::with_capacity(CASE_COUNT);
    for case in case_inventory() {
        cases.push(run_case(&ctx, [&base, &candidate], case)?);
    }
    let spill_free = resources[1].local_bytes == 0;
    let passed =
        spill_free && cases.len() == CASE_COUNT && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"fp8-prefill-wait-hint-check","arithmetic_class":"EXACT",
        "all_passed":passed,"expected_case_count":CASE_COUNT,"completed_case_count":cases.len(),
        "resources":{"base":resources[0],"candidate":resources[1]},"spill_free":spill_free,
        "cases":cases,"gpu":ctx.info(),
        "reference":"BF16/raw-FP32 bitwise vs fp8_a8_prefill_tma_mxf8_pair on both matrices; scale-aware host FP64, tolerance max(1 BF16 ulp, 2e-3 rel)"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_covers_both_pairs_every_row_count_and_raw() {
        let cases = case_inventory();
        assert_eq!(cases.len(), CASE_COUNT);
        for (name, _) in SHAPES {
            for m in ROWS {
                for scaled in [false, true] {
                    assert!(
                        cases
                            .iter()
                            .any(|c| c.name == name && c.m == m && c.scaled == scaled)
                    );
                }
            }
        }
        assert_eq!([grid(106, SHAPES[0].1), grid(106, SHAPES[1].1)], [256, 32]);
    }
}
