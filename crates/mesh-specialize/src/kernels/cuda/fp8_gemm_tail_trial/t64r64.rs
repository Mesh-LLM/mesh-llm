//! N=5120 64x64 tile (`MESH_SPECIALIZE_FP8_PREFILL_N5120_T64R64=on`) against the current
//! `fp8_a8_prefill_tma_mxf8` (64x128) on the same operands: bitwise BF16 and FP32-plane equality
//! per output word, plus the independent host FP64 oracle at the tail tolerance. K=6144 (`k6144`)
//! and K=17408 (`on`), rows across the routed 65..=128 window and both of its edges.
use super::super::driver::{Buffer, Context, Function, Module};
use super::{Guarded, bf16, codes, map, oracle, upload};
use crate::kernels::fp8_gemm_tail::tolerance;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const N: usize = 5120;
const WIDTHS: [usize; 2] = [6144, 17_408];
const ROWS: [usize; 7] = [1, 64, 65, 106, 127, 128, 129];

/// One single-matrix TMA entry: symbol, threads, dynamic shared, box tokens, box weight rows.
#[derive(Clone, Copy)]
struct Entry {
    name: &'static str,
    threads: u32,
    shared: u32,
    tokens: usize,
    rows: usize,
}

const CURRENT: Entry = Entry {
    name: "fp8_a8_prefill_tma_mxf8",
    threads: 256,
    shared: 74_816,
    tokens: 64,
    rows: 128,
};
const CANDIDATE: Entry = Entry {
    name: "fp8_a8_prefill_tma_mxf8_t64r64",
    threads: 128,
    shared: 50_240,
    tokens: 64,
    rows: 64,
};
const CASE_COUNT: usize = 2 * WIDTHS.len() * ROWS.len();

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

#[derive(Clone, Copy)]
struct Case {
    m: usize,
    k: usize,
    /// Adjacent distinct BF16 weight scales, non-unit row scales and the FP32 plane on.
    scaled: bool,
}

fn case_inventory() -> Vec<Case> {
    let mut cases = Vec::with_capacity(CASE_COUNT);
    for scaled in [false, true] {
        for k in WIDTHS {
            for m in ROWS {
                cases.push(Case { m, k, scaled });
            }
        }
    }
    cases
}

struct Operands<'a> {
    a: Buffer<'a>,
    w: Buffer<'a>,
    scales: Buffer<'a>,
    weights: Buffer<'a>,
}

impl<'a> Operands<'a> {
    fn new(ctx: &'a Context, case: Case) -> Result<Self> {
        let scales: Vec<u8> = (0..case.m)
            .flat_map(|row| activation_scale(case.scaled, row).to_le_bytes())
            .collect();
        let weights: Vec<u8> = (0..N)
            .flat_map(|column| weight_scale(case.scaled, column).to_le_bytes())
            .collect();
        Ok(Self {
            a: upload(ctx, &codes(case.m * case.k, 3))?,
            w: upload(ctx, &codes(N * case.k, 11))?,
            scales: upload(ctx, &scales)?,
            weights: upload(ctx, &weights)?,
        })
    }
}

struct Outputs<'a> {
    bf16: Guarded<'a>,
    raw: Guarded<'a>,
}

/// Runs one entry over the case's operands into fresh guarded planes.
fn run_entry<'a>(
    ctx: &'a Context,
    function: &Function<'_, '_>,
    entry: Entry,
    case: Case,
    operands: &Operands<'_>,
) -> Result<Outputs<'a>> {
    let out = Outputs {
        bf16: Guarded::new(ctx, case.m * N * 2)?,
        raw: Guarded::new(ctx, case.m * N * 4)?,
    };
    let amap = map(ctx, &operands.a, [case.m, case.k, entry.tokens])?;
    let wmap = map(ctx, &operands.w, [N, case.k, entry.rows])?;
    let raw = if case.scaled { out.raw.pointer() } else { 0 };
    let mut slots = [
        operands.a.pointer(),
        operands.w.pointer(),
        operands.scales.pointer(),
        operands.weights.pointer(),
        out.bf16.pointer(),
        raw,
        u64::try_from(case.m)?,
        u64::try_from(N)?,
        u64::try_from(case.k)?,
        amap.pointer(),
        wmap.pointer(),
    ];
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let grid = u32::try_from(case.m.div_ceil(entry.tokens) * (N / entry.rows))?;
    // SAFETY: Slots pack the flat single-entry ABI (8-byte pointers, u32 in low bytes); the
    // operands, maps and planes outlive the synchronize below.
    unsafe {
        function.launch([grid, 1, 1], [entry.threads, 1, 1], entry.shared, &mut args)?;
    }
    ctx.synchronize()?;
    Ok(out)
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

fn compare(case: Case, current: &Outputs<'_>, candidate: &Outputs<'_>) -> Result<Tally> {
    let ((old, old_guard), (new, new_guard)) = (current.bf16.read()?, candidate.bf16.read()?);
    let ((old_raw, old_raw_guard), (new_raw, new_raw_guard)) =
        (current.raw.read()?, candidate.raw.read()?);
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
        let (row, col) = (index / N, index % N);
        let key = (row * case.k % 208) * 208 + col * case.k % 208;
        if memo[key].is_nan() {
            memo[key] = oracle(row, col, case.k);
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
    let current = run_entry(ctx, functions[0], CURRENT, case, &operands)?;
    let candidate = run_entry(ctx, functions[1], CANDIDATE, case, &operands)?;
    let tally = compare(case, &current, &candidate)?;
    let expected_raw = if case.scaled { case.m * N } else { 0 };
    let passed = tally.finite
        && tally.guards
        && tally.raw_untouched
        && tally.mismatches == 0
        && tally.raw_mismatches == 0
        && tally.raw_values == expected_raw
        && tally.failures == 0;
    let grids = [CURRENT, CANDIDATE].map(|e| case.m.div_ceil(e.tokens) * (N / e.rows));
    Ok(
        json!({"rows":case.m,"k":case.k,"n":N,"scaled_raw":case.scaled,
        "routed":(65..=128).contains(&case.m),"grids":grids,
        "bit_mismatch_count":tally.mismatches,"raw_bit_mismatch_count":tally.raw_mismatches,
        "raw_compared_values":tally.raw_values,"expected_raw_values":expected_raw,
        "raw_null_untouched":tally.raw_untouched,"max_abs_fp64":tally.max_oracle,
        "fp64_tolerance_failures":tally.failures,"finite":tally.finite,"guards":tally.guards,
        "all_passed":passed}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let current = module.function(CURRENT.name)?;
    let candidate = module.function(CANDIDATE.name)?;
    current.set_max_dynamic_shared(CURRENT.shared)?;
    candidate.set_max_dynamic_shared(CANDIDATE.shared)?;
    let resources = [current.resources()?, candidate.resources()?];
    let mut cases = Vec::with_capacity(CASE_COUNT);
    for case in case_inventory() {
        cases.push(run_case(&ctx, [&current, &candidate], case)?);
    }
    let spill_free = resources[1].local_bytes == 0;
    let threads =
        u32::try_from(resources[1].max_threads_per_block).is_ok_and(|t| t >= CANDIDATE.threads);
    let passed = spill_free
        && threads
        && cases.len() == CASE_COUNT
        && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"fp8-prefill-n5120-t64r64-check","arithmetic_class":"EXACT",
        "all_passed":passed,"expected_case_count":CASE_COUNT,"completed_case_count":cases.len(),
        "resources":{"current":resources[0],"candidate":resources[1]},"spill_free":spill_free,
        "cases":cases,"gpu":ctx.info(),
        "reference":"BF16/raw-FP32 bitwise vs fp8_a8_prefill_tma_mxf8 (64x128); scale-aware host FP64, tolerance max(1 BF16 ulp, 2e-3 rel)"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_covers_routed_window_edges_both_widths_and_raw() {
        let cases = case_inventory();
        assert_eq!(cases.len(), CASE_COUNT);
        for k in WIDTHS {
            for m in [64, 65, 106, 128, 129] {
                for scaled in [false, true] {
                    assert!(
                        cases
                            .iter()
                            .any(|c| c.k == k && c.m == m && c.scaled == scaled)
                    );
                }
            }
        }
    }

    #[test]
    fn entries_match_the_tile_geometry() {
        assert_eq!(CANDIDATE.shared, 1024 + 3 * (64 * 128 + 64 * 128) + 64);
        assert_eq!(CURRENT.shared, 1024 + 3 * (64 * 128 + 128 * 128) + 64);
        let grid = |e: Entry, m: usize| m.div_ceil(e.tokens) * (N / e.rows);
        assert_eq!([grid(CURRENT, 106), grid(CANDIDATE, 106)], [80, 160]);
        assert_eq!([grid(CURRENT, 129), grid(CANDIDATE, 129)], [120, 240]);
    }
}
