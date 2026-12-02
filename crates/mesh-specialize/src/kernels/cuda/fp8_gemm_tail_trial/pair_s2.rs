//! Two-stage pair producer (`MESH_SPECIALIZE_FP8_PREFILL_PAIR_PRODUCER_S2=on`) against the default
//! `fp8_a8_prefill_tma_mxf8_pair` on the same operands: bitwise BF16 and FP32-plane equality per
//! output word of both matrices, plus the independent host FP64 oracle at the tail tolerance.
//! Shapes are the pairs `fp8_prefill_pair` actually launches at prefill: GDN `qkv`+`z`
//! (10240+6144, K=5120) and attention `k`+`v` (1024+1024, K=5120). The module is JIT-loaded with
//! `Module::load`, which applies the loader's `prepare_ptx` launch bounds like the runtime does.
use super::super::driver::{Buffer, Context, Function, Module};
use super::{Guarded, bf16, codes, map, oracle, upload};
use crate::kernels::fp8_gemm_tail::tolerance;
use crate::kernels::ptx_diagnostics::prepare_ptx;
use crate::kernels::ptx_launch_bounds::fp8_mainloop::{
    S2_PAIR_KERNEL, S2_PAIR_MAX_REGISTERS, THREADS,
};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

/// Activation box rows (tokens per tile) and weight box rows (channels per tile).
const TOKENS: usize = 64;
const TILE_ROWS: usize = 128;
const ROWS: [usize; 8] = [1, 64, 65, 106, 128, 129, 192, 2048];

/// One paired projection: name, `[n0, n1]` channels and the shared input width.
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    n: [usize; 2],
    k: usize,
}

impl Shape {
    /// Global column of matrix `matrix`'s first channel in the combined weight fixture.
    const fn offset(self, matrix: usize) -> usize {
        if matrix == 0 { 0 } else { self.n[0] }
    }
}

/// `layers.rs` GDN pair `[(qkv), (z)]` (widths `projections.rs` in_proj_qkv/in_proj_z) and the
/// `attention_projections.rs` pair `[(k), (v)]` (4 KV heads x 256 = 1024 each), both K=5120.
const SHAPES: [Shape; 2] = [
    Shape {
        name: "gdn_qkv_z",
        n: [10_240, 6144],
        k: 5120,
    },
    Shape {
        name: "attention_k_v",
        n: [1024, 1024],
        k: 5120,
    },
];

/// One pair entry: symbol, threads and dynamic shared bytes.
#[derive(Clone, Copy)]
struct Entry {
    name: &'static str,
    threads: u32,
    shared: u32,
}

const CURRENT: Entry = Entry {
    name: "fp8_a8_prefill_tma_mxf8_pair",
    threads: 256,
    shared: 74_816,
};
const CANDIDATE: Entry = Entry {
    name: S2_PAIR_KERNEL,
    threads: THREADS,
    shared: 49_216,
};
const CASE_COUNT: usize = 2 * SHAPES.len() * ROWS.len();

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
    shape: Shape,
    /// Adjacent distinct BF16 weight scales, non-unit row scales and both FP32 planes on.
    scaled: bool,
}

fn case_inventory() -> Vec<Case> {
    let mut cases = Vec::with_capacity(CASE_COUNT);
    for scaled in [false, true] {
        for shape in SHAPES {
            for m in ROWS {
                cases.push(Case { m, shape, scaled });
            }
        }
    }
    cases
}

/// Both entries' grid: `ceil(m/64)` token tiles times the combined 128-row weight tiles.
const fn grid(m: usize, shape: Shape) -> usize {
    m.div_ceil(TOKENS) * ((shape.n[0] + shape.n[1]) / TILE_ROWS)
}

/// The prepared header of the S2 entry: the directives between its parameter list and body,
/// compiler comments removed. `None` when the PTX has no S2 entry.
fn s2_header(prepared: &str) -> Option<String> {
    let rest = &prepared[prepared.find(&format!(".entry {S2_PAIR_KERNEL}("))?..];
    let close = rest.find(')')? + 1;
    let open = close + rest[close..].find('{')?;
    let lines: Vec<&str> = rest[close..open]
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .collect();
    Some(lines.join("\n"))
}

fn expected_header() -> String {
    format!(".maxntid {THREADS}, 1, 1\n.maxnreg {S2_PAIR_MAX_REGISTERS}")
}

/// Activation, the two weight matrices (consecutive rows of one fixture, so matrix 1 column
/// `c` is global column `n0 + c`), row scales and per-matrix weight scales.
struct Operands<'a> {
    a: Buffer<'a>,
    w: [Buffer<'a>; 2],
    scales: Buffer<'a>,
    weights: [Buffer<'a>; 2],
}

impl<'a> Operands<'a> {
    fn new(ctx: &'a Context, case: Case) -> Result<Self> {
        let Case { m, shape, scaled } = case;
        let fixture = codes((shape.n[0] + shape.n[1]) * shape.k, 11);
        let (first, second) = fixture.split_at(shape.n[0] * shape.k);
        let scales: Vec<u8> = (0..m)
            .flat_map(|row| activation_scale(scaled, row).to_le_bytes())
            .collect();
        let columns = |matrix: usize| -> Vec<u8> {
            (0..shape.n[matrix])
                .flat_map(|c| weight_scale(scaled, shape.offset(matrix) + c).to_le_bytes())
                .collect()
        };
        Ok(Self {
            a: upload(ctx, &codes(m * shape.k, 3))?,
            w: [upload(ctx, first)?, upload(ctx, second)?],
            scales: upload(ctx, &scales)?,
            weights: [upload(ctx, &columns(0))?, upload(ctx, &columns(1))?],
        })
    }
}

/// One matrix's BF16 output and FP32 unrounded plane.
struct Plane<'a> {
    bf16: Guarded<'a>,
    raw: Guarded<'a>,
}

impl<'a> Plane<'a> {
    fn new(ctx: &'a Context, m: usize, n: usize) -> Result<Self> {
        Ok(Self {
            bf16: Guarded::new(ctx, m * n * 2)?,
            raw: Guarded::new(ctx, m * n * 4)?,
        })
    }
}

/// Runs one pair entry over the case's operands into fresh guarded planes.
fn run_entry<'a>(
    ctx: &'a Context,
    function: &Function<'_, '_>,
    entry: Entry,
    case: Case,
    operands: &Operands<'_>,
) -> Result<[Plane<'a>; 2]> {
    let Case { m, shape, scaled } = case;
    let planes = [
        Plane::new(ctx, m, shape.n[0])?,
        Plane::new(ctx, m, shape.n[1])?,
    ];
    let amap = map(ctx, &operands.a, [m, shape.k, TOKENS])?;
    let wmaps = [
        map(ctx, &operands.w[0], [shape.n[0], shape.k, TILE_ROWS])?,
        map(ctx, &operands.w[1], [shape.n[1], shape.k, TILE_ROWS])?,
    ];
    let mut slots = vec![
        operands.scales.pointer(),
        u64::try_from(m)?,
        u64::try_from(shape.k)?,
        amap.pointer(),
    ];
    let matrices = operands
        .weights
        .iter()
        .zip(&planes)
        .zip(shape.n)
        .zip(&wmaps);
    for (((weights, plane), n), wmap) in matrices {
        let raw = if scaled { plane.raw.pointer() } else { 0 };
        slots.extend([
            weights.pointer(),
            plane.bf16.pointer(),
            raw,
            u64::try_from(n)?,
            wmap.pointer(),
        ]);
    }
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let blocks = u32::try_from(grid(m, shape))?;
    // SAFETY: Slots pack the flat pair ABI (row_scales, m, k, map_a, then per matrix
    // weight_scales, out, unrounded, n, map_w; 8-byte pointers, u32 in low bytes). Operands,
    // maps and planes outlive the synchronize below; the two outputs are disjoint.
    unsafe {
        function.launch(
            [blocks, 1, 1],
            [entry.threads, 1, 1],
            entry.shared,
            &mut args,
        )?;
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
fn compare(case: Case, matrix: usize, current: &Plane<'_>, candidate: &Plane<'_>) -> Result<Tally> {
    let (n, offset, k) = (
        case.shape.n[matrix],
        case.shape.offset(matrix),
        case.shape.k,
    );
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
        let (row, col) = (index / n, offset + index % n);
        let key = (row * k % 208) * 208 + col * k % 208;
        if memo[key].is_nan() {
            memo[key] = oracle(row, col, k);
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

fn matrix_report(case: Case, matrix: usize, tally: &Tally) -> Value {
    let n = case.shape.n[matrix];
    let expected_raw = if case.scaled { case.m * n } else { 0 };
    json!({"matrix":matrix,"n":n,"bit_mismatch_count":tally.mismatches,
        "raw_bit_mismatch_count":tally.raw_mismatches,"raw_compared_values":tally.raw_values,
        "expected_raw_values":expected_raw,"raw_null_untouched":tally.raw_untouched,
        "max_abs_fp64":tally.max_oracle,"fp64_tolerance_failures":tally.failures,
        "finite":tally.finite,"guards":tally.guards,"all_passed":tally.passed(expected_raw)})
}

fn run_case(ctx: &Context, functions: [&Function<'_, '_>; 2], case: Case) -> Result<Value> {
    let operands = Operands::new(ctx, case)?;
    let current = run_entry(ctx, functions[0], CURRENT, case, &operands)?;
    let candidate = run_entry(ctx, functions[1], CANDIDATE, case, &operands)?;
    let mut matrices = Vec::with_capacity(2);
    for matrix in 0..2 {
        let tally = compare(case, matrix, &current[matrix], &candidate[matrix])?;
        matrices.push(matrix_report(case, matrix, &tally));
    }
    let passed = matrices.iter().all(|m| m["all_passed"] == true);
    Ok(
        json!({"pair":case.shape.name,"rows":case.m,"k":case.shape.k,"n":case.shape.n,
        "scaled_raw":case.scaled,"grid":grid(case.m, case.shape),"matrices":matrices,
        "all_passed":passed}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    // `Module::load` applies this same `prepare_ptx`; the header is read here only to report it.
    let header = s2_header(&prepare_ptx(ptx)?)
        .ok_or_else(|| anyhow!("PTX lacks the {S2_PAIR_KERNEL} entry"))?;
    let bounded = header == expected_header();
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
    let registers = u32::try_from(resources[1].registers).is_ok_and(|r| r <= S2_PAIR_MAX_REGISTERS);
    let threads =
        u32::try_from(resources[1].max_threads_per_block).is_ok_and(|t| t >= CANDIDATE.threads);
    let passed = bounded
        && spill_free
        && registers
        && threads
        && cases.len() == CASE_COUNT
        && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"fp8-prefill-pair-s2-check","arithmetic_class":"EXACT",
        "all_passed":passed,"expected_case_count":CASE_COUNT,"completed_case_count":cases.len(),
        "launch_bounds":{"header":header,"expected":expected_header(),"applied":bounded},
        "resources":{"current":resources[0],"candidate":resources[1]},"spill_free":spill_free,
        "registers_within_cap":registers,"max_registers":S2_PAIR_MAX_REGISTERS,
        "cases":cases,"gpu":ctx.info(),
        "reference":"BF16/raw-FP32 bitwise vs fp8_a8_prefill_tma_mxf8_pair (3-stage, 256 threads) on both matrices; scale-aware host FP64, tolerance max(1 BF16 ulp, 2e-3 rel)"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_covers_both_pairs_every_row_count_and_raw() {
        let cases = case_inventory();
        assert_eq!(cases.len(), CASE_COUNT);
        for shape in SHAPES {
            for m in ROWS {
                for scaled in [false, true] {
                    assert!(
                        cases.iter().any(|c| {
                            c.shape.name == shape.name && c.m == m && c.scaled == scaled
                        })
                    );
                }
            }
        }
    }

    #[test]
    fn entries_match_the_tile_geometry_and_loader_bounds() {
        assert_eq!(CURRENT.shared, 1024 + 3 * (64 * 128 + 128 * 128) + 64);
        assert_eq!(CANDIDATE.shared, 2 * (64 * 128 + 128 * 128) + 64);
        const { assert!(2 * (CANDIDATE.shared + 1024) <= 102_400) };
        assert_eq!(CANDIDATE.threads, 288);
        assert_eq!([grid(106, SHAPES[0]), grid(106, SHAPES[1])], [256, 32]);
        assert_eq!([grid(2048, SHAPES[0]), grid(1, SHAPES[1])], [4096, 16]);
        assert_eq!(SHAPES[1].offset(1), 1024);
        let raw = format!(".entry {S2_PAIR_KERNEL}(\n.param .u64 p\n)\n{{ ret; }}");
        let prepared = prepare_ptx(&raw).unwrap();
        assert_eq!(s2_header(&prepared).unwrap(), expected_header());
        assert_eq!(s2_header(&raw).unwrap(), "");
    }
}
