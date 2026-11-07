//! Opt-in launch bounds of the default FP8 prefill TMA entries
//! (`MESH_SPECIALIZE_FP8_PREFILL_BOUNDS=on`): each of `fp8_a8_prefill_tma_mxf8`, `_pair` and
//! `_triple` loaded with `.maxntid 256, 1, 1` / `.minnctapersm 1` against itself loaded without
//! the header, on the same operands. Launch bounds change only register allocation and
//! scheduling, so every BF16 and FP32-plane word must be bit-identical; the host FP64 oracle at
//! the tail tolerance guards against both builds agreeing on a wrong answer. Shapes are the pair
//! check's GDN `qkv`+`z` and attention `k`+`v`, the N=5120 single at K=6144 and K=17408, and the
//! attention Q|gate/K/V triple, over the pair check's row set.
use super::super::driver::{Buffer, Context, Function, Module};
use super::{Guarded, bf16, codes, map, oracle, upload};
use crate::kernels::fp8_gemm_tail::tolerance;
use crate::kernels::ptx_diagnostics::prepare_ptx_with;
use crate::kernels::ptx_launch_bounds::fp8_prefill_bounds::{KERNELS, THREADS, directives};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const TOKENS: usize = 64;
const TILE_ROWS: usize = 128;
const SHARED: u32 = 74_816;
const ROWS: [usize; 8] = [1, 64, 65, 106, 128, 129, 192, 2048];

/// One projection group: name, entry (an index into [`KERNELS`]), output widths and input width.
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    entry: usize,
    n: &'static [usize],
    k: usize,
}

impl Shape {
    /// Global column of matrix `matrix`'s first channel in the combined weight fixture.
    fn offset(self, matrix: usize) -> usize {
        self.n[..matrix].iter().sum()
    }
    fn channels(self) -> usize {
        self.n.iter().sum()
    }
}

const SHAPES: [Shape; 5] = [
    Shape {
        name: "n5120_k6144",
        entry: 0,
        n: &[5120],
        k: 6144,
    },
    Shape {
        name: "n5120_k17408",
        entry: 0,
        n: &[5120],
        k: 17_408,
    },
    Shape {
        name: "gdn_qkv_z",
        entry: 1,
        n: &[10_240, 6144],
        k: 5120,
    },
    Shape {
        name: "attention_k_v",
        entry: 1,
        n: &[1024, 1024],
        k: 5120,
    },
    Shape {
        name: "attention_q_k_v",
        entry: 2,
        n: &[12_288, 1024, 1024],
        k: 5120,
    },
];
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
    /// Adjacent distinct BF16 weight scales, non-unit row scales and every FP32 plane on.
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

/// TokenFast grid of 64x128 tiles over every output channel of the group.
fn grid(m: usize, shape: Shape) -> usize {
    m.div_ceil(TOKENS) * (shape.channels() / TILE_ROWS)
}

/// Activation, per-matrix weights (consecutive rows of one fixture), row and weight scales.
struct Operands<'a> {
    a: Buffer<'a>,
    w: Vec<Buffer<'a>>,
    scales: Buffer<'a>,
    weights: Vec<Buffer<'a>>,
    amap: Buffer<'a>,
    wmaps: Vec<Buffer<'a>>,
}

impl<'a> Operands<'a> {
    fn new(ctx: &'a Context, case: Case) -> Result<Self> {
        let Case { m, shape, scaled } = case;
        let k = shape.k;
        let fixture = codes(shape.channels() * k, 11);
        let scales: Vec<u8> = (0..m)
            .flat_map(|row| activation_scale(scaled, row).to_le_bytes())
            .collect();
        let a = upload(ctx, &codes(m * k, 3))?;
        let amap = map(ctx, &a, [m, k, TOKENS])?;
        let (mut w, mut weights, mut wmaps) = (Vec::new(), Vec::new(), Vec::new());
        for (matrix, &n) in shape.n.iter().enumerate() {
            let offset = shape.offset(matrix);
            let buffer = upload(ctx, &fixture[offset * k..(offset + n) * k])?;
            wmaps.push(map(ctx, &buffer, [n, k, TILE_ROWS])?);
            w.push(buffer);
            let columns: Vec<u8> = (offset..offset + n)
                .flat_map(|c| weight_scale(scaled, c).to_le_bytes())
                .collect();
            weights.push(upload(ctx, &columns)?);
        }
        Ok(Self {
            a,
            w,
            scales: upload(ctx, &scales)?,
            weights,
            amap,
            wmaps,
        })
    }
}

/// One matrix's poisoned BF16 output and FP32 unrounded plane.
struct Plane<'a> {
    bf16: Guarded<'a>,
    raw: Guarded<'a>,
}

/// Argument slots of the case's entry: the single-matrix ABI for one matrix, else the grouped
/// `(row_scales, m, k, map_a, then per matrix weight_scales, out, unrounded, n, map_w)` ABI.
fn slots(case: Case, operands: &Operands<'_>, planes: &[Plane<'_>]) -> Result<Vec<u64>> {
    let raw = |i: usize| {
        if case.scaled {
            planes[i].raw.pointer()
        } else {
            0
        }
    };
    let (m, k) = (u64::try_from(case.m)?, u64::try_from(case.shape.k)?);
    if case.shape.n.len() == 1 {
        return Ok(vec![
            operands.a.pointer(),
            operands.w[0].pointer(),
            operands.scales.pointer(),
            operands.weights[0].pointer(),
            planes[0].bf16.pointer(),
            raw(0),
            m,
            u64::try_from(case.shape.n[0])?,
            k,
            operands.amap.pointer(),
            operands.wmaps[0].pointer(),
        ]);
    }
    let mut slots = vec![operands.scales.pointer(), m, k, operands.amap.pointer()];
    for (i, &n) in case.shape.n.iter().enumerate() {
        slots.extend([
            operands.weights[i].pointer(),
            planes[i].bf16.pointer(),
            raw(i),
            u64::try_from(n)?,
            operands.wmaps[i].pointer(),
        ]);
    }
    Ok(slots)
}

/// Runs the case's entry over its operands into fresh poisoned planes, one per matrix.
fn run_entry<'a>(
    ctx: &'a Context,
    function: &Function<'_, '_>,
    case: Case,
    operands: &Operands<'_>,
) -> Result<Vec<Plane<'a>>> {
    let mut planes = Vec::with_capacity(case.shape.n.len());
    for &n in case.shape.n {
        planes.push(Plane {
            bf16: Guarded::new(ctx, case.m * n * 2)?,
            raw: Guarded::new(ctx, case.m * n * 4)?,
        });
    }
    let mut slots = slots(case, operands, &planes)?;
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    let blocks = u32::try_from(grid(case.m, case.shape))?;
    // SAFETY: Slots pack the entry's flat ABI (8-byte pointers, u32 in low bytes); operands,
    // maps and planes outlive the synchronize below; the outputs are disjoint.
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

/// Compares matrix `matrix` of both builds word by word and against the FP64 oracle.
fn compare(case: Case, matrix: usize, unbounded: &Plane<'_>, bounded: &Plane<'_>) -> Result<Tally> {
    let (n, offset, k) = (
        case.shape.n[matrix],
        case.shape.offset(matrix),
        case.shape.k,
    );
    let ((old, old_guard), (new, new_guard)) = (unbounded.bf16.read()?, bounded.bf16.read()?);
    let ((old_raw, old_raw_guard), (new_raw, new_raw_guard)) =
        (unbounded.raw.read()?, bounded.raw.read()?);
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

/// `[unbounded, bounded]` functions of every entry, indexed like [`KERNELS`].
type Functions<'m, 'ctx> = [[Function<'m, 'ctx>; 2]; 3];

fn run_case(ctx: &Context, functions: &Functions<'_, '_>, case: Case) -> Result<Value> {
    let operands = Operands::new(ctx, case)?;
    let [unbounded, bounded] = &functions[case.shape.entry];
    let old = run_entry(ctx, unbounded, case, &operands)?;
    let new = run_entry(ctx, bounded, case, &operands)?;
    let mut matrices = Vec::with_capacity(case.shape.n.len());
    for matrix in 0..case.shape.n.len() {
        let tally = compare(case, matrix, &old[matrix], &new[matrix])?;
        matrices.push(matrix_report(case, matrix, &tally));
    }
    let passed = matrices.iter().all(|m| m["all_passed"] == true);
    Ok(
        json!({"shape":case.shape.name,"entry":KERNELS[case.shape.entry],"rows":case.m,
        "k":case.shape.k,"n":case.shape.n,"scaled_raw":case.scaled,
        "grid":grid(case.m, case.shape),"matrices":matrices,"all_passed":passed}),
    )
}

/// The prepared header of `kernel`: the directives between its parameter list and body,
/// compiler comments removed. `None` when the PTX has no such entry.
fn header(prepared: &str, kernel: &str) -> Option<String> {
    let rest = &prepared[prepared.find(&format!(".entry {kernel}("))?..];
    let close = rest.find(')')? + 1;
    let open = close + rest[close..].find('{')?;
    let lines: Vec<&str> = rest[close..open]
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .collect();
    Some(lines.join("\n"))
}

/// Per entry: both prepared headers, both builds' driver resources and the pass conditions
/// (the header applied only when on, no local memory and a full 256-thread block when bounded).
fn entry_report(ptx: [&str; 2], kernel: &str, functions: &[Function<'_, '_>; 2]) -> Result<Value> {
    let headers = ptx.map(|prepared| header(prepared, kernel));
    let [Some(off), Some(on)] = headers else {
        return Err(anyhow!("PTX lacks the {kernel} entry"));
    };
    let resources = [functions[0].resources()?, functions[1].resources()?];
    let applied = on == directives() && off.is_empty();
    let spill_free = resources[1].local_bytes == 0;
    let threads = u32::try_from(resources[1].max_threads_per_block).is_ok_and(|t| t >= THREADS);
    Ok(
        json!({"kernel":kernel,"header":{"unbounded":off,"bounded":on,"expected":directives(),
        "applied":applied},"resources":{"unbounded":resources[0],"bounded":resources[1]},
        "registers":{"unbounded":resources[0].registers,"bounded":resources[1].registers},
        "local_bytes":{"unbounded":resources[0].local_bytes,"bounded":resources[1].local_bytes},
        "spill_free":spill_free,"max_threads_ok":threads,
        "all_passed":applied && spill_free && threads}),
    )
}

fn functions<'m, 'ctx>(modules: &'m [Module<'ctx>; 2]) -> Result<Functions<'m, 'ctx>> {
    let load = |module: &'m Module<'ctx>, kernel: &str| -> Result<Function<'m, 'ctx>> {
        let function = module.function(kernel)?;
        function.set_max_dynamic_shared(SHARED)?;
        Ok(function)
    };
    let pair = |kernel: &str| -> Result<[Function<'m, 'ctx>; 2]> {
        Ok([load(&modules[0], kernel)?, load(&modules[1], kernel)?])
    };
    Ok([pair(KERNELS[0])?, pair(KERNELS[1])?, pair(KERNELS[2])?])
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    // Each module is loaded with the flag set explicitly, independent of the process env; the
    // headers are prepared here only to report them.
    let prepared = [prepare_ptx_with(ptx, false)?, prepare_ptx_with(ptx, true)?];
    let modules = [
        Module::load_with_fp8_prefill_bounds(&ctx, ptx, false)?,
        Module::load_with_fp8_prefill_bounds(&ctx, ptx, true)?,
    ];
    let functions = functions(&modules)?;
    let mut entries = Vec::with_capacity(KERNELS.len());
    for (kernel, pair) in KERNELS.iter().zip(&functions) {
        entries.push(entry_report([&prepared[0], &prepared[1]], kernel, pair)?);
    }
    let mut cases = Vec::with_capacity(CASE_COUNT);
    for case in case_inventory() {
        cases.push(run_case(&ctx, &functions, case)?);
    }
    let passed = entries.iter().all(|e| e["all_passed"] == true)
        && cases.len() == CASE_COUNT
        && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"fp8-prefill-bounds-check","arithmetic_class":"EXACT",
        "all_passed":passed,"expected_case_count":CASE_COUNT,"completed_case_count":cases.len(),
        "entries":entries,"cases":cases,"gpu":ctx.info(),
        "reference":"BF16/raw-FP32 bitwise vs the same entry loaded without launch bounds; scale-aware host FP64, tolerance max(1 BF16 ulp, 2e-3 rel)"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_covers_every_entry_shape_row_count_and_raw_mode() {
        let cases = case_inventory();
        assert_eq!(cases.len(), CASE_COUNT);
        for entry in 0..KERNELS.len() {
            assert!(SHAPES.iter().any(|s| s.entry == entry));
        }
        for shape in SHAPES {
            assert_eq!(shape.n.len(), [1, 2, 3][shape.entry]);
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
        assert_eq!(SHARED, 1024 + 3 * (64 * 128 + 128 * 128) + 64);
        assert_eq!([grid(106, SHAPES[2]), grid(106, SHAPES[4])], [256, 224]);
        assert_eq!(grid(106, SHAPES[0]), 80);
    }

    #[test]
    fn headers_follow_the_explicit_flag_only() {
        for kernel in KERNELS {
            let raw = format!(".entry {kernel}(\n.param .u64 p\n)\n{{ ret; }}");
            let on = prepare_ptx_with(&raw, true).unwrap();
            assert_eq!(header(&on, kernel).unwrap(), directives());
            let off = prepare_ptx_with(&raw, false).unwrap();
            assert_eq!(header(&off, kernel).unwrap(), "");
        }
    }
}
