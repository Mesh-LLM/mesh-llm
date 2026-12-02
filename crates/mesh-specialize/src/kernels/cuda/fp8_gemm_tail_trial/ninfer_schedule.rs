//! NInfer-schedule pair and triple entries (`MESH_SPECIALIZE_FP8_PREFILL_RASTER=ninfer`,
//! `MESH_SPECIALIZE_FP8_PREFILL_N_TILE=ninfer`) against the default path on the same operands:
//! bitwise BF16 and FP32-plane equality per output word of every matrix, plus the independent
//! host FP64 oracle at the tail tolerance. The raster check runs the pairs `fp8_prefill_pair`
//! launches (GDN `qkv`+`z`, attention `k`+`v`) against `fp8_a8_prefill_tma_mxf8_pair`; the
//! N-tile check runs attention Q|gate, K and V against the default Q single plus K/V pair. The
//! module is JIT-loaded with `Module::load`, which applies the loader's launch bounds.
use super::super::driver::{Buffer, Context, Module};
use super::{Guarded, bf16, codes, map, oracle, upload};
use crate::kernels::fp8_gemm_tail::tolerance;
use crate::kernels::ptx_diagnostics::prepare_ptx;
use crate::kernels::ptx_launch_bounds::fp8_mainloop::{
    NINFER_KERNELS, S2_PAIR_MAX_REGISTERS, THREADS,
};
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const TOKENS: usize = 64;
const TILE_ROWS: usize = 128;
const ROWS: [usize; 9] = [1, 64, 65, 106, 128, 129, 192, 512, 2048];
const K: usize = 5120;

/// One entry: symbol, threads, dynamic shared bytes and whether it takes the single-matrix ABI.
#[derive(Clone, Copy)]
struct Entry {
    name: &'static str,
    threads: u32,
    shared: u32,
    single: bool,
}

const SINGLE: Entry = Entry {
    name: "fp8_a8_prefill_tma_mxf8",
    threads: 256,
    shared: 74_816,
    single: true,
};
const PAIR: Entry = Entry {
    name: "fp8_a8_prefill_tma_mxf8_pair",
    threads: 256,
    shared: 74_816,
    single: false,
};
const PAIR_NINFER: Entry = Entry {
    name: NINFER_KERNELS[0],
    threads: THREADS,
    shared: 49_216,
    single: false,
};
const TRIPLE_NINFER: Entry = Entry {
    name: NINFER_KERNELS[1],
    threads: THREADS,
    shared: 49_216,
    single: false,
};

/// One grouped projection at K=5120: output widths, the candidate and the default launches
/// (each an entry with the matrix indices it writes).
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    n: &'static [usize],
    candidate: Entry,
    reference: &'static [(Entry, &'static [usize])],
}

impl Shape {
    /// Global column of matrix `matrix`'s first channel in the combined weight fixture.
    fn offset(self, matrix: usize) -> usize {
        self.n[..matrix].iter().sum()
    }
}

/// `layers.rs` GDN pair (in_proj_qkv 10240, in_proj_z 6144) and the
/// `attention_projections.rs` K/V pair (4 KV heads x 256).
const RASTER_SHAPES: [Shape; 2] = [
    Shape {
        name: "gdn_qkv_z",
        n: &[10_240, 6144],
        candidate: PAIR_NINFER,
        reference: &[(PAIR, &[0, 1])],
    },
    Shape {
        name: "attention_k_v",
        n: &[1024, 1024],
        candidate: PAIR_NINFER,
        reference: &[(PAIR, &[0, 1])],
    },
];
/// `attention_projections.rs` Q|gate 12288, K 1024, V 1024; the default path is the Q single
/// followed by the K/V pair.
const N_TILE_SHAPES: [Shape; 1] = [Shape {
    name: "attention_q_k_v",
    n: &[12_288, 1024, 1024],
    candidate: TRIPLE_NINFER,
    reference: &[(SINGLE, &[0]), (PAIR, &[1, 2])],
}];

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

fn case_inventory(shapes: &[Shape]) -> Vec<Case> {
    let mut cases = Vec::with_capacity(2 * shapes.len() * ROWS.len());
    for scaled in [false, true] {
        for &shape in shapes {
            for m in ROWS {
                cases.push(Case { m, shape, scaled });
            }
        }
    }
    cases
}

/// TokenFast grid of 64x128 tiles over `channels` output rows.
const fn grid(m: usize, channels: usize) -> usize {
    m.div_ceil(TOKENS) * (channels / TILE_ROWS)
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
        let fixture = codes(shape.n.iter().sum::<usize>() * K, 11);
        let scales: Vec<u8> = (0..m)
            .flat_map(|row| activation_scale(scaled, row).to_le_bytes())
            .collect();
        let a = upload(ctx, &codes(m * K, 3))?;
        let amap = map(ctx, &a, [m, K, TOKENS])?;
        let (mut w, mut weights, mut wmaps) = (Vec::new(), Vec::new(), Vec::new());
        for (matrix, &n) in shape.n.iter().enumerate() {
            let offset = shape.offset(matrix);
            let buffer = upload(ctx, &fixture[offset * K..(offset + n) * K])?;
            wmaps.push(map(ctx, &buffer, [n, K, TILE_ROWS])?);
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

/// Argument slots of `entry` writing `matrices` into `planes`.
fn slots(
    entry: Entry,
    case: Case,
    operands: &Operands<'_>,
    planes: &[Plane<'_>],
    matrices: &[usize],
) -> Result<Vec<u64>> {
    let raw = |matrix: usize| {
        if case.scaled {
            planes[matrix].raw.pointer()
        } else {
            0
        }
    };
    let (m, k) = (u64::try_from(case.m)?, u64::try_from(K)?);
    if entry.single {
        let i = matrices[0];
        let n = u64::try_from(case.shape.n[i])?;
        return Ok(vec![
            operands.a.pointer(),
            operands.w[i].pointer(),
            operands.scales.pointer(),
            operands.weights[i].pointer(),
            planes[i].bf16.pointer(),
            raw(i),
            m,
            n,
            k,
            operands.amap.pointer(),
            operands.wmaps[i].pointer(),
        ]);
    }
    let mut slots = vec![operands.scales.pointer(), m, k, operands.amap.pointer()];
    for &i in matrices {
        slots.extend([
            operands.weights[i].pointer(),
            planes[i].bf16.pointer(),
            raw(i),
            u64::try_from(case.shape.n[i])?,
            operands.wmaps[i].pointer(),
        ]);
    }
    Ok(slots)
}

/// Runs `launches` over the case's operands into fresh poisoned planes, one per matrix.
fn run_launches<'a>(
    ctx: &'a Context,
    module: &Module<'_>,
    case: Case,
    operands: &Operands<'_>,
    launches: &[(Entry, &[usize])],
) -> Result<Vec<Plane<'a>>> {
    let mut planes = Vec::with_capacity(case.shape.n.len());
    for &n in case.shape.n {
        planes.push(Plane {
            bf16: Guarded::new(ctx, case.m * n * 2)?,
            raw: Guarded::new(ctx, case.m * n * 4)?,
        });
    }
    for &(entry, matrices) in launches {
        let function = module.function(entry.name)?;
        function.set_max_dynamic_shared(entry.shared)?;
        let mut slots = slots(entry, case, operands, &planes, matrices)?;
        let mut args: Vec<*mut c_void> = slots
            .iter_mut()
            .map(|v| std::ptr::from_mut(v).cast())
            .collect();
        let channels = matrices.iter().map(|&i| case.shape.n[i]).sum();
        let blocks = u32::try_from(grid(case.m, channels))?;
        // SAFETY: Slots pack the entry's flat ABI (8-byte pointers, u32 in low bytes); the
        // operands, maps and planes outlive the synchronize below; the outputs are disjoint.
        unsafe {
            function.launch(
                [blocks, 1, 1],
                [entry.threads, 1, 1],
                entry.shared,
                &mut args,
            )?;
        }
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

/// Compares matrix `matrix` of both paths word by word and against the FP64 oracle.
fn compare(case: Case, matrix: usize, current: &Plane<'_>, candidate: &Plane<'_>) -> Result<Tally> {
    let (n, offset) = (case.shape.n[matrix], case.shape.offset(matrix));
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

fn matrix_report(case: Case, matrix: usize, tally: &Tally) -> Value {
    let n = case.shape.n[matrix];
    let expected_raw = if case.scaled { case.m * n } else { 0 };
    json!({"matrix":matrix,"n":n,"bit_mismatch_count":tally.mismatches,
        "raw_bit_mismatch_count":tally.raw_mismatches,"raw_compared_values":tally.raw_values,
        "expected_raw_values":expected_raw,"raw_null_untouched":tally.raw_untouched,
        "max_abs_fp64":tally.max_oracle,"fp64_tolerance_failures":tally.failures,
        "finite":tally.finite,"guards":tally.guards,"all_passed":tally.passed(expected_raw)})
}

fn run_case(ctx: &Context, module: &Module<'_>, case: Case) -> Result<Value> {
    let operands = Operands::new(ctx, case)?;
    let current = run_launches(ctx, module, case, &operands, case.shape.reference)?;
    let all: Vec<usize> = (0..case.shape.n.len()).collect();
    let candidate = [(case.shape.candidate, all.as_slice())];
    let candidate = run_launches(ctx, module, case, &operands, &candidate)?;
    let mut matrices = Vec::with_capacity(all.len());
    for matrix in all {
        let tally = compare(case, matrix, &current[matrix], &candidate[matrix])?;
        matrices.push(matrix_report(case, matrix, &tally));
    }
    let passed = matrices.iter().all(|m| m["all_passed"] == true);
    let channels: usize = case.shape.n.iter().sum();
    Ok(
        json!({"shape":case.shape.name,"rows":case.m,"k":K,"n":case.shape.n,
        "scaled_raw":case.scaled,"candidate_grid":grid(case.m, channels),"matrices":matrices,
        "all_passed":passed}),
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

fn expected_header() -> String {
    format!(".maxntid {THREADS}, 1, 1\n.maxnreg {S2_PAIR_MAX_REGISTERS}")
}

/// Loads the module, runs every case of `shapes` and checks the candidate's header and
/// driver resources (no local memory, at most the two-CTA register cap).
fn run_shapes(ptx: &str, device: i32, kind: &str, shapes: &[Shape]) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let candidate = shapes[0].candidate;
    let header = header(&prepare_ptx(ptx)?, candidate.name)
        .ok_or_else(|| anyhow!("PTX lacks the {} entry", candidate.name))?;
    let bounded = header == expected_header();
    let module = Module::load(&ctx, ptx)?;
    let function = module.function(candidate.name)?;
    function.set_max_dynamic_shared(candidate.shared)?;
    let resources = function.resources()?;
    let inventory = case_inventory(shapes);
    let mut cases = Vec::with_capacity(inventory.len());
    for case in &inventory {
        cases.push(run_case(&ctx, &module, *case)?);
    }
    let spill_free = resources.local_bytes == 0;
    let registers = u32::try_from(resources.registers).is_ok_and(|r| r <= S2_PAIR_MAX_REGISTERS);
    let threads =
        u32::try_from(resources.max_threads_per_block).is_ok_and(|t| t >= candidate.threads);
    let passed = bounded
        && spill_free
        && registers
        && threads
        && cases.len() == inventory.len()
        && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":kind,"arithmetic_class":"EXACT","all_passed":passed,
        "candidate":candidate.name,"expected_case_count":inventory.len(),
        "completed_case_count":cases.len(),
        "launch_bounds":{"header":header,"expected":expected_header(),"applied":bounded},
        "resources":resources,"spill_free":spill_free,"registers_within_cap":registers,
        "max_registers":S2_PAIR_MAX_REGISTERS,"cases":cases,"gpu":ctx.info(),
        "reference":"BF16/raw-FP32 bitwise vs the default t64r128 path (256 threads, 3 stages) per matrix; scale-aware host FP64, tolerance max(1 BF16 ulp, 2e-3 rel)"}),
    )
}

/// `fp8-prefill-raster-check`: the NInfer-schedule pair against the default pair.
pub(in crate::kernels) fn raster(ptx: &str, device: i32) -> Result<Value> {
    run_shapes(ptx, device, "fp8-prefill-raster-check", &RASTER_SHAPES)
}

/// `fp8-prefill-n-tile-check`: the NInfer-schedule triple against the default Q + K/V path.
pub(in crate::kernels) fn n_tile(ptx: &str, device: i32) -> Result<Value> {
    run_shapes(ptx, device, "fp8-prefill-n-tile-check", &N_TILE_SHAPES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventories_cover_every_shape_row_count_and_raw_mode() {
        for shapes in [&RASTER_SHAPES[..], &N_TILE_SHAPES[..]] {
            let cases = case_inventory(shapes);
            assert_eq!(cases.len(), 2 * shapes.len() * ROWS.len());
            for shape in shapes {
                for m in ROWS {
                    for scaled in [false, true] {
                        assert!(cases.iter().any(|c| {
                            c.shape.name == shape.name && c.m == m && c.scaled == scaled
                        }));
                    }
                }
            }
        }
    }

    #[test]
    fn references_cover_each_matrix_once_and_grids_match_ninfer_at_106() {
        for shape in RASTER_SHAPES.iter().chain(&N_TILE_SHAPES) {
            let mut written: Vec<usize> = shape
                .reference
                .iter()
                .flat_map(|(_, m)| m.iter().copied())
                .collect();
            written.sort_unstable();
            assert_eq!(
                written,
                (0..shape.n.len()).collect::<Vec<_>>(),
                "{}",
                shape.name
            );
        }
        assert_eq!(grid(106, 10_240 + 6144), 256);
        assert_eq!(grid(106, 12_288 + 1024 + 1024), 224);
        assert_eq!(N_TILE_SHAPES[0].offset(2), 13_312);
        assert_eq!(PAIR_NINFER.shared, 2 * (64 * 128 + 128 * 128) + 64);
        assert_eq!(PAIR.shared, 1024 + 3 * (64 * 128 + 128 * 128) + 64);
    }

    #[test]
    fn ninfer_headers_are_applied_by_the_loader_transform() {
        for kernel in NINFER_KERNELS {
            let raw = format!(".entry {kernel}(\n.param .u64 p\n)\n{{ ret; }}");
            let prepared = prepare_ptx(&raw).unwrap();
            assert_eq!(header(&prepared, kernel).unwrap(), expected_header());
            assert_eq!(header(&raw, kernel).unwrap(), "");
        }
    }
}
