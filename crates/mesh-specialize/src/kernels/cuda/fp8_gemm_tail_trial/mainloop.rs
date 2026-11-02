//! Producer-warp 128x256 mainloop (`MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=on`) against the
//! current entries: bitwise equality with `fp8_gemm_tail_partial`/`_reduce` (split plans) and
//! `fp8_a8_prefill_tma_mxf8_t128r256[_pair]` (unsplit grids), plus the independent host FP64
//! oracle at the established tail tolerance on every output. GDN qkv+z widths, K=5120.
use super::super::driver::{Buffer, Context, Function, Module};
use super::{Guarded, bf16, codes, map, oracle, upload};
use crate::kernels::fp8_gemm_tail::{Plan, TILE, WAVE, tolerance};
use crate::kernels::ptx_launch_bounds::fp8_mainloop::{KERNEL, MAX_REGISTERS, THREADS};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const WIDTHS: [usize; 2] = [10_240, 6144];
const K: usize = 5120;
const SHARED: u32 = 99_392;
const ROWS: [usize; 4] = [1, 2047, 2048, 2049];
const CASE_COUNT: usize = 32;

fn launch(
    function: &Function<'_, '_>,
    grid: usize,
    block: [u32; 2],
    slots: &mut [u64],
) -> Result<()> {
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    // SAFETY: Slots pack each entry's flat ABI (8-byte pointers, u32 in low bytes); every
    // allocation outlives the synchronize that follows.
    unsafe {
        function.launch(
            [u32::try_from(grid)?, 1, 1],
            [block[0], 1, 1],
            block[1],
            &mut args,
        )
    }
}

struct Handles<'m, 'ctx> {
    single: Function<'m, 'ctx>,
    pair: Function<'m, 'ctx>,
    partial: Function<'m, 'ctx>,
    reduce: Function<'m, 'ctx>,
    producer: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Handles<'m, 'ctx> {
    fn new(module: &'m Module<'ctx>) -> Result<Self> {
        let handles = Self {
            single: module.function("fp8_a8_prefill_tma_mxf8_t128r256")?,
            pair: module.function("fp8_a8_prefill_tma_mxf8_t128r256_pair")?,
            partial: module.function("fp8_gemm_tail_partial")?,
            reduce: module.function("fp8_gemm_tail_reduce")?,
            producer: module.function(KERNEL)?,
        };
        for f in [
            &handles.single,
            &handles.pair,
            &handles.partial,
            &handles.producer,
        ] {
            f.set_max_dynamic_shared(SHARED)?;
        }
        Ok(handles)
    }
}

/// `pair` runs qkv+z in one grid, else qkv alone. `split` uses the production tail plan when
/// admitted, else a forced two-part tail; `!split` runs the whole grid unsplit. Together they
/// cover both producer paths (split plan and unsplit grid) at every row count.
#[derive(Clone, Copy)]
struct Case {
    m: usize,
    pair: bool,
    split: bool,
    scaled: bool,
    raw: bool,
}

impl Case {
    fn inventory(self) -> Value {
        json!({"rows":self.m,"pair":self.pair,"split":self.split,
            "scale_variant":if self.scaled { "adjacent_bf16" } else { "unit" },
            "raw_enabled":self.raw})
    }

    fn widths(self) -> &'static [usize] {
        if self.pair { &WIDTHS } else { &WIDTHS[..1] }
    }

    fn tiles(self) -> usize {
        self.m.div_ceil(128) * self.widths().iter().sum::<usize>() / 256
    }

    /// `(plan, production admitted)`; `tail == 0` means the unsplit grid.
    fn plan(self) -> (Plan, bool) {
        let tiles = self.tiles();
        let admitted = Plan::new(tiles, K);
        if !self.split {
            let unsplit = Plan {
                full: tiles,
                tail: 0,
                partials: 0,
            };
            return (unsplit, admitted.is_some());
        }
        if let Some(plan) = admitted {
            return (plan, true);
        }
        let tail = match tiles % WAVE {
            0 => tiles.min(WAVE),
            tail => tail,
        };
        (
            Plan {
                full: tiles - tail,
                tail,
                partials: 2 * tail,
            },
            false,
        )
    }
}

fn case_inventory() -> Vec<Case> {
    let mut cases = Vec::with_capacity(CASE_COUNT);
    // Preserve the original 16 cases, then repeat their shapes with scales/raw enabled.
    for (scaled, raw) in [(false, false), (true, true)] {
        for m in ROWS {
            for (pair, split) in [(true, false), (true, true), (false, false), (false, true)] {
                cases.push(Case {
                    m,
                    pair,
                    split,
                    scaled,
                    raw,
                });
            }
        }
    }
    cases
}

fn activation_scale(scaled: bool, row: usize) -> f32 {
    if !scaled {
        return 1.0;
    }
    f32::from_bits([0x3f80_0001, 0xbf40_0003, 0x3f00_0001, 0x3f90_0001][row % 4])
}

fn weight_scale(scaled: bool, matrix: usize, column: usize) -> u16 {
    if !scaled {
        return 0x3f80;
    }
    [
        0x3f81, 0xbf03, 0x3e7f, 0xc001, 0x3e81, 0xbf01, 0x4001, 0xbffe,
    ][(column + 3 * matrix) % 8]
}

fn weight_bytes(scaled: bool) -> Vec<u8> {
    WIDTHS
        .iter()
        .enumerate()
        .flat_map(|(matrix, &width)| {
            (0..width).flat_map(move |column| weight_scale(scaled, matrix, column).to_le_bytes())
        })
        .collect()
}

struct Planes<'a> {
    bf16: Vec<Guarded<'a>>,
    // Allocate both matrices even for single/null-raw cases; untouched poison is checked.
    raw: [Guarded<'a>; 2],
}

impl Planes<'_> {
    fn raw_pointer(&self, case: Case, matrix: usize) -> u64 {
        if case.raw {
            self.raw[matrix].pointer()
        } else {
            0
        }
    }
}

struct Fixture<'a> {
    case: Case,
    plan: Plan,
    a: Buffer<'a>,
    w: [Buffer<'a>; 2],
    amap: Buffer<'a>,
    wmaps: [Buffer<'a>; 2],
    scales: Buffer<'a>,
    weights: Buffer<'a>,
}

impl<'a> Fixture<'a> {
    fn new(ctx: &'a Context, case: Case) -> Result<Self> {
        let m = case.m;
        let all = codes((WIDTHS[0] + WIDTHS[1]) * K, 11);
        let a = upload(ctx, &codes(m * K, 3))?;
        let w = [
            upload(ctx, &all[..WIDTHS[0] * K])?,
            upload(ctx, &all[WIDTHS[0] * K..])?,
        ];
        let wmaps = [
            map(ctx, &w[0], [WIDTHS[0], K, 256])?,
            map(ctx, &w[1], [WIDTHS[1], K, 256])?,
        ];
        Ok(Self {
            case,
            plan: case.plan().0,
            amap: map(ctx, &a, [m, K, 128])?,
            a,
            w,
            wmaps,
            scales: upload(
                ctx,
                &(0..m)
                    .flat_map(|row| activation_scale(case.scaled, row).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            weights: upload(ctx, &weight_bytes(case.scaled))?,
        })
    }

    /// Leading `(scales, m, k, map)` then one `(weight_scales, out, raw, n, map)` per matrix.
    fn shared_slots(&self, out: &Planes<'_>) -> Result<Vec<u64>> {
        let mut slots = vec![
            self.scales.pointer(),
            u64::try_from(self.case.m)?,
            u64::try_from(K)?,
            self.amap.pointer(),
        ];
        for (j, &width) in self.case.widths().iter().enumerate() {
            slots.extend([
                self.weights.pointer() + 2 * (j * WIDTHS[0]) as u64,
                out.bf16[j].pointer(),
                out.raw_pointer(self.case, j),
                u64::try_from(width)?,
                self.wmaps[j].pointer(),
            ]);
        }
        Ok(slots)
    }

    /// The tail entry ABI (`fp8_gemm_tail_partial` and the producer entry).
    fn tail_slots(&self, out: &Planes<'_>, workspace: &Guarded<'_>) -> Result<Vec<u64>> {
        let mut slots = self.shared_slots(out)?;
        if !self.case.pair {
            slots.extend([0; 5]);
        }
        slots.extend([
            workspace.pointer(),
            u64::try_from(self.plan.full)?,
            u64::try_from(self.plan.tail)?,
            u64::try_from(self.plan.partials)?,
        ]);
        Ok(slots)
    }

    /// The current entry this plan uses in production.
    fn current(
        &self,
        h: &Handles<'_, '_>,
        out: &Planes<'_>,
        workspace: &Guarded<'_>,
    ) -> Result<()> {
        let plan = self.plan;
        if plan.tail > 0 {
            let mut slots = self.tail_slots(out, workspace)?;
            launch(
                &h.partial,
                plan.full + plan.partials,
                [256, SHARED],
                &mut slots,
            )?;
            return launch(&h.reduce, plan.tail * 32, [256, 0], &mut slots);
        }
        if self.case.pair {
            let mut slots = self.shared_slots(out)?;
            return launch(&h.pair, self.case.tiles(), [256, SHARED], &mut slots);
        }
        let m = u64::try_from(self.case.m)?;
        let mut slots = [
            self.a.pointer(),
            self.w[0].pointer(),
            self.scales.pointer(),
            self.weights.pointer(),
            out.bf16[0].pointer(),
            out.raw_pointer(self.case, 0),
            m,
            u64::try_from(WIDTHS[0])?,
            u64::try_from(K)?,
            self.amap.pointer(),
            self.wmaps[0].pointer(),
        ];
        launch(&h.single, self.case.tiles(), [256, SHARED], &mut slots)
    }

    fn candidate(
        &self,
        h: &Handles<'_, '_>,
        out: &Planes<'_>,
        workspace: &Guarded<'_>,
    ) -> Result<()> {
        let mut slots = self.tail_slots(out, workspace)?;
        launch(
            &h.producer,
            self.plan.full + self.plan.partials,
            [THREADS, SHARED],
            &mut slots,
        )?;
        if self.plan.tail > 0 {
            launch(&h.reduce, self.plan.tail * 32, [256, 0], &mut slots)?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct Tally {
    mismatches: usize,
    raw_mismatches: usize,
    raw_values: usize,
    raw_failures: usize,
    raw_untouched: bool,
    raw_finite: bool,
    max_raw_oracle: f64,
    failures: usize,
    max_abs: f64,
    max_oracle: f64,
    finite: bool,
    guards: bool,
}

impl Tally {
    fn read_raw(
        &mut self,
        case: Case,
        matrix: usize,
        current: &Planes<'_>,
        candidate: &Planes<'_>,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        let ((old, old_guard), (new, new_guard)) =
            (current.raw[matrix].read()?, candidate.raw[matrix].read()?);
        self.guards &= old_guard && new_guard;
        if case.raw && matrix < case.widths().len() {
            return Ok(Some((old, new)));
        }
        self.raw_untouched &= old.iter().chain(&new).all(|&byte| byte == 0xa5);
        Ok(None)
    }

    fn compare(&mut self, case: Case, current: &Planes<'_>, candidate: &Planes<'_>) -> Result<()> {
        let mut memo = vec![f64::NAN; 208 * 208];
        for (j, &width) in WIDTHS.iter().enumerate() {
            let raw = self.read_raw(case, j, current, candidate)?;
            if j >= case.widths().len() {
                continue;
            }
            let ((old, old_guard), (new, new_guard)) =
                (current.bf16[j].read()?, candidate.bf16[j].read()?);
            self.guards &= old_guard && new_guard;
            let words = old.as_chunks::<2>().0.iter().zip(new.as_chunks::<2>().0);
            for (index, (x, y)) in words.enumerate() {
                let (row, col) = (index / width, j * WIDTHS[0] + index % width);
                let key = (row * K % 208) * 208 + col * K % 208;
                if memo[key].is_nan() {
                    memo[key] = oracle(row, col, K);
                }
                let activation = f64::from(activation_scale(case.scaled, row));
                let weight = f64::from(f32::from_bits(
                    u32::from(weight_scale(case.scaled, j, index % width)) << 16,
                ));
                let expected = memo[key] * activation * weight;
                let (prev, cand) = (bf16(x), bf16(y));
                self.mismatches += usize::from(x != y);
                self.finite &= prev.is_finite() && cand.is_finite();
                self.max_abs = self.max_abs.max((prev - cand).abs());
                self.max_oracle = self.max_oracle.max((expected - cand).abs());
                self.failures += usize::from((expected - cand).abs() > tolerance(expected));
                if let Some((old_raw, new_raw)) = &raw {
                    let old = old_raw.as_chunks::<4>().0[index];
                    let new = new_raw.as_chunks::<4>().0[index];
                    let (prev, cand) = (f32::from_le_bytes(old), f32::from_le_bytes(new));
                    self.raw_values += 1;
                    self.raw_mismatches += usize::from(old != new);
                    self.raw_finite &= prev.is_finite() && cand.is_finite();
                    let difference = (expected - f64::from(cand)).abs();
                    self.max_raw_oracle = self.max_raw_oracle.max(difference);
                    self.raw_failures += usize::from(difference > tolerance(expected));
                }
            }
        }
        Ok(())
    }
}

fn outputs(ctx: &Context, case: Case) -> Result<Planes<'_>> {
    let bf16 = case
        .widths()
        .iter()
        .map(|n| Guarded::new(ctx, case.m * n * 2))
        .collect::<Result<Vec<_>>>()?;
    Ok(Planes {
        bf16,
        raw: [
            Guarded::new(ctx, case.m * WIDTHS[0] * 4)?,
            Guarded::new(ctx, case.m * WIDTHS[1] * 4)?,
        ],
    })
}

fn run_case(ctx: &Context, h: &Handles<'_, '_>, case: Case) -> Result<Value> {
    let f = Fixture::new(ctx, case)?;
    let (plan, admitted) = case.plan();
    let (current, candidate) = (outputs(ctx, case)?, outputs(ctx, case)?);
    let workspaces = [
        Guarded::new(ctx, plan.partials.max(1) * TILE * 4)?,
        Guarded::new(ctx, plan.partials.max(1) * TILE * 4)?,
    ];
    f.current(h, &current, &workspaces[0])?;
    f.candidate(h, &candidate, &workspaces[1])?;
    ctx.synchronize()?;
    let mut tally = Tally {
        finite: true,
        guards: true,
        raw_finite: true,
        raw_untouched: true,
        ..Tally::default()
    };
    tally.compare(case, &current, &candidate)?;
    for workspace in &workspaces {
        tally.guards &= workspace.read()?.1;
    }
    let expected_raw_values = if case.raw {
        case.m * case.widths().iter().sum::<usize>()
    } else {
        0
    };
    let passed = tally.finite
        && tally.guards
        && tally.failures == 0
        && tally.mismatches == 0
        && tally.raw_finite
        && tally.raw_untouched
        && tally.raw_mismatches == 0
        && tally.raw_failures == 0
        && tally.raw_values == expected_raw_values;
    Ok(
        json!({"rows":case.m,"pair":case.pair,"widths":case.widths(),"tiles":case.tiles(),
        "scale_variant":if case.scaled { "adjacent_bf16" } else { "unit" },"raw_enabled":case.raw,
        "raw_bit_mismatch_count":tally.raw_mismatches,"raw_compared_values":tally.raw_values,
        "expected_raw_values":expected_raw_values,"raw_finite":tally.raw_finite,
        "raw_null_and_inactive_untouched":tally.raw_untouched,
        "max_abs_raw_fp64":tally.max_raw_oracle,"raw_fp64_tolerance_failures":tally.raw_failures,
        "plan":{"full":plan.full,"tail":plan.tail,"partials":plan.partials},
        "split":case.split,"production_admitted":admitted,"forced_split":case.split && !admitted,
        "bit_mismatch_count":tally.mismatches,"max_abs_diff_current":tally.max_abs,
        "max_abs_fp64":tally.max_oracle,"fp64_tolerance_failures":tally.failures,
        "finite":tally.finite,"guards":tally.guards,"all_passed":passed}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let handles = Handles::new(&module)?;
    let resources = handles.producer.resources()?;
    let inventory = case_inventory();
    ensure!(
        inventory.len() == CASE_COUNT,
        "unexpected operator case inventory"
    );
    let declared: Vec<_> = inventory.iter().map(|case| case.inventory()).collect();
    let mut cases = Vec::new();
    for case in inventory {
        cases.push(run_case(&ctx, &handles, case)?);
    }
    let spill_free = resources.local_bytes == 0;
    let bounded = u32::try_from(resources.registers).is_ok_and(|r| r <= MAX_REGISTERS)
        && u32::try_from(resources.max_threads_per_block).is_ok_and(|t| t >= THREADS);
    let passed = spill_free
        && bounded
        && cases.len() == CASE_COUNT
        && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"fp8-prefill-mainloop-check","arithmetic_class":"EXACT","all_passed":passed,
        "expected_case_count":CASE_COUNT,"completed_case_count":cases.len(),"case_inventory":declared,
        "producer_resources":resources,"spill_free":spill_free,"register_bound":bounded,
        "cases":cases,"gpu":ctx.info(),
        "reference":"BF16/raw-FP32 bitwise vs fp8_gemm_tail_partial/_reduce and fp8_a8_prefill_tma_mxf8_t128r256[_pair]; scale-aware host FP64, tolerance max(1 BF16 ulp, 2e-3 rel)"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_preserves_original_shapes_and_adds_scaled_raw_controls() {
        let cases = case_inventory();
        assert_eq!(cases.len(), CASE_COUNT);
        assert_eq!(
            cases
                .iter()
                .filter(|case| !case.scaled && !case.raw)
                .count(),
            16
        );
        assert_eq!(
            cases.iter().filter(|case| case.scaled && case.raw).count(),
            16
        );
        let unique: std::collections::BTreeSet<_> = cases
            .iter()
            .map(|c| (c.m, c.pair, c.split, c.scaled, c.raw))
            .collect();
        assert_eq!(unique.len(), CASE_COUNT);
        for original in &cases[..16] {
            assert!(cases[16..].iter().any(|c| c.m == original.m
                && c.pair == original.pair
                && c.split == original.split));
        }
        for pair in [false, true] {
            assert!(
                cases
                    .iter()
                    .any(|c| c.scaled && c.pair == pair && c.split && c.plan().0.full > 0)
            );
            assert!(
                cases
                    .iter()
                    .any(|c| c.scaled && c.pair == pair && !c.split && c.m % 128 != 0)
            );
        }
        for case in cases {
            let declared = case.inventory();
            assert_eq!(declared["rows"], case.m);
            assert_eq!(declared["raw_enabled"], case.raw);
        }
    }

    #[test]
    fn adjacent_weight_fixture_is_aligned_ordered_finite_and_matrix_distinct() {
        let bytes = weight_bytes(true);
        let words = bytes.as_chunks::<2>().0;
        assert_eq!(words.len(), WIDTHS.iter().sum::<usize>());
        for (matrix, &width) in WIDTHS.iter().enumerate() {
            let start = matrix * WIDTHS[0];
            assert_eq!((start * 2) % 4, 0);
            let unpack = |pair: u32| [pair << 16, pair & 0xffff0000];
            let low = u16::from_le_bytes(words[start]);
            let high = u16::from_le_bytes(words[start + 1]);
            let packed = u32::from(low) | (u32::from(high) << 16);
            let expected = [u32::from(low) << 16, u32::from(high) << 16];
            assert_eq!(unpack(packed), expected);
            assert_ne!(unpack(packed.rotate_left(16)), expected);
            for column in (0..width).step_by(2) {
                let low = u16::from_le_bytes(words[start + column]);
                let high = u16::from_le_bytes(words[start + column + 1]);
                assert_eq!(low, weight_scale(true, matrix, column));
                assert_eq!(high, weight_scale(true, matrix, column + 1));
                assert_ne!(low, high);
                assert_ne!(low & 0x8000, high & 0x8000);
                assert!(
                    [low, high]
                        .into_iter()
                        .all(|bits| f32::from_bits(u32::from(bits) << 16).is_finite())
                );
            }
        }
        assert_ne!(words[0], words[WIDTHS[0]]);
        assert!(
            weight_bytes(false)
                .as_chunks::<2>()
                .0
                .iter()
                .all(|&word| u16::from_le_bytes(word) == 0x3f80)
        );
        for row in 0..4 {
            assert!(activation_scale(true, row).is_finite());
            assert_ne!(activation_scale(true, row).to_bits() & 0xffff, 0);
        }
    }
}
