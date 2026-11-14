//! Independent old/new GEMM qualification with an FP64 oracle on E4M3 operands.
use super::driver::{
    Buffer, Context, Function, Module,
    graph::tensor_map::{Promotion, Swizzle, Tiled2d},
};
use crate::kernels::fp8_gemm_tail::{Plan, TILE, tolerance};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;
const GUARD: usize = 256;
pub(in crate::kernels) mod mainloop;
pub(in crate::kernels) mod prefill_bounds;
pub(in crate::kernels) mod t64r64;
pub(in crate::kernels) mod wait_hint;
pub(in crate::kernels) mod wave2;

struct Guarded<'a> {
    buffer: Buffer<'a>,
    bytes: usize,
}
impl<'a> Guarded<'a> {
    fn new(ctx: &'a Context, bytes: usize) -> Result<Self> {
        let buffer = Buffer::new(ctx, bytes + 2 * GUARD)?;
        buffer.upload(&vec![0xa5; bytes + 2 * GUARD])?;
        Ok(Self { buffer, bytes })
    }
    fn pointer(&self) -> u64 {
        self.buffer.pointer() + 256
    }
    fn read(&self) -> Result<(Vec<u8>, bool)> {
        let mut bytes = vec![0; self.bytes + 2 * GUARD];
        self.buffer.download(&mut bytes)?;
        let guards = bytes[..GUARD]
            .iter()
            .chain(&bytes[GUARD + self.bytes..])
            .all(|&b| b == 0xa5);
        Ok((bytes[GUARD..GUARD + self.bytes].to_vec(), guards))
    }
}
fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}
fn map<'a>(ctx: &'a Context, data: &Buffer<'_>, shape: [usize; 3]) -> Result<Buffer<'a>> {
    let [rows, k, box_rows] = shape;
    let descriptor = Tiled2d {
        address: data.pointer(),
        rows: u64::try_from(rows)?,
        columns: u64::try_from(k)?,
        row_bytes: u64::try_from(k)?,
        box_rows: u32::try_from(box_rows)?,
        box_columns: 128,
        swizzle: Swizzle::Bytes128,
        promotion: Promotion::None,
    }
    .encode(ctx)?;
    upload(ctx, &descriptor.0)
}

/// Periodic signed powers-of-two are exactly represented in E4M3 and dequantize exactly.
fn operand(index: usize, seed: usize) -> (u8, f64) {
    let v = (index
        .wrapping_mul(17)
        .wrapping_add(index / 13)
        .wrapping_add(seed))
        % 16;
    let code = [0x28, 0x30, 0x38, 0x40, 0x20, 0x18, 0x10, 0x08][v % 8];
    let value = [0.25, 0.5, 1.0, 2.0, 0.125, 0.0625, 0.03125, 0.015625][v % 8];
    if v >= 8 {
        (code | 0x80, -value)
    } else {
        (code, value)
    }
}
fn codes(elements: usize, seed: usize) -> Vec<u8> {
    (0..elements).map(|i| operand(i, seed).0).collect()
}
fn oracle(row: usize, col: usize, k: usize) -> f64 {
    // The fixture period is 208 elements. Sum complete periods in FP64, then the remainder.
    let period = 208;
    let product = |i| operand(row * k + i, 3).1 * operand(col * k + i, 11).1;
    let cycle: f64 = (0..period.min(k)).map(product).sum();
    let repeats = u32::try_from(k / period).unwrap_or_default();
    cycle * f64::from(repeats) + (0..k % period).map(product).sum::<f64>()
}
fn bf16(bytes: &[u8]) -> f64 {
    f64::from(f32::from_bits(
        u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16,
    ))
}

fn launch(function: &Function<'_, '_>, geometry: [u32; 2], slots: &mut [u64]) -> Result<()> {
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    // SAFETY: Each call below packs the exact flat entry ABI in 64-bit little-endian slots;
    // pointer allocations outlive synchronization, scalar low bytes hold u32 values.
    unsafe { function.launch([geometry[0], 1, 1], [256, 1, 1], geometry[1], &mut args) }
}

struct Fixture<'a> {
    a: Buffer<'a>,
    w: Buffer<'a>,
    scales: Buffer<'a>,
    weights: Buffer<'a>,
    amap: Buffer<'a>,
    wmap: Buffer<'a>,
    old: Guarded<'a>,
    new: Guarded<'a>,
    workspace: Guarded<'a>,
}
impl<'a> Fixture<'a> {
    fn new(ctx: &'a Context, shape: [usize; 3], plan: Plan) -> Result<Self> {
        let [m, n, k] = shape;
        let a = upload(ctx, &codes(m * k, 3))?;
        let w = upload(ctx, &codes(n * k, 11))?;
        let amap = map(ctx, &a, [m, k, 128])?;
        let wmap = map(ctx, &w, [n, k, 256])?;
        Ok(Self {
            a,
            w,
            amap,
            wmap,
            scales: upload(ctx, &1.0_f32.to_le_bytes().repeat(m))?,
            weights: upload(ctx, &0x3f80_u16.to_le_bytes().repeat(n))?,
            old: Guarded::new(ctx, m * n * 2)?,
            new: Guarded::new(ctx, m * n * 2)?,
            workspace: Guarded::new(ctx, plan.partials * TILE * 4)?,
        })
    }
}
fn case(ctx: &Context, module: &Module<'_>, shape: [usize; 3]) -> Result<Value> {
    let [m, n, k] = shape;
    let tiles = m.div_ceil(128) * (n / 256);
    // Force a valid tail plan for unsplit shapes as well, so every shape tests the candidate.
    // Production admission is reported separately and never forced by this check.
    let selected = Plan::new(tiles, k);
    let plan = selected.unwrap_or(Plan {
        full: 0,
        tail: tiles,
        partials: tiles * 2,
    });
    let f = Fixture::new(ctx, shape, plan)?;
    let old = module.function("fp8_a8_prefill_tma_mxf8_t128r256")?;
    let partial = module.function("fp8_gemm_tail_partial")?;
    let reduce = module.function("fp8_gemm_tail_reduce")?;
    old.set_max_dynamic_shared(99_392)?;
    partial.set_max_dynamic_shared(99_392)?;
    let mut baseline = [
        f.a.pointer(),
        f.w.pointer(),
        f.scales.pointer(),
        f.weights.pointer(),
        f.old.pointer(),
        0,
        u64::try_from(m)?,
        u64::try_from(n)?,
        u64::try_from(k)?,
        f.amap.pointer(),
        f.wmap.pointer(),
    ];
    launch(&old, [u32::try_from(tiles)?, 99_392], &mut baseline)?;
    let mut args = [
        f.scales.pointer(),
        u64::try_from(m)?,
        u64::try_from(k)?,
        f.amap.pointer(),
        f.weights.pointer(),
        f.new.pointer(),
        0,
        u64::try_from(n)?,
        f.wmap.pointer(),
        0,
        0,
        0,
        0,
        0,
        f.workspace.pointer(),
        u64::try_from(plan.full)?,
        u64::try_from(plan.tail)?,
        u64::try_from(plan.partials)?,
    ];
    launch(
        &partial,
        [u32::try_from(plan.full + plan.partials)?, 99_392],
        &mut args,
    )?;
    launch(&reduce, [u32::try_from(plan.tail * 32)?, 0], &mut args)?;
    ctx.synchronize()?;
    let (old_bytes, old_guard) = f.old.read()?;
    let (new_bytes, new_guard) = f.new.read()?;
    let (_, workspace_guard) = f.workspace.read()?;
    let mut max_abs = 0.0_f64;
    let mut max_oracle = 0.0_f64;
    let mut mismatches = 0;
    let mut failures = 0;
    let mut finite = true;
    for (index, (a, b)) in old_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .zip(new_bytes.as_chunks::<2>().0)
        .enumerate()
    {
        let (old, new) = (bf16(a), bf16(b));
        let expected = oracle(index / n, index % n, k);
        mismatches += usize::from(a != b);
        finite &= old.is_finite() && new.is_finite();
        max_abs = max_abs.max((old - new).abs());
        max_oracle = max_oracle.max((expected - new).abs());
        failures += usize::from(
            (old - new).abs() > tolerance(old) || (expected - new).abs() > tolerance(expected),
        );
    }
    let resources = [partial.resources()?, reduce.resources()?];
    let guards = old_guard && new_guard && workspace_guard;
    let spill_free = resources.iter().all(|r| r.local_bytes == 0);
    Ok(
        json!({"shape":shape,"production_admitted":selected.is_some(),"max_abs_diff":max_abs,
        "max_abs_fp64":max_oracle,"bit_mismatch_count":mismatches,"tolerance_failures":failures,
        "finite":finite,"guards":guards,"resources":resources,"all_passed":finite && guards && failures == 0 && spill_free}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut checks = Vec::new();
    for m in [193, 512, 2048] {
        for (n, k) in [
            (14336, 5120),
            (12288, 5120),
            (1024, 5120),
            (16384, 5120),
            (10240, 5120),
            (6144, 5120),
            (34816, 5120),
            (17408, 5120),
            (5120, 6144),
            (5120, 17408),
        ] {
            checks.push(case(&ctx, &module, [m, n, k])?);
        }
    }
    let passed = checks.iter().all(|c| c["all_passed"] == true);
    Ok(json!({"all_passed":passed,"checks":checks,"gpu":ctx.info(),
        "reference":"current mxf8 kernel plus host FP64 on dequantized E4M3 operands"}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn periodic_oracle_matches_full_dot_when_k_has_remainder() {
        // Given: model widths and nonzero row/column origins.
        for k in [5120, 6144, 17408] {
            for (row, col) in [(0, 0), (192, 1023), (511, 5119)] {
                // When: compute independently over every dequantized operand.
                let expected: f64 = (0..k)
                    .map(|i| operand(row * k + i, 3).1 * operand(col * k + i, 11).1)
                    .sum();
                // Then: period compression leaves the exact FP64 result unchanged.
                assert!((oracle(row, col, k) - expected).abs() < 1.0e-12);
            }
        }
    }
}
