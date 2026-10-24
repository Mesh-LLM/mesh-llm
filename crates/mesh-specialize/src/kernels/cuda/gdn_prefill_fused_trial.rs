//! Compare `gdn_qk_norm` + `gdn_chunk_ninfer_prepare` against the fused prepare entry.
use super::driver::{Buffer, Context, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
const KEY_HEADS: u32 = 16;
const VALUE_HEADS: u32 = 48;
const WIDTH: u32 = 128;
const CHUNK: u32 = 16;
const QK_CHUNK_BYTES: usize = 8192;
const CONTROL_CHUNK_BYTES: usize = 2304;
const THREADS: u32 = 256;

#[derive(Clone, Copy)]
enum Dtype {
    Bf16,
    F32,
}

impl Dtype {
    const fn size(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
    fn value(self, b: &[u8]) -> f64 {
        match self {
            Self::Bf16 => f64::from(f32::from_bits(
                u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
            )),
            Self::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        }
    }
}

fn upload<'a>(ctx: &'a Context, data: &[u8]) -> Result<Buffer<'a>> {
    let b = Buffer::new(ctx, data.len())?;
    b.upload(data)?;
    Ok(b)
}

struct Xorshift(u32);

impl Xorshift {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        f32::from(u16::try_from(self.0 & 2047).unwrap_or(0)) / 1024.0 - 1.0
    }
}

fn bf16_bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values
        .flat_map(|v| crate::entry_reference::round_bf16(v).to_le_bytes())
        .collect()
}

/// Workspace bytes for `(qk, control)` of a `rows`-row forward.
pub(super) fn workspace_bytes(rows: u32) -> (usize, usize) {
    let chunks = rows.div_ceil(CHUNK) as usize;
    (
        KEY_HEADS as usize * chunks * QK_CHUNK_BYTES,
        VALUE_HEADS as usize * chunks * CONTROL_CHUNK_BYTES,
    )
}

fn poisoned<'a>(ctx: &'a Context, bytes: usize) -> Result<Buffer<'a>> {
    upload(ctx, &vec![0xa5; bytes + GUARD])
}

fn compare(old: &Buffer<'_>, new: &Buffer<'_>, bytes: usize, dtype: Dtype) -> Result<Value> {
    let mut a = vec![0; bytes + GUARD];
    let mut b = a.clone();
    old.download(&mut a)?;
    new.download(&mut b)?;
    let guards = a[bytes..].iter().chain(&b[bytes..]).all(|&x| x == 0xa5);
    let (mut maximum, mut mismatches, mut finite) = (0.0_f64, 0_usize, true);
    for (x, y) in a[..bytes]
        .chunks_exact(dtype.size())
        .zip(b[..bytes].chunks_exact(dtype.size()))
    {
        mismatches += usize::from(x != y);
        let (x, y) = (dtype.value(x), dtype.value(y));
        finite &= x.is_finite() && y.is_finite();
        maximum = maximum.max((x - y).abs());
    }
    Ok(
        json!({"max_abs_diff": maximum, "bit_mismatch_count": mismatches,
        "guards": guards, "finite": finite, "all_passed": guards && finite && mismatches == 0}),
    )
}

fn rows_case(ctx: &Context, module: &Module<'_>, rows: u32) -> Result<Value> {
    let mut rng = Xorshift(0x9e37_79b9 ^ rows);
    let channels = usize::try_from((2 * KEY_HEADS + VALUE_HEADS) * WIDTH)?;
    let count = usize::try_from(rows)?;
    let qkv = upload(
        ctx,
        &bf16_bytes((0..count * channels).map(|_| 3.0 * rng.next())),
    )?;
    let heads = count * VALUE_HEADS as usize;
    let gates: Vec<u8> = (0..heads)
        .flat_map(|_| (-0.25 * (rng.next() + 1.0)).to_le_bytes())
        .collect();
    let (gate, beta) = (
        upload(ctx, &gates)?,
        upload(ctx, &bf16_bytes((0..heads).map(|_| rng.next())))?,
    );
    let elements = count * KEY_HEADS as usize * WIDTH as usize * 4;
    let (q, k) = (poisoned(ctx, elements)?, poisoned(ctx, elements)?);
    let (qk_bytes, control_bytes) = workspace_bytes(rows);
    let [old_qk, new_qk] = [poisoned(ctx, qk_bytes)?, poisoned(ctx, qk_bytes)?];
    let [old_control, new_control] = [poisoned(ctx, control_bytes)?, poisoned(ctx, control_bytes)?];
    let norm = module.function("gdn_qk_norm")?;
    let prepare = module.function("gdn_chunk_ninfer_prepare")?;
    let fused = module.function("gdn_chunk_ninfer_prepare_fused")?;
    let blocks = VALUE_HEADS * rows.div_ceil(CHUNK);
    let [mut qkv_p, mut q_p, mut k_p, mut g_p, mut b_p] =
        [&qkv, &q, &k, &gate, &beta].map(|b| b.pointer());
    let [mut oq, mut oc, mut nq, mut nc] =
        [&old_qk, &old_control, &new_qk, &new_control].map(|b| b.pointer());
    let [mut r, mut kh, mut vh, mut w] = [rows, KEY_HEADS, VALUE_HEADS, WIDTH];
    let erase = |p: &mut u64| std::ptr::from_mut(p).cast::<c_void>();
    let erase32 = |p: &mut u32| std::ptr::from_mut(p).cast::<c_void>();
    // SAFETY: Argument lists match the entry ABIs; all buffers outlive the synchronize.
    unsafe {
        norm.launch(
            [rows * KEY_HEADS, 1, 1],
            [THREADS, 1, 1],
            0,
            &mut [
                erase(&mut qkv_p),
                erase(&mut q_p),
                erase(&mut k_p),
                erase32(&mut r),
                erase32(&mut kh),
                erase32(&mut vh),
                erase32(&mut w),
            ],
        )?;
        prepare.launch(
            [blocks, 1, 1],
            [THREADS, 1, 1],
            0,
            &mut [
                erase(&mut q_p),
                erase(&mut k_p),
                erase(&mut g_p),
                erase(&mut b_p),
                erase(&mut oq),
                erase(&mut oc),
                erase32(&mut r),
                erase32(&mut kh),
                erase32(&mut vh),
            ],
        )?;
        fused.launch(
            [blocks, 1, 1],
            [THREADS, 1, 1],
            0,
            &mut [
                erase(&mut qkv_p),
                erase(&mut g_p),
                erase(&mut b_p),
                erase(&mut nq),
                erase(&mut nc),
                erase32(&mut r),
                erase32(&mut kh),
                erase32(&mut vh),
            ],
        )?;
    }
    ctx.synchronize()?;
    let outputs = [
        compare(&old_qk, &new_qk, qk_bytes, Dtype::Bf16)?,
        compare(&old_control, &new_control, control_bytes, Dtype::F32)?,
    ];
    let passed = outputs.iter().all(|o| o["all_passed"] == true);
    Ok(
        json!({"rows": rows, "kernel": "gdn_chunk_ninfer_prepare_fused",
        "reference": "gdn_qk_norm + gdn_chunk_ninfer_prepare", "outputs": outputs,
        "all_passed": passed, "resources": fused.resources()?,
        "reference_resources": prepare.resources()?}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let checks = [1, 7, 2048]
        .into_iter()
        .map(|rows| rows_case(&ctx, &module, rows))
        .collect::<Result<Vec<_>>>()?;
    let passed = checks.iter().all(|c| c["all_passed"] == true);
    Ok(json!({"all_passed": passed, "checks": checks,
        "reference": "existing gdn_qk_norm and gdn_chunk_ninfer_prepare; bit-identical workspaces",
        "gpu": ctx.info()}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspaces_follow_the_chunk_count() {
        assert_eq!(workspace_bytes(1), (16 * 8192, 48 * 2304));
        assert_eq!(workspace_bytes(16), workspace_bytes(1));
        assert_eq!(workspace_bytes(17), (2 * 16 * 8192, 2 * 48 * 2304));
        assert_eq!(workspace_bytes(2048), (128 * 16 * 8192, 128 * 48 * 2304));
    }

    #[test]
    fn generator_stays_in_unit_range() {
        let mut rng = Xorshift(7);
        assert!(
            (0..1000)
                .map(|_| rng.next())
                .all(|v| (-1.0..1.0).contains(&v))
        );
    }
}
