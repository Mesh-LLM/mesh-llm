//! Compare the GDN verify v2 launches with the existing conv and record kernels.
use super::driver::{Buffer, Context, Function, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 48;
const WIDTH: usize = 128;
const CHANNELS: usize = (2 * KEY_HEADS + VALUE_HEADS) * WIDTH;

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (f32::from(u16::try_from(self.0 & 2047).unwrap_or(0)) - 1024.0) / 512.0
    }
    fn bf16(&mut self, count: usize) -> Vec<u8> {
        (0..count)
            .flat_map(|_| crate::entry_reference::round_bf16(self.next()).to_le_bytes())
            .collect()
    }
    fn f32s(&mut self, count: usize, scale: f32, offset: f32) -> Vec<u8> {
        (0..count)
            .flat_map(|_| (self.next() * scale + offset).to_le_bytes())
            .collect()
    }
}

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

/// A device buffer with `GUARD` poisoned trailing bytes.
struct Region<'a> {
    buffer: Buffer<'a>,
    bytes: usize,
}
impl<'a> Region<'a> {
    fn new(ctx: &'a Context, data: &[u8]) -> Result<Self> {
        let mut padded = data.to_vec();
        padded.resize(data.len() + GUARD, 0xa5);
        let buffer = Buffer::new(ctx, padded.len())?;
        buffer.upload(&padded)?;
        Ok(Self {
            buffer,
            bytes: data.len(),
        })
    }
    fn poisoned(ctx: &'a Context, bytes: usize) -> Result<Self> {
        Self::new(ctx, &vec![0xa5; bytes])
    }
    fn read(&self) -> Result<Vec<u8>> {
        let mut data = vec![0; self.bytes + GUARD];
        self.buffer.download(&mut data)?;
        Ok(data)
    }
}

/// Compare `candidate` against `expected` bytes (or another region's bytes).
fn compare(name: &str, dtype: Dtype, expected: &[u8], candidate: &Region<'_>) -> Result<Value> {
    let got = candidate.read()?;
    let guards = got[candidate.bytes..].iter().all(|&b| b == 0xa5);
    let (mut maximum, mut mismatches, mut finite) = (0.0_f64, 0_usize, true);
    for (a, b) in expected
        .chunks_exact(dtype.size())
        .zip(got[..candidate.bytes].chunks_exact(dtype.size()))
    {
        mismatches += usize::from(a != b);
        let (a, b) = (dtype.value(a), dtype.value(b));
        finite &= a.is_finite() && b.is_finite();
        maximum = maximum.max((a - b).abs());
    }
    Ok(
        json!({"output": name, "max_abs_diff": maximum, "bit_mismatch_count": mismatches,
        "guards": guards, "finite": finite, "all_passed": guards && finite && mismatches == 0}),
    )
}

fn launch(function: &Function<'_, '_>, shape: [[u32; 3]; 2], words: &[u64]) -> Result<()> {
    let mut storage = words.to_vec();
    let mut args: Vec<*mut c_void> = storage
        .iter_mut()
        .map(|w| std::ptr::from_mut(w).cast())
        .collect();
    // SAFETY: Callers pass the exact entry ABI (8-byte pointers, little-endian 4-byte
    // scalars in the low bytes) and retain every buffer until the next synchronize.
    unsafe { function.launch(shape[0], shape[1], 0, &mut args) }
}

fn verdict(case: &str, rows: usize, outputs: Vec<Value>, resources: Value) -> Value {
    let passed = outputs.iter().all(|o| o["all_passed"] == true);
    let max = outputs
        .iter()
        .filter_map(|o| o["max_abs_diff"].as_f64())
        .fold(0.0_f64, f64::max);
    let mismatches: u64 = outputs
        .iter()
        .filter_map(|o| o["bit_mismatch_count"].as_u64())
        .sum();
    json!({"case": case, "rows": rows, "outputs": outputs, "max_abs_diff": max,
        "bit_mismatch_count": mismatches, "all_passed": passed, "resources": resources})
}

fn conv(ctx: &Context, module: &Module<'_>, rows: usize, seed: u32) -> Result<Value> {
    let mut rng = Rng(seed);
    let (input, weight, history) = (
        rng.bf16(rows * CHANNELS),
        rng.bf16(4 * CHANNELS),
        rng.bf16(3 * CHANNELS),
    );
    let old = module.function("causal_conv4_bf16_ninfer_silu")?;
    let new = module.function("gdn_verify_conv_v2")?;
    let (d_input, d_weight, d_history) = (
        Region::new(ctx, &input)?,
        Region::new(ctx, &weight)?,
        Region::new(ctx, &history)?,
    );
    let out_bytes = rows * CHANNELS * 2;
    let (next, out_old, raw, silu) = (
        Region::poisoned(ctx, 3 * CHANNELS * 2)?,
        Region::poisoned(ctx, out_bytes)?,
        Region::poisoned(ctx, rows * CHANNELS * 4)?,
        Region::poisoned(ctx, rows * CHANNELS * 4)?,
    );
    let p = |r: &Region<'_>| r.buffer.pointer();
    let (r, c) = (u64::try_from(rows)?, u64::try_from(CHANNELS)?);
    launch(
        &old,
        [
            [u32::try_from((rows * CHANNELS).div_ceil(256))?, 1, 1],
            [256, 1, 1],
        ],
        &[
            p(&d_input),
            p(&d_weight),
            p(&d_history),
            p(&next),
            p(&out_old),
            p(&raw),
            p(&silu),
            r,
            c,
        ],
    )?;
    let (h_new, pre, qkv, out_new) = (
        Region::new(ctx, &history)?,
        Region::poisoned(ctx, 3 * CHANNELS * 2)?,
        Region::poisoned(ctx, out_bytes)?,
        Region::poisoned(ctx, out_bytes)?,
    );
    launch(
        &new,
        [[u32::try_from(CHANNELS / 64)?, 1, 1], [64, 1, 1]],
        &[
            p(&d_input),
            p(&d_weight),
            p(&h_new),
            p(&pre),
            p(&qkv),
            p(&out_new),
            r,
            c,
        ],
    )?;
    ctx.synchronize()?;
    let expected_out = out_old.read()?;
    let outputs = vec![
        compare("output", Dtype::Bf16, &expected_out[..out_bytes], &out_new)?,
        compare(
            "history",
            Dtype::Bf16,
            &next.read()?[..3 * CHANNELS * 2],
            &h_new,
        )?,
        compare("pre_history", Dtype::Bf16, &history, &pre)?,
        compare("qkv_record", Dtype::Bf16, &input, &qkv)?,
    ];
    Ok(verdict("conv", rows, outputs, json!(new.resources()?)))
}

fn record(ctx: &Context, module: &Module<'_>, rows: usize, seed: u32) -> Result<Value> {
    let mut rng = Rng(seed);
    let (qk, gates) = (rows * KEY_HEADS * WIDTH, rows * VALUE_HEADS);
    let (q, k) = (rng.f32s(qk, 0.1, 0.0), rng.f32s(qk, 0.1, 0.0));
    let qkv = rng.bf16(rows * CHANNELS);
    let (beta, decay) = (rng.bf16(gates), rng.f32s(gates, 0.2, 0.7));
    let state = rng.f32s(VALUE_HEADS * WIDTH * WIDTH, 0.5, 0.0);
    let old = module.function("gdn_recurrent_ninfer_record")?;
    let new = module.function("gdn_recurrent_ninfer_record_v2")?;
    let ins = [&q, &k, &qkv, &beta, &decay].map(|d| Region::new(ctx, d));
    let [d_q, d_k, d_qkv, d_beta, d_decay] = ins;
    let (d_q, d_k, d_qkv, d_beta, d_decay) = (d_q?, d_k?, d_qkv?, d_beta?, d_decay?);
    let out = rows * VALUE_HEADS * WIDTH;
    let make = |state_copy: &[u8]| -> Result<[Region<'_>; 5]> {
        Ok([
            Region::new(ctx, state_copy)?,
            Region::poisoned(ctx, out * 2)?,
            Region::poisoned(ctx, out * 4)?,
            Region::poisoned(ctx, state.len())?,
            Region::poisoned(ctx, out * 4)?,
        ])
    };
    let (a, b) = (make(&state)?, make(&state)?);
    let (k_rec, decay_rec) = (
        Region::poisoned(ctx, qk * 4)?,
        Region::poisoned(ctx, gates * 4)?,
    );
    let p = |r: &Region<'_>| r.buffer.pointer();
    let dims = [u64::try_from(rows)?, 16, 48, 128];
    let shape = [[48, 1, 8], [32, 4, 1]];
    let base = [p(&d_q), p(&d_k), p(&d_qkv), p(&d_beta), p(&d_decay)];
    let words = |set: &[Region<'_>; 5], extra: &[u64]| -> Vec<u64> {
        let mut w = base.to_vec();
        w.extend([p(&set[0]), p(&set[1]), p(&set[2])]);
        w.extend(dims);
        w.extend([p(&set[3]), p(&set[4])]);
        w.extend_from_slice(extra);
        w
    };
    launch(&old, shape, &words(&a, &[]))?;
    launch(&new, shape, &words(&b, &[p(&k_rec), p(&decay_rec)]))?;
    ctx.synchronize()?;
    let kinds = [
        ("state", Dtype::F32),
        ("out", Dtype::Bf16),
        ("unrounded", Dtype::F32),
        ("pre_state", Dtype::F32),
        ("delta", Dtype::F32),
    ];
    let mut outputs = Vec::new();
    for (i, (name, dtype)) in kinds.into_iter().enumerate() {
        let want = a[i].read()?;
        outputs.push(compare(name, dtype, &want[..a[i].bytes], &b[i])?);
    }
    outputs.push(compare("k_record", Dtype::F32, &k, &k_rec)?);
    outputs.push(compare("decay_record", Dtype::F32, &decay, &decay_rec)?);
    Ok(verdict("record", rows, outputs, json!(new.resources()?)))
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut checks = Vec::new();
    for rows in 1..=5 {
        let seed = 97 + u32::try_from(rows)? * 31;
        checks.push(conv(&ctx, &module, rows, seed)?);
        checks.push(record(&ctx, &module, rows, seed + 7)?);
    }
    let passed = checks.iter().all(|c| c["all_passed"] == true);
    Ok(json!({"all_passed": passed, "checks": checks,
        "reference": "existing causal_conv4_bf16_ninfer_silu and gdn_recurrent_ninfer_record; host copies of inputs",
        "gpu": ctx.info()}))
}
