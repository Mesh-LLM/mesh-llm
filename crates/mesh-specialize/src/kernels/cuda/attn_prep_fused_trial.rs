//! Compare the existing prefill preparation kernel chain against the fused entries.
use super::driver::{Buffer, Context, Function, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
const POISON: u8 = 0xa5;
const KV_HEADS: u32 = 4;
const WIDTH: u32 = 256;
const ROTARY: u32 = 64;

fn upload<'a>(ctx: &'a Context, data: &[u8]) -> Result<Buffer<'a>> {
    let b = Buffer::new(ctx, data.len())?;
    b.upload(data)?;
    Ok(b)
}

fn random(ctx: &Context, words: usize, seed: u32) -> Result<Buffer<'_>> {
    let mut state = seed;
    let mut data = Vec::with_capacity(words * 2);
    for _ in 0..words {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let v = (f32::from(u16::try_from(state & 2047)?) - 1024.0) / 512.0;
        data.extend(crate::entry_reference::round_bf16(v).to_le_bytes());
    }
    upload(ctx, &data)
}

#[derive(Clone, Copy)]
enum Dtype {
    Code,
    Bf16,
    F16,
    U32,
}

impl Dtype {
    const fn size(self) -> usize {
        match self {
            Self::Code => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::U32 => 4,
        }
    }
    fn value(self, b: &[u8]) -> f64 {
        match self {
            Self::Code => f64::from(b[0]),
            Self::Bf16 => f64::from(f32::from_bits(
                u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
            )),
            Self::F16 => f16_value(u16::from_le_bytes([b[0], b[1]])),
            Self::U32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        }
    }
}

fn f16_value(bits: u16) -> f64 {
    let (sign, exponent, fraction) = (
        bits >> 15,
        i32::from((bits >> 10) & 31),
        f64::from(bits & 1023),
    );
    let magnitude = match exponent {
        0 => fraction * 2f64.powi(-24),
        31 => f64::INFINITY,
        _ => (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

struct Plane<'a> {
    name: &'static str,
    old: Buffer<'a>,
    new: Buffer<'a>,
    dtype: Dtype,
    bytes: usize,
}

impl<'a> Plane<'a> {
    fn new(ctx: &'a Context, name: &'static str, elements: usize, dtype: Dtype) -> Result<Self> {
        let bytes = elements * dtype.size();
        let data = vec![POISON; bytes + GUARD];
        Ok(Self {
            name,
            old: upload(ctx, &data)?,
            new: upload(ctx, &data)?,
            dtype,
            bytes,
        })
    }

    fn compare(&self) -> Result<Value> {
        let mut old = vec![0; self.bytes + GUARD];
        let mut new = old.clone();
        self.old.download(&mut old)?;
        self.new.download(&mut new)?;
        let guards = old[self.bytes..]
            .iter()
            .chain(&new[self.bytes..])
            .all(|&b| b == POISON);
        let (mut maximum, mut mismatches, mut finite) = (0.0_f64, 0_usize, true);
        let size = self.dtype.size();
        for (a, b) in old[..self.bytes]
            .chunks_exact(size)
            .zip(new[..self.bytes].chunks_exact(size))
        {
            mismatches += usize::from(a != b);
            let (a, b) = (self.dtype.value(a), self.dtype.value(b));
            finite &= a.is_finite() && b.is_finite();
            maximum = maximum.max((a - b).abs());
        }
        Ok(
            json!({"plane": self.name, "max_abs_diff": maximum, "bit_mismatch_count": mismatches,
            "guards": guards, "finite": finite, "all_passed": guards && finite && mismatches == 0}),
        )
    }
}

/// Raw kernel arguments: device pointers and 4-byte scalars in declaration order.
struct Call {
    words: Vec<u64>,
}

impl Call {
    fn new() -> Self {
        Self { words: Vec::new() }
    }
    fn ptr(mut self, b: &Buffer<'_>) -> Self {
        self.words.push(b.pointer());
        self
    }
    fn at(mut self, b: &Buffer<'_>, byte_offset: usize) -> Result<Self> {
        self.words.push(b.pointer() + u64::try_from(byte_offset)?);
        Ok(self)
    }
    fn u32(mut self, v: u32) -> Self {
        self.words.push(u64::from(v));
        self
    }
    fn f32(mut self, v: f32) -> Self {
        self.words.push(u64::from(v.to_bits()));
        self
    }
    fn run(mut self, f: &Function<'_, '_>, grid: u32, block: u32) -> Result<()> {
        let mut args: Vec<*mut c_void> = self
            .words
            .iter_mut()
            .map(|w| std::ptr::from_mut(w).cast())
            .collect();
        // SAFETY: Each case below mirrors the entry ABI and keeps every buffer alive through sync.
        unsafe { f.launch([grid, 1, 1], [block, 1, 1], 0, &mut args) }
    }
}

fn summarize(case: Value, planes: &[Plane<'_>], resources: Value) -> Result<Value> {
    let outputs = planes
        .iter()
        .map(Plane::compare)
        .collect::<Result<Vec<_>>>()?;
    let passed = outputs.iter().all(|o| o["all_passed"] == true);
    let maximum = outputs
        .iter()
        .filter_map(|o| o["max_abs_diff"].as_f64())
        .fold(0.0, f64::max);
    let mismatches: u64 = outputs
        .iter()
        .filter_map(|o| o["bit_mismatch_count"].as_u64())
        .sum();
    Ok(
        json!({"case": case, "outputs": outputs, "max_abs_diff": maximum,
        "bit_mismatch_count": mismatches, "all_passed": passed, "resources": resources}),
    )
}

fn qk(
    ctx: &Context,
    module: &Module<'_>,
    (rows, qh, kh, width): (u32, u32, u32, u32),
) -> Result<Value> {
    let (nq, nk) = (
        usize::try_from(rows * qh * width)?,
        usize::try_from(rows * kh * width)?,
    );
    let half = usize::try_from(rows * ROTARY / 2)?;
    let w = usize::try_from(width)?;
    let (q_in, k_in) = (random(ctx, nq * 2, 29)?, random(ctx, nk, 31)?);
    let (q_weight, k_weight) = (random(ctx, w, 37)?, random(ctx, w, 41)?);
    let (cos, sin) = (random(ctx, half, 43)?, random(ctx, half, 47)?);
    let planes = [
        Plane::new(ctx, "q_out", nq, Dtype::Bf16)?,
        Plane::new(ctx, "gate", nq, Dtype::Bf16)?,
        Plane::new(ctx, "k_out", nk, Dtype::Bf16)?,
    ];
    let old = module.function("attention_qk_prepare")?;
    let new = module.function("attention_prep_qk_fused")?;
    for (input, weight, count, heads, gate, out, aux) in [
        (
            &q_in,
            &q_weight,
            nq,
            qh,
            1,
            &planes[0].old,
            Some(&planes[1].old),
        ),
        (&k_in, &k_weight, nk, kh, 0, &planes[2].old, None),
    ] {
        let diagnostics = (Buffer::new(ctx, count * 2)?, Buffer::new(ctx, count * 4)?);
        let unused_gate = Buffer::new(ctx, count * 2)?;
        Call::new()
            .ptr(input)
            .ptr(weight)
            .ptr(&cos)
            .ptr(&sin)
            .ptr(out)
            .ptr(&diagnostics.0)
            .ptr(&diagnostics.1)
            .ptr(aux.unwrap_or(&unused_gate))
            .u32(rows)
            .u32(heads)
            .u32(width)
            .u32(ROTARY)
            .u32(gate)
            .f32(1.0e-6)
            .run(&old, rows * heads, 256)?;
        ctx.synchronize()?;
    }
    Call::new()
        .ptr(&q_in)
        .ptr(&k_in)
        .ptr(&q_weight)
        .ptr(&k_weight)
        .ptr(&cos)
        .ptr(&sin)
        .ptr(&planes[0].new)
        .ptr(&planes[2].new)
        .ptr(&planes[1].new)
        .u32(rows)
        .u32(qh)
        .u32(kh)
        .u32(width)
        .u32(ROTARY)
        .f32(1.0e-6)
        .run(&new, (rows * (qh + kh)).div_ceil(8), 256)?;
    ctx.synchronize()?;
    summarize(
        json!({"op": "qk", "rows": rows, "q_heads": qh, "kv_heads": kh, "width": width}),
        &planes,
        json!(new.resources()?),
    )
}

struct KvCase {
    rows: u32,
    past: u32,
    rotated: bool,
}

fn kv_planes<'a>(ctx: &'a Context, cache_rows: usize) -> Result<[Plane<'a>; 6]> {
    Ok([
        Plane::new(ctx, "k_codes", cache_rows * 256, Dtype::Code)?,
        Plane::new(ctx, "v_codes", cache_rows * 256, Dtype::Code)?,
        Plane::new(ctx, "k_scales", cache_rows, Dtype::F16)?,
        Plane::new(ctx, "v_scales", cache_rows, Dtype::F16)?,
        Plane::new(ctx, "k_status", cache_rows, Dtype::U32)?,
        Plane::new(ctx, "v_status", cache_rows, Dtype::U32)?,
    ])
}

fn kv(ctx: &Context, module: &Module<'_>, case: &KvCase) -> Result<Value> {
    let count = case.rows * KV_HEADS;
    let capacity = usize::try_from((case.past + case.rows) * KV_HEADS)?;
    let first = usize::try_from(case.past * KV_HEADS)?;
    let n = usize::try_from(count)? * 256;
    let (k, v) = (random(ctx, n, 53)?, random(ctx, n, 59)?);
    let planes = kv_planes(ctx, capacity)?;
    let scratch = (
        Buffer::new(ctx, capacity * 512)?,
        Buffer::new(ctx, capacity * 512)?,
    );
    let append = module.function("attention_kv_append")?;
    let encode = module.function("kv_fp8_encode_bf16_width256")?;
    let hadamard = module.function("kv_fp8_encode_bf16_width256_hadamard")?;
    let new = module.function("attention_prep_kv_encode")?;
    Call::new()
        .ptr(&k)
        .ptr(&v)
        .ptr(&scratch.0)
        .ptr(&scratch.1)
        .u32(case.rows)
        .u32(KV_HEADS)
        .u32(WIDTH)
        .u32(case.past)
        .u32(u32::try_from(capacity / usize::try_from(KV_HEADS)?)?)
        .run(&append, (count * WIDTH).div_ceil(256), 256)?;
    for (index, scratch) in [&scratch.0, &scratch.1].into_iter().enumerate() {
        let side = |p: usize| &planes[p + index].old;
        let (function, block) = if index == 0 && case.rotated {
            (&hadamard, 128)
        } else {
            (&encode, 256)
        };
        Call::new()
            .at(scratch, first * 512)?
            .at(side(0), first * 256)?
            .at(side(2), first * 2)?
            .at(side(4), first * 4)?
            .u32(count)
            .run(function, count, block)?;
    }
    if case.rotated {
        Call::new()
            .at(&k, 0)?
            .at(&planes[0].new, first * 256)?
            .at(&planes[2].new, first * 2)?
            .at(&planes[4].new, first * 4)?
            .u32(count)
            .run(&hadamard, count, 128)?;
    }
    Call::new()
        .ptr(&k)
        .ptr(&v)
        .at(&planes[0].new, first * 256)?
        .at(&planes[1].new, first * 256)?
        .at(&planes[2].new, first * 2)?
        .at(&planes[3].new, first * 2)?
        .at(&planes[4].new, first * 4)?
        .at(&planes[5].new, first * 4)?
        .u32(count)
        .u32(u32::from(!case.rotated))
        .run(&new, count * if case.rotated { 1 } else { 2 }, 256)?;
    ctx.synchronize()?;
    summarize(
        json!({"op": "kv_encode", "rows": case.rows, "past": case.past, "k_rotated": case.rotated}),
        &planes,
        json!(new.resources()?),
    )
}

fn gate(ctx: &Context, module: &Module<'_>, rows: u32) -> Result<Value> {
    let count = rows * 24 * 256;
    let n = usize::try_from(count)?;
    let (attention, gate) = (random(ctx, n, 61)?, random(ctx, n, 67)?);
    let planes = [Plane::new(ctx, "gated", n, Dtype::Bf16)?];
    let old = module.function("attention_gate_bf16")?;
    let new = module.function("attention_gate_fused")?;
    let diagnostics = (
        Buffer::new(ctx, n * 4)?,
        Buffer::new(ctx, n * 2)?,
        Buffer::new(ctx, n * 4)?,
    );
    Call::new()
        .ptr(&attention)
        .ptr(&gate)
        .ptr(&planes[0].old)
        .ptr(&diagnostics.0)
        .ptr(&diagnostics.1)
        .ptr(&diagnostics.2)
        .u32(count)
        .run(&old, count.div_ceil(256), 256)?;
    Call::new()
        .ptr(&attention)
        .ptr(&gate)
        .ptr(&planes[0].new)
        .u32(count)
        .run(&new, count.div_ceil(2048), 256)?;
    ctx.synchronize()?;
    summarize(
        json!({"op": "gate", "rows": rows}),
        &planes,
        json!(new.resources()?),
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
    for rows in [1, 7, 2048] {
        for (qh, kh, width) in [(24, 4, 256), (3, 2, 128)] {
            checks.push(qk(&ctx, &module, (rows, qh, kh, width))?);
        }
        for past in [0, 30719] {
            for rotated in [false, true] {
                checks.push(kv(
                    &ctx,
                    &module,
                    &KvCase {
                        rows,
                        past,
                        rotated,
                    },
                )?);
            }
        }
        checks.push(gate(&ctx, &module, rows)?);
    }
    let passed = checks.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"all_passed": passed, "checks": checks, "class": "EXACT",
        "reference": "existing attention_qk_prepare, attention_kv_append, kv_fp8_encode_bf16_width256[_hadamard], attention_gate_bf16 on identical inputs",
        "gpu": ctx.info()}),
    )
}
