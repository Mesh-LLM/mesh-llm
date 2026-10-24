//! Compare independently compiled legacy kernels against row-oriented entries.
//! The flag selects only the quantize and GDN Q/K norm entries (see
//! `prefill_small::selected`); prepare, gate and gated norm stay checked as retained
//! but unselected candidates.
use super::driver::{Buffer, Context, Function, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;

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
    F32,
}

impl Dtype {
    const fn size(self) -> usize {
        match self {
            Self::Code => 1,
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
    fn value(self, b: &[u8]) -> f64 {
        match self {
            Self::Code => f64::from(b[0]),
            Self::Bf16 => f64::from(f32::from_bits(
                u32::from(u16::from_le_bytes([b[0], b[1]])) << 16,
            )),
            Self::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        }
    }
}

struct Output<'a> {
    old: Buffer<'a>,
    new: Buffer<'a>,
    dtype: Dtype,
    bytes: usize,
}
impl<'a> Output<'a> {
    fn new(ctx: &'a Context, elements: usize, dtype: Dtype) -> Result<Self> {
        let bytes = elements * dtype.size();
        let data = vec![0xa5; bytes + GUARD];
        Ok(Self {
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
            .all(|&b| b == 0xa5);
        let mut maximum = 0.0_f64;
        let mut mismatches = 0;
        let mut finite = true;
        for (a, b) in old[..self.bytes]
            .chunks_exact(self.dtype.size())
            .zip(new[..self.bytes].chunks_exact(self.dtype.size()))
        {
            mismatches += usize::from(a != b);
            let (a, b) = (self.dtype.value(a), self.dtype.value(b));
            finite &= a.is_finite() && b.is_finite();
            maximum = maximum.max((a - b).abs());
        }
        Ok(
            json!({"max_abs_diff": maximum, "bit_mismatch_count": mismatches,
            "guards": guards, "finite": finite, "all_passed": guards && finite && mismatches == 0}),
        )
    }
}

struct Case<'a> {
    inputs: Vec<Buffer<'a>>,
    outputs: Vec<Output<'a>>,
    dims: Vec<u32>,
    epsilon: Option<f32>,
    old: &'static str,
    new: &'static str,
    old_grid: u32,
    new_grid: u32,
    old_threads: u32,
}

fn launch(function: &Function<'_, '_>, c: &Case<'_>, candidate: bool) -> Result<()> {
    let mut pointers: Vec<_> = c.inputs.iter().map(Buffer::pointer).collect();
    pointers.extend(c.outputs.iter().map(|o| {
        if candidate {
            o.new.pointer()
        } else {
            o.old.pointer()
        }
    }));
    let mut dims = c.dims.clone();
    let mut epsilon = c.epsilon;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .collect();
    args.extend(dims.iter_mut().map(|d| std::ptr::from_mut(d).cast()));
    if let Some(e) = &mut epsilon {
        args.push(std::ptr::from_mut(e).cast());
    }
    let grid = if candidate { c.new_grid } else { c.old_grid };
    let threads = if candidate { 256 } else { c.old_threads };
    // SAFETY: Cases below specify exact entry ABIs and retain all buffers through sync.
    unsafe { function.launch([grid, 1, 1], [threads, 1, 1], 0, &mut args) }
}

fn compare(ctx: &Context, module: &Module<'_>, rows: u32, c: Case<'_>) -> Result<Value> {
    let old = module.function(c.old)?;
    let new = module.function(c.new)?;
    launch(&old, &c, false)?;
    launch(&new, &c, true)?;
    ctx.synchronize()?;
    let outputs = c
        .outputs
        .iter()
        .map(Output::compare)
        .collect::<Result<Vec<_>>>()?;
    let passed = outputs.iter().all(|o| o["all_passed"] == true);
    let max_abs_diff = outputs
        .iter()
        .filter_map(|o| o["max_abs_diff"].as_f64())
        .fold(0.0_f64, f64::max);
    let bit_mismatch_count: u64 = outputs
        .iter()
        .filter_map(|o| o["bit_mismatch_count"].as_u64())
        .sum();
    Ok(
        json!({"rows":rows,"kernel":c.new,"reference":c.old,"outputs":outputs,
        "dims":c.dims,"max_abs_diff":max_abs_diff,"bit_mismatch_count":bit_mismatch_count,
        "all_passed":passed,"resources":new.resources()?}),
    )
}

fn quantize(ctx: &Context, rows: u32, width: u32) -> Result<Case<'_>> {
    let n = usize::try_from(rows * width)?;
    Ok(Case {
        inputs: vec![random(ctx, n, 19)?],
        outputs: vec![
            Output::new(ctx, n, Dtype::Code)?,
            Output::new(ctx, usize::try_from(rows)?, Dtype::F32)?,
        ],
        dims: vec![width],
        epsilon: None,
        old: "fp8_quantize_bf16",
        new: "fp8_quantize_bf16_rows",
        old_grid: rows,
        new_grid: rows,
        old_threads: 256,
    })
}

fn gdn(ctx: &Context, rows: u32, width: u32) -> Result<Case<'_>> {
    let n = usize::try_from(rows * 16 * width)?;
    Ok(Case {
        inputs: vec![random(ctx, usize::try_from(rows * 80 * width)?, 23)?],
        outputs: vec![
            Output::new(ctx, n, Dtype::F32)?,
            Output::new(ctx, n, Dtype::F32)?,
        ],
        dims: vec![rows, 16, 48, width],
        epsilon: None,
        old: "gdn_qk_norm",
        new: "gdn_qk_norm_rows",
        old_grid: rows * 16,
        new_grid: (rows * 16).div_ceil(8),
        old_threads: 256,
    })
}

fn prepare(ctx: &Context, rows: u32, heads: u32, width: u32, with_gate: u32) -> Result<Case<'_>> {
    let n = usize::try_from(rows * heads * width)?;
    let rotary = 64;
    Ok(Case {
        inputs: vec![
            random(ctx, n * usize::try_from(1 + with_gate)?, 29)?,
            random(ctx, usize::try_from(width)?, 31)?,
            random(ctx, usize::try_from(rows * rotary / 2)?, 37)?,
            random(ctx, usize::try_from(rows * rotary / 2)?, 41)?,
        ],
        outputs: vec![
            Output::new(ctx, n, Dtype::Bf16)?,
            Output::new(ctx, n, Dtype::Bf16)?,
            Output::new(ctx, n, Dtype::F32)?,
            Output::new(ctx, n, Dtype::Bf16)?,
        ],
        dims: vec![rows, heads, width, rotary, with_gate],
        epsilon: Some(1.0e-6),
        old: "attention_qk_prepare",
        new: "attention_qk_prepare_rows",
        old_grid: rows * heads,
        new_grid: (rows * heads).div_ceil(8),
        old_threads: 256,
    })
}

fn gate(ctx: &Context, rows: u32) -> Result<Case<'_>> {
    let count = rows * 24 * 256;
    let n = usize::try_from(count)?;
    Ok(Case {
        inputs: vec![random(ctx, n, 43)?, random(ctx, n, 47)?],
        outputs: vec![
            Output::new(ctx, n, Dtype::Bf16)?,
            Output::new(ctx, n, Dtype::F32)?,
            Output::new(ctx, n, Dtype::Bf16)?,
            Output::new(ctx, n, Dtype::F32)?,
        ],
        dims: vec![count],
        epsilon: None,
        old: "attention_gate_bf16",
        new: "attention_gate_bf16_rows",
        old_grid: count.div_ceil(256),
        new_grid: count.div_ceil(2048),
        old_threads: 256,
    })
}

fn norm(ctx: &Context, rows: u32) -> Result<Case<'_>> {
    let groups = rows * 48;
    let n = usize::try_from(groups * 128)?;
    Ok(Case {
        inputs: vec![
            random(ctx, n, 53)?,
            random(ctx, n, 59)?,
            random(ctx, 128, 61)?,
        ],
        outputs: vec![Output::new(ctx, n, Dtype::Bf16)?],
        dims: vec![groups],
        epsilon: Some(1.0e-6),
        old: "gdn_gated_rms_norm_ninfer",
        new: "gdn_gated_rms_norm_ninfer_rows",
        old_grid: groups.div_ceil(4),
        new_grid: groups.div_ceil(8),
        old_threads: 128,
    })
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
        for width in [5120, 6144, 17408] {
            checks.push(compare(&ctx, &module, rows, quantize(&ctx, rows, width)?)?);
        }
        for width in [128, 256] {
            checks.push(compare(&ctx, &module, rows, gdn(&ctx, rows, width)?)?);
        }
        for (heads, width, with_gate) in [(24, 256, 1), (4, 256, 0), (3, 128, 1)] {
            checks.push(compare(
                &ctx,
                &module,
                rows,
                prepare(&ctx, rows, heads, width, with_gate)?,
            )?);
        }
        checks.push(compare(&ctx, &module, rows, gate(&ctx, rows)?)?);
        checks.push(compare(&ctx, &module, rows, norm(&ctx, rows)?)?);
    }
    let passed = checks.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"all_passed":passed,"checks":checks,"reference":"existing device kernels; exact FP32 tree and rounding", "gpu":ctx.info()}),
    )
}
