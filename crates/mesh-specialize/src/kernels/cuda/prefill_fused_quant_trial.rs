//! Compare fused rows with the independent, existing separate device entries.
use super::driver::{Buffer, Context, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const WIDTH: usize = 5120;
const GUARD: usize = 64;
const POISON: u8 = 0xa5;

fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

fn fixture(ctx: &Context, count: usize, seed: u32) -> Result<Buffer<'_>> {
    let mut state = seed;
    let mut bytes = Vec::with_capacity(count * 2);
    for i in 0..count {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let value = (f32::from(u16::try_from(state & 4095)?) - 2048.0) / 1024.0;
        // Zero last row, signed-zero group, and ordinary finite rows.
        let bits = if count > WIDTH && i >= count - WIDTH {
            0
        } else if i % WIDTH < 16 {
            0x8000
        } else {
            crate::entry_reference::round_bf16(value)
        };
        bytes.extend(bits.to_le_bytes());
    }
    upload(ctx, &bytes)
}

struct Output<'a> {
    old: Buffer<'a>,
    new: Buffer<'a>,
    bytes: usize,
}

impl<'a> Output<'a> {
    fn new(ctx: &'a Context, bytes: usize) -> Result<Self> {
        let poison = vec![POISON; bytes + GUARD];
        Ok(Self {
            old: upload(ctx, &poison)?,
            new: upload(ctx, &poison)?,
            bytes,
        })
    }

    fn compare(&self, omitted: bool) -> Result<Value> {
        let mut a = vec![0; self.bytes + GUARD];
        let mut b = a.clone();
        self.old.download(&mut a)?;
        self.new.download(&mut b)?;
        Ok(compare(&a, &b, self.bytes, omitted))
    }
}

fn compare(a: &[u8], b: &[u8], bytes: usize, omitted: bool) -> Value {
    let guards = a[bytes..].iter().chain(&b[bytes..]).all(|&v| v == POISON);
    let mismatches = if omitted {
        b[..bytes].iter().filter(|&&v| v != POISON).count()
    } else {
        a[..bytes]
            .iter()
            .zip(&b[..bytes])
            .filter(|(a, b)| a != b)
            .count()
    };
    json!({"all_passed": guards && mismatches == 0, "bitwise_byte_mismatches": mismatches,
        "guards": guards, "omitted_plane_untouched": omitted && mismatches == 0})
}

fn launch(
    module: &Module<'_>,
    name: &str,
    rows: u32,
    threads: u32,
    mut values: Vec<u64>,
) -> Result<()> {
    let mut args: Vec<*mut c_void> = values
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    // SAFETY: Callers supply the exact ABI in little-endian u64 storage. The owned
    // buffers outlive Context::synchronize in the case, and grids cover their extents.
    unsafe {
        module
            .function(name)?
            .launch([rows, 1, 1], [threads, 1, 1], 0, &mut args)
    }
}

struct Case {
    kernel: &'static str,
    rows: u32,
    residual: bool,
    nvfp4: bool,
    keep: bool,
    scale: f32,
}

fn case(ctx: &Context, module: &Module<'_>, c: Case) -> Result<Value> {
    let n = usize::try_from(c.rows)? * WIDTH;
    let input = fixture(ctx, n, 71)?;
    let branch = fixture(ctx, n, 73)?;
    let weight = fixture(ctx, WIDTH * 2, 79)?;
    let weight = weight.pointer();
    // Reversed source rows exercise the embedding-norm gather, not just identity IDs.
    let ids: Vec<u8> = (0..c.rows).rev().flat_map(u32::to_le_bytes).collect();
    let ids = upload(ctx, &ids)?;
    let sum = Output::new(ctx, n * 2)?;
    let norm = Output::new(ctx, n * 2)?;
    let codes = Output::new(ctx, if c.nvfp4 { n / 2 } else { n })?;
    let scales = Output::new(
        ctx,
        if c.nvfp4 {
            n / 16
        } else {
            usize::try_from(c.rows)? * 4
        },
    )?;
    let effective = Output::new(ctx, n / 16 * 4)?;
    let norm_name = if c.residual {
        "residual_norm_bf16_prefill"
    } else {
        "embedding_norm_bf16_prefill"
    };
    let second = if c.residual {
        branch.pointer()
    } else {
        ids.pointer()
    };
    launch(
        module,
        norm_name,
        c.rows,
        256,
        vec![
            input.pointer(),
            second,
            weight,
            sum.old.pointer(),
            norm.old.pointer(),
            0,
            u64::try_from(WIDTH)?,
            u64::from(1.0e-6_f32.to_bits()),
        ],
    )?;
    separate_quantize(module, &c, &norm, &codes, &scales, &effective)?;
    launch(
        module,
        c.kernel,
        c.rows,
        256,
        vec![
            input.pointer(),
            if c.residual { 0 } else { ids.pointer() },
            if c.residual { branch.pointer() } else { 0 },
            weight,
            sum.new.pointer(),
            if c.keep { norm.new.pointer() } else { 0 },
            codes.new.pointer(),
            scales.new.pointer(),
            effective.new.pointer(),
            u64::from(c.scale.to_bits()),
            u64::from(c.nvfp4),
        ],
    )?;
    ctx.synchronize()?;
    let outputs = json!({"residual": sum.compare(false)?, "normalized": norm.compare(!c.keep)?,
        "codes": codes.compare(false)?, "scales": scales.compare(false)?,
        "effective": effective.compare(!c.nvfp4)?});
    let passed = outputs
        .as_object()
        .is_some_and(|o| o.values().all(|v| v["all_passed"] == true));
    Ok(
        json!({"kernel": c.kernel, "rows": c.rows, "residual_add": c.residual, "nvfp4": c.nvfp4,
        "keep_bf16": c.keep, "global_scale": c.scale, "all_passed": passed, "outputs": outputs}),
    )
}

fn separate_quantize(
    module: &Module<'_>,
    c: &Case,
    norm: &Output<'_>,
    codes: &Output<'_>,
    scales: &Output<'_>,
    effective: &Output<'_>,
) -> Result<()> {
    if !c.nvfp4 {
        return launch(
            module,
            "fp8_quantize_bf16_rows",
            c.rows,
            256,
            vec![
                norm.old.pointer(),
                codes.old.pointer(),
                scales.old.pointer(),
                u64::try_from(WIDTH)?,
            ],
        );
    }
    // Respect the standalone NVFP4 quantizer's maximum 2048-row launch contract.
    let mut start = 0;
    while start < c.rows {
        let rows = (c.rows - start).min(2048);
        let values = u64::from(start) * u64::try_from(WIDTH)?;
        launch(
            module,
            "nvfp4_quantize_ninfer",
            (rows * 320).div_ceil(256),
            256,
            vec![
                norm.old.pointer() + values * 2,
                codes.old.pointer() + values / 2,
                scales.old.pointer() + values / 16,
                effective.old.pointer() + values / 4,
                u64::from(rows),
                u64::try_from(WIDTH)?,
                u64::from(c.scale.to_bits()),
            ],
        )?;
        start += rows;
    }
    Ok(())
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut checks = Vec::new();
    // The packed export (NVFP4 only) is checked against the same separate reference at
    // every row count; 64/65 and 255/256 bracket its host admission.
    for rows in [1, 64, 65, 106, 255, 256, 2047, 2048, 2049] {
        for residual in [false, true] {
            for keep in [false, true] {
                for (nvfp4, scale) in [(false, 1.0), (true, 0.5), (true, 1.0), (true, 16.0)] {
                    for kernel in ["prefill_fused_quant", "prefill_fused_quant_packed"] {
                        if kernel.ends_with("packed") && !nvfp4 {
                            continue;
                        }
                        let c = Case {
                            kernel,
                            rows,
                            residual,
                            keep,
                            nvfp4,
                            scale,
                        };
                        checks.push(case(&ctx, &module, c)?);
                    }
                }
            }
        }
    }
    Ok(
        json!({"all_passed": checks.iter().all(|c| c["all_passed"] == true), "checks": checks,
        "reference": "separate norm_prefill + fp8_quantize_bf16_rows / nvfp4_quantize_ninfer",
        "resources": module.function("prefill_fused_quant")?.resources()?,
        "resources_packed": module.function("prefill_fused_quant_packed")?.resources()?,
        "gpu": ctx.info()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_checker_detects_corruption_and_omitted_writes() {
        let a = vec![POISON; 16 + GUARD];
        let mut b = a.clone();
        assert_eq!(compare(&a, &b, 16, false)["all_passed"], true);
        b[0] ^= 1;
        assert_eq!(compare(&a, &b, 16, false)["all_passed"], false);
        assert_eq!(compare(&a, &b, 16, true)["all_passed"], false);
        b[0] = POISON;
        b[16] = 0;
        assert_eq!(compare(&a, &b, 16, false)["all_passed"], false);
    }
}
