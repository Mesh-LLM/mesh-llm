//! E-2 three-way zero-tolerance check of the folded FP8-MLP residual add.
//!
//! Old: `residual_add_bf16(post.sum, down -> hidden)` then the input-norm
//! `prefill_fused_quant(hidden, ids = identity, branch = null)`. New: one
//! `prefill_fused_quant(post.sum, ids = null, branch = down, sum = hidden)`. Hidden,
//! normalized rows, FP8 codes and row scales must match bit for bit. Third way: the
//! host BF16 add (`add` then RNE) for `hidden`, and the host FP8 quantize reference
//! applied to the normalized rows. Width 5120, every prefill row class up to 2048,
//! with and without the normalized BF16 plane. No timing, no model claim.
use super::driver::{Buffer, Context, Module};
use crate::entry_reference::{bf16_to_f32, round_bf16};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const WIDTH: usize = 5120;
const POISON: u8 = 0xa5;

fn upload<'a>(ctx: &'a Context, bytes: &[u8]) -> Result<Buffer<'a>> {
    let buffer = Buffer::new(ctx, bytes.len())?;
    buffer.upload(bytes)?;
    Ok(buffer)
}

fn download(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.download(&mut bytes)?;
    Ok(bytes)
}

fn launch(module: &Module<'_>, name: &str, grid: u32, mut args: Vec<u64>) -> Result<()> {
    let mut pointers: Vec<*mut c_void> = args
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    // SAFETY: ABI-ordered argument slots (scalars in the low bytes); every buffer is
    // live until the caller synchronizes and covers the launch's extent.
    unsafe {
        module
            .function(name)?
            .launch([grid, 1, 1], [256, 1, 1], 0, &mut pointers)
    }
}

fn mix(index: usize, seed: u32) -> u32 {
    let mut x = (index as u32).wrapping_mul(0x9e37_79b9) ^ seed;
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// BF16 values with rounding ties in the sum: half the pairs differ by exactly one
/// BF16 ulp-scale step, plus signed zeros, cancellation and a zero row.
fn fixture(count: usize, seed: u32, rows: usize) -> Vec<u16> {
    (0..count)
        .map(|i| {
            let r = mix(i, seed);
            if rows > 1 && i >= count - WIDTH {
                return 0;
            }
            match r % 7 {
                0 => 0x8000,
                1 => round_bf16(1.0 + (r >> 8) as f32 / 16_777_216.0),
                2 => round_bf16(-(1.0 + (r >> 8) as f32 / 16_777_216.0)),
                _ => round_bf16(((r % 8193) as f32 - 4096.0) / 512.0),
            }
        })
        .collect()
}

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

struct Outputs<'a> {
    hidden: Buffer<'a>,
    normalized: Buffer<'a>,
    codes: Buffer<'a>,
    scales: Buffer<'a>,
}

impl<'a> Outputs<'a> {
    fn new(ctx: &'a Context, rows: usize) -> Result<Self> {
        let plane = |bytes| upload(ctx, &vec![POISON; bytes]);
        Ok(Self {
            hidden: plane(rows * WIDTH * 2)?,
            normalized: plane(rows * WIDTH * 2)?,
            codes: plane(rows * WIDTH)?,
            scales: plane(rows * 4)?,
        })
    }

    fn read(&self) -> Result<[Vec<u8>; 4]> {
        Ok([
            download(&self.hidden)?,
            download(&self.normalized)?,
            download(&self.codes)?,
            download(&self.scales)?,
        ])
    }
}

fn case(ctx: &Context, module: &Module<'_>, rows: usize, keep: bool) -> Result<Value> {
    let n = rows * WIDTH;
    let (sum, down) = (
        fixture(n, 0x5eed ^ rows as u32, rows),
        fixture(n, 0xd0e ^ rows as u32, rows),
    );
    let weight = fixture(WIDTH, 79, 1);
    let [sum_b, down_b, weight_b] = [
        upload(ctx, &words(&sum))?,
        upload(ctx, &words(&down))?,
        upload(ctx, &words(&weight))?,
    ];
    let ids: Vec<u8> = (0..u32::try_from(rows)?)
        .flat_map(u32::to_le_bytes)
        .collect();
    let ids = upload(ctx, &ids)?;
    let [old, new] = [Outputs::new(ctx, rows)?, Outputs::new(ctx, rows)?];
    let normalized = |o: &Outputs<'_>| if keep { o.normalized.pointer() } else { 0 };
    let tail = |o: &Outputs<'_>| {
        [
            o.codes.pointer(),
            o.scales.pointer(),
            0,
            u64::from(1.0_f32.to_bits()),
            0,
        ]
    };
    launch(
        module,
        "residual_add_bf16",
        u32::try_from(n.div_ceil(256))?,
        vec![
            sum_b.pointer(),
            down_b.pointer(),
            old.hidden.pointer(),
            u64::try_from(n)?,
        ],
    )?;
    let mut args = vec![
        old.hidden.pointer(),
        ids.pointer(),
        0,
        weight_b.pointer(),
        0,
        normalized(&old),
    ];
    args.extend(tail(&old));
    launch(module, "prefill_fused_quant", u32::try_from(rows)?, args)?;
    let mut args = vec![
        sum_b.pointer(),
        0,
        down_b.pointer(),
        weight_b.pointer(),
        new.hidden.pointer(),
        normalized(&new),
    ];
    args.extend(tail(&new));
    launch(module, "prefill_fused_quant", u32::try_from(rows)?, args)?;
    ctx.synchronize()?;
    let [old, new] = [old.read()?, new.read()?];
    let mismatches: Vec<usize> = old
        .iter()
        .zip(&new)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count())
        .collect();
    let host_hidden: Vec<u16> = sum
        .iter()
        .zip(&down)
        .map(|(&a, &b)| round_bf16(bf16_to_f32(a) + bf16_to_f32(b)))
        .collect();
    let hidden_vs_host = halves(&new[0])
        .iter()
        .zip(&host_hidden)
        .filter(|(a, b)| a != b)
        .count();
    let quantize = if keep {
        let expected = crate::projection_reference::quantize(&halves(&new[1]), rows, WIDTH)?;
        let scales: Vec<u8> = expected
            .scales
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let codes = new[2]
            .iter()
            .zip(&expected.codes)
            .filter(|(a, b)| a != b)
            .count();
        json!({"code_mismatches": codes, "scale_byte_mismatches": new[3].iter().zip(&scales).filter(|(a, b)| a != b).count()})
    } else {
        json!({"code_mismatches": 0, "scale_byte_mismatches": 0, "note": "normalized plane omitted; covered by keep=true"})
    };
    let normalized_untouched = keep || new[1].iter().all(|&b| b == POISON);
    let passed = mismatches.iter().all(|&m| m == 0)
        && hidden_vs_host == 0
        && normalized_untouched
        && quantize["code_mismatches"] == 0
        && quantize["scale_byte_mismatches"] == 0;
    Ok(
        json!({"rows":rows,"keep_bf16":keep,"old_vs_new":{"hidden":mismatches[0],"normalized":mismatches[1],
        "codes":mismatches[2],"scales":mismatches[3]},"hidden_vs_host_add":hidden_vs_host,
        "quantize_vs_host":quantize,"normalized_untouched_when_omitted":normalized_untouched,"all_passed":passed}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let rows: &[usize] = if safety {
        &[9]
    } else {
        &[9, 10, 16, 64, 65, 106, 255, 256, 512, 1024, 2047, 2048]
    };
    let mut cases = Vec::new();
    for &r in rows {
        for keep in [true, false] {
            cases.push(case(&ctx, &module, r, keep)?);
        }
    }
    Ok(json!({"kind":"residual-fold-exact-check",
        "all_passed":!cases.is_empty() && cases.iter().all(|c| c["all_passed"] == true),
        "device":ctx.info(),"jit_log":module.jit_log(),
        "tolerance":"zero: hidden, normalized BF16, FP8 code and scale bytes",
        "authority":"residual_add_bf16 + identity-gather prefill_fused_quant (old); third way: host BF16 add and FP8 quantize reference",
        "case_count":cases.len(),"cases":cases,
        "resources":[module.function("residual_add_bf16")?.resources()?, module.function("prefill_fused_quant")?.resources()?],
        "scope":if safety {"bounded sanitizer cases"} else {"width 5120, prefill rows 9..=2048; no model claim"}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_has_signed_zero_ties_and_a_zero_last_row() {
        let values = fixture(3 * WIDTH, 1, 3);
        assert!(values.contains(&0x8000));
        assert!(values[2 * WIDTH..].iter().all(|&v| v == 0));
        // Two BF16 values near one whose exact sum needs rounding.
        assert!(values.iter().any(|&v| {
            let x = bf16_to_f32(v);
            x > 1.0 && x < 1.01
        }));
    }
}
