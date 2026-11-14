//! E-1 three-way zero-tolerance NVFP4 activation-quantize check.
//!
//! Standalone site: old `nvfp4_quantize_ninfer` vs new `nvfp4_quantize_ninfer_packed`
//! (effective plane written, and null) vs the independent host reference
//! `nvfp4_quantize_reference::run`, at both model widths (5120 gate/up input, 17408 down
//! input) and every row-count class up to the 2048-row capacity. Fused site: old
//! `prefill_fused_quant` vs new `prefill_fused_quant_packed` with a null effective plane
//! at every row count, both against the host reference applied to the old kernel's
//! normalized rows. Codes and scales must match bit for bit; a null effective plane
//! must leave its guard bytes untouched. No timing, no model claim.
use super::driver::{Buffer, Context, Module};
use crate::{entry_reference::round_bf16, nvfp4_quantize_reference as reference};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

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

/// BF16 activations: per group, one of random, all-zero (scale fallback), signed zeros,
/// a wide dynamic range, and exact E2M1 ties (`k/4` multiples of a power-of-two amax).
fn fixture(count: usize, seed: u32) -> Vec<u16> {
    (0..count)
        .map(|i| {
            let group = i / 16;
            let r = mix(i, seed);
            let sign = if r & 1 == 0 { 1.0 } else { -1.0 };
            let value = match mix(group, seed ^ 0x55) % 6 {
                0 => return 0,
                1 => return if r & 1 == 0 { 0 } else { 0x8000 },
                2 => sign * f32::from_bits(0x3000_0000 + (r % 0x1800_0000)),
                3 if i % 16 == 0 => sign * 6.0,
                3 => sign * (r % 25) as f32 * 0.25,
                _ => sign * ((r % 8193) as f32 - 4096.0) / 1024.0,
            };
            round_bf16(value)
        })
        .collect()
}

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Planes<'a> {
    codes: Buffer<'a>,
    scales: Buffer<'a>,
    effective: Buffer<'a>,
}

impl<'a> Planes<'a> {
    fn new(ctx: &'a Context, values: usize) -> Result<Self> {
        Ok(Self {
            codes: upload(ctx, &vec![POISON; values / 2])?,
            scales: upload(ctx, &vec![POISON; values / 16])?,
            effective: upload(ctx, &vec![POISON; values / 16 * 4])?,
        })
    }

    fn read(&self) -> Result<[Vec<u8>; 3]> {
        Ok([
            download(&self.codes)?,
            download(&self.scales)?,
            download(&self.effective)?,
        ])
    }
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

/// Compare one set of planes with the reference; `effective: None` requires a
/// fully untouched effective plane.
fn verdict(actual: &[Vec<u8>; 3], expected: &reference::Quantized, effective: bool) -> Value {
    let expected_effective: Vec<u8> = expected
        .effective
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let codes = differing(&actual[0], &expected.packed);
    let scales = differing(&actual[1], &expected.scales);
    let plane = if effective {
        differing(&actual[2], &expected_effective)
    } else {
        actual[2].iter().filter(|&&b| b != POISON).count()
    };
    json!({"passed": codes == 0 && scales == 0 && plane == 0, "code_byte_mismatches": codes,
        "scale_byte_mismatches": scales, "effective_mismatches_or_writes": plane,
        "effective_written": effective})
}

fn standalone(
    ctx: &Context,
    module: &Module<'_>,
    [rows, width]: [usize; 2],
    scale: f32,
) -> Result<Value> {
    let input = fixture(rows * width, 0x0e1 ^ (rows * 31 + width) as u32);
    let expected = reference::run(&input, rows, width, scale)?;
    let device = upload(ctx, &words(&input))?;
    let planes = [
        Planes::new(ctx, rows * width)?,
        Planes::new(ctx, rows * width)?,
        Planes::new(ctx, rows * width)?,
    ];
    let grid = u32::try_from((rows * width / 16).div_ceil(256))?;
    let entries = [
        ("nvfp4_quantize_ninfer", true),
        ("nvfp4_quantize_ninfer_packed", true),
        ("nvfp4_quantize_ninfer_packed", false),
    ];
    for ((name, effective), p) in entries.iter().zip(&planes) {
        let plane = if *effective { p.effective.pointer() } else { 0 };
        let args = vec![
            device.pointer(),
            p.codes.pointer(),
            p.scales.pointer(),
            plane,
            u64::try_from(rows)?,
            u64::try_from(width)?,
            u64::from(scale.to_bits()),
        ];
        launch(module, name, grid, args)?;
    }
    ctx.synchronize()?;
    let [old, new, null] = [planes[0].read()?, planes[1].read()?, planes[2].read()?];
    let checks = [
        ("old_vs_reference", verdict(&old, &expected, true)),
        ("new_vs_reference", verdict(&new, &expected, true)),
        (
            "new_null_effective_vs_reference",
            verdict(&null, &expected, false),
        ),
    ];
    let old_vs_new = old
        .iter()
        .zip(&new)
        .map(|(a, b)| differing(a, b))
        .sum::<usize>();
    let passed = old_vs_new == 0 && checks.iter().all(|(_, c)| c["passed"] == true);
    let mut row = serde_json::Map::new();
    for (name, check) in checks {
        row.insert(name.into(), check);
    }
    Ok(
        json!({"site":"standalone","rows":rows,"width":width,"global_scale":scale,
        "old_vs_new_byte_mismatches":old_vs_new,"checks":row,"all_passed":passed}),
    )
}

/// Fused norm site at width 5120: old entry with the effective plane vs packed entry
/// without it; both checked against the reference on the old kernel's normalized rows.
fn fused(ctx: &Context, module: &Module<'_>, rows: usize, scale: f32) -> Result<Value> {
    const WIDTH: usize = 5120;
    let input = upload(ctx, &words(&fixture(rows * WIDTH, 71)))?;
    let branch = upload(ctx, &words(&fixture(rows * WIDTH, 73)))?;
    let weight = upload(ctx, &words(&fixture(WIDTH, 79)))?;
    let normalized = upload(ctx, &vec![POISON; rows * WIDTH * 2])?;
    let sums = [
        upload(ctx, &vec![POISON; rows * WIDTH * 2])?,
        upload(ctx, &vec![POISON; rows * WIDTH * 2])?,
    ];
    let planes = [
        Planes::new(ctx, rows * WIDTH)?,
        Planes::new(ctx, rows * WIDTH)?,
    ];
    for (index, (name, p)) in ["prefill_fused_quant", "prefill_fused_quant_packed"]
        .iter()
        .zip(&planes)
        .enumerate()
    {
        let (norm, effective) = if index == 0 {
            (normalized.pointer(), p.effective.pointer())
        } else {
            (0, 0)
        };
        let args = vec![
            input.pointer(),
            0,
            branch.pointer(),
            weight.pointer(),
            sums[index].pointer(),
            norm,
            p.codes.pointer(),
            p.scales.pointer(),
            effective,
            u64::from(scale.to_bits()),
            1,
        ];
        launch(module, name, u32::try_from(rows)?, args)?;
    }
    ctx.synchronize()?;
    let rows_bf16: Vec<u16> = download(&normalized)?
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let expected = reference::run(&rows_bf16, rows, WIDTH, scale)?;
    let [old, new] = [planes[0].read()?, planes[1].read()?];
    let sums_equal = download(&sums[0])? == download(&sums[1])?;
    let checks = [
        ("old_vs_reference", verdict(&old, &expected, true)),
        (
            "new_null_effective_vs_reference",
            verdict(&new, &expected, false),
        ),
    ];
    let old_vs_new = differing(&old[0], &new[0]) + differing(&old[1], &new[1]);
    let passed = sums_equal && old_vs_new == 0 && checks.iter().all(|(_, c)| c["passed"] == true);
    let mut row = serde_json::Map::new();
    for (name, check) in checks {
        row.insert(name.into(), check);
    }
    Ok(
        json!({"site":"fused_norm","rows":rows,"width":WIDTH,"global_scale":scale,"residual_sums_equal":sums_equal,
        "old_vs_new_code_scale_mismatches":old_vs_new,"checks":row,"all_passed":passed}),
    )
}

/// Row counts: edges of every prefill/verify class and the 2048-row capacity.
fn row_counts(safety: bool) -> &'static [usize] {
    if safety {
        &[1, 9]
    } else {
        &[1, 2, 5, 8, 9, 64, 65, 106, 255, 256, 512, 1024, 2047, 2048]
    }
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let mut cases = Vec::new();
    for &rows in row_counts(safety) {
        for scale in [0.5_f32, 1.0, 64.0] {
            for width in [5120, 17408] {
                cases.push(standalone(&ctx, &module, [rows, width], scale)?);
            }
            cases.push(fused(&ctx, &module, rows, scale)?);
        }
    }
    let resources: Vec<Value> = [
        "nvfp4_quantize_ninfer",
        "nvfp4_quantize_ninfer_packed",
        "prefill_fused_quant",
        "prefill_fused_quant_packed",
    ]
    .iter()
    .map(|name| Ok(json!({"entry":name,"resources":module.function(name)?.resources()?})))
    .collect::<Result<_>>()?;
    Ok(json!({"kind":"nvfp4-quantize-packed-exact-check",
        "all_passed":!cases.is_empty() && cases.iter().all(|c| c["all_passed"] == true),
        "device":ctx.info(),"jit_log":module.jit_log(),
        "tolerance":"zero: every code and scale byte; effective bytes when written, untouched when null",
        "authority":"nvfp4_quantize_ninfer / prefill_fused_quant (old); third way: host nvfp4_quantize_reference",
        "case_count":cases.len(),"cases":cases,"resources":resources,
        "scope":if safety {"bounded sanitizer cases"} else {"both model widths, every row class to 2048; no model claim"}}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_covers_zero_groups_signed_zero_and_ties() {
        let values = fixture(16 * 600, 7);
        let groups: Vec<&[u16]> = values.chunks(16).collect();
        assert!(groups.iter().any(|g| g.iter().all(|&v| v == 0)));
        assert!(values.contains(&0x8000));
        // A tie group: amax 6 and a value at an E2M1 midpoint (1.25 = between 1 and 1.5).
        assert!(
            groups
                .iter()
                .any(|g| g.contains(&round_bf16(6.0)) && g.contains(&round_bf16(1.25)))
        );
        let quantized = reference::run(&values, 600, 16, 1.0).unwrap();
        assert_eq!(quantized.scales.len(), 600);
    }

    #[test]
    fn verdict_rejects_a_written_null_plane() {
        let expected = reference::run(&fixture(32, 3), 1, 32, 1.0).unwrap();
        let effective: Vec<u8> = expected
            .effective
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let good = [
            expected.packed.clone(),
            expected.scales.clone(),
            vec![POISON; 8],
        ];
        assert_eq!(verdict(&good, &expected, false)["passed"], true);
        let written = [expected.packed.clone(), expected.scales.clone(), effective];
        assert_eq!(verdict(&written, &expected, false)["passed"], false);
        assert_eq!(verdict(&written, &expected, true)["passed"], true);
    }
}
