//! Check-only CHANGED rsqrt trial against independent f64 oracles and exact entries.
use super::driver::{Buffer, Context, Function, Module};
use crate::kernels::prefill_norm_rsqrt_reference as reference;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 64;
const POISON: u8 = 0xa5;

struct Guarded<'a> {
    buffer: Buffer<'a>,
    image: Vec<u8>,
}

impl<'a> Guarded<'a> {
    fn new(ctx: &'a Context, bytes: &[u8]) -> Result<Self> {
        let mut image = vec![POISON; GUARD];
        image.extend_from_slice(bytes);
        image.extend([POISON; GUARD]);
        let buffer = Buffer::new(ctx, image.len())?;
        buffer.upload(&image)?;
        Ok(Self { buffer, image })
    }

    fn pointer(&self) -> u64 {
        self.buffer.pointer() + 64
    }

    fn read(&self, unchanged: bool) -> Result<Vec<u16>> {
        let mut actual = vec![0; self.image.len()];
        self.buffer.download(&mut actual)?;
        ensure!(guards_pass(&actual), "rsqrt trial clobbered guard");
        if unchanged {
            ensure!(
                actual == self.image,
                "rsqrt trial modified read-only or ignored buffer"
            );
        }
        Ok(actual[GUARD..actual.len() - GUARD]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| u16::from_le_bytes(*w))
            .collect())
    }
}

fn guards_pass(bytes: &[u8]) -> bool {
    bytes.len() >= 2 * GUARD
        && bytes[..GUARD]
            .iter()
            .chain(&bytes[bytes.len() - GUARD..])
            .all(|&b| b == POISON)
}

fn launch(function: &Function<'_, '_>, pointers: [u64; 6], rows: usize) -> Result<()> {
    let mut pointers = pointers;
    let mut width = u32::try_from(reference::WIDTH)?;
    let mut epsilon = reference::EPSILON;
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .collect();
    args.push(std::ptr::from_mut(&mut width).cast());
    args.push(std::ptr::from_mut(&mut epsilon).cast());
    // SAFETY: Callers allocate guarded aligned extents for all six ABI arguments.
    // Identity tokens are used for the sole allowed table/copy alias. All buffers
    // remain live through the immediately following context synchronization.
    unsafe { function.launch([u32::try_from(rows)?, 1, 1], [256, 1, 1], 0, &mut args) }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Residual,
    Embedding,
    Null,
    Alias,
}

struct Observed {
    normalized: Vec<u16>,
    copy: Option<Vec<u16>>,
    resources: Value,
}

fn observe(
    ctx: &Context,
    module: &Module<'_>,
    input: &reference::Inputs,
    rows: usize,
    mode: Mode,
    rsqrt: bool,
) -> Result<Observed> {
    let count = rows * reference::WIDTH;
    let source = Guarded::new(ctx, &reference::bytes(&input.residual))?;
    let branch = Guarded::new(ctx, &reference::bytes(&input.branch))?;
    let weight = Guarded::new(ctx, &reference::bytes(&input.weight))?;
    let ids: Vec<_> = (0..rows).map(u32::try_from).collect::<Result<_, _>>()?;
    let ids = Guarded::new(
        ctx,
        &ids.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let copy = Guarded::new(ctx, &vec![POISON; count * 2])?;
    let normalized = Guarded::new(ctx, &vec![POISON; count * 2])?;
    let raw = Guarded::new(ctx, &[POISON; 16])?;
    let names = if rsqrt {
        [
            "residual_norm_bf16_prefill_rsqrt",
            "embedding_norm_bf16_prefill_rsqrt",
        ]
    } else {
        ["residual_norm_bf16_prefill", "embedding_norm_bf16_prefill"]
    };
    let (name, second, copy_pointer) = match mode {
        Mode::Residual => (names[0], branch.pointer(), copy.pointer()),
        Mode::Embedding => (names[1], ids.pointer(), copy.pointer()),
        Mode::Null => (names[1], ids.pointer(), 0),
        Mode::Alias => (names[1], ids.pointer(), source.pointer()),
    };
    let function = module.function(name)?;
    launch(
        &function,
        [
            source.pointer(),
            second,
            weight.pointer(),
            copy_pointer,
            normalized.pointer(),
            raw.pointer(),
        ],
        rows,
    )?;
    ctx.synchronize()?;
    // The identity alias must preserve the original source byte for byte, not just
    // agree with another GPU implementation that might share a copy bug.
    let source_words = source.read(true)?;
    branch.read(true)?;
    weight.read(true)?;
    ids.read(true)?;
    raw.read(true)?;
    let copy = match mode {
        Mode::Residual | Mode::Embedding => Some(copy.read(false)?),
        Mode::Null => {
            copy.read(true)?;
            None
        }
        Mode::Alias => {
            copy.read(true)?;
            Some(source_words)
        }
    };
    Ok(Observed {
        normalized: normalized.read(false)?,
        copy,
        resources: serde_json::to_value(function.resources()?)?,
    })
}

fn case(
    ctx: &Context,
    module: &Module<'_>,
    rows: usize,
    kind: reference::Fixture,
    mode: Mode,
) -> Result<Value> {
    let input = reference::fixture(rows, kind);
    let expected = reference::oracle(&input, rows, matches!(mode, Mode::Residual))?;
    let exact = observe(ctx, module, &input, rows, mode, false)?;
    let candidate = observe(ctx, module, &input, rows, mode, true)?;
    // Both paths must independently meet the established oracle bound. Bitwise
    // normalized differences are diagnostic only because this lane is CHANGED.
    reference::check(&exact.normalized, &expected.unrounded)?;
    reference::check(&candidate.normalized, &expected.unrounded)?;
    for observed in [&exact, &candidate] {
        if let Some(copy) = &observed.copy {
            ensure!(
                copy == &expected.residual,
                "rsqrt residual copy bytes differ from oracle"
            );
        }
    }
    ensure!(
        exact.copy == candidate.copy,
        "rsqrt residual copy differs from exact entry"
    );
    let mismatches = exact
        .normalized
        .iter()
        .zip(&candidate.normalized)
        .filter(|(a, b)| a != b)
        .count();
    Ok(
        json!({"rows": rows, "fixture": format!("{kind:?}"), "mode": format!("{mode:?}"),
        "all_passed": true, "guards": true, "inputs_unchanged": true,
        "ignored_raw_unchanged": true, "residual_copy_exact": true,
        "normalized_bf16_bit_differences": mismatches,
        "exact_resources": exact.resources, "rsqrt_resources": candidate.resources}),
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
    for rows in reference::ROWS {
        for kind in [
            reference::Fixture::Zero,
            reference::Fixture::Large,
            reference::Fixture::Cancellation,
        ] {
            for mode in [Mode::Residual, Mode::Embedding, Mode::Null, Mode::Alias] {
                checks.push(case(&ctx, &module, rows, kind, mode)?);
            }
        }
    }
    Ok(
        json!({"all_passed": true, "classification": "CHANGED", "checks": checks,
        "width": reference::WIDTH, "gpu": ctx.info(), "timing_collected": false,
        "reference": "independent established CPU f64 norm oracles; exact residual bytes; normalized BF16 rounding-cell intersection with 2e-6 + 2e-6*abs(reference), at most one BF16 ULP",
        "limitation": "norm entries do not write FP32 intermediates; this checks observable BF16 outputs, not the hidden FP32 value"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_reject_prefix_suffix_and_truncated_images() {
        let image = vec![POISON; GUARD * 2 + 2];
        assert!(guards_pass(&image));
        let mut damaged = image.clone();
        damaged[0] = 0;
        assert!(!guards_pass(&damaged));
        let mut damaged = image;
        let last = damaged.len() - 1;
        damaged[last] = 0;
        assert!(!guards_pass(&damaged));
        assert!(!guards_pass(&[POISON; GUARD]));
    }
}
