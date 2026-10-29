//! Synthetic projection event costs. Never reported as model throughput.
use super::super::driver::{Buffer, Context, Event, Function, Module};
use crate::kernels::canonical_fp8_rows::{
    self as candidate,
    reference::{Fixture, Pattern},
};
use anyhow::Result;
use serde_json::{Value, json};
use std::ffi::c_void;

pub(super) fn run(ctx: &Context, module: &Module<'_>) -> Result<Value> {
    let mut cases = Vec::new();
    for (n, k) in [(10240, 5120), (6144, 5120), (5120, 6144), (17408, 5120)] {
        for tokens in [1, 2, 3, 4, 5] {
            let fixture = Fixture::new(n, k, tokens, Pattern::RandomFinite);
            let words = |values: &[u16]| {
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            };
            let upload = |bytes: &[u8]| -> Result<Buffer<'_>> {
                let b = Buffer::new(ctx, bytes.len())?;
                b.upload(bytes)?;
                Ok(b)
            };
            let input = upload(&words(&fixture.input))?;
            let weight = upload(&fixture.weight)?;
            let scale = upload(&words(&fixture.scale))?;
            let values = Buffer::new(ctx, tokens * n * 2)?;
            let raw = Buffer::new(ctx, tokens * n * 4)?;
            let pointers = [
                input.pointer(),
                weight.pointer(),
                scale.pointer(),
                values.pointer(),
                raw.pointer(),
            ];
            let dims = [u32::try_from(n)?, u32::try_from(k)?, u32::try_from(tokens)?];
            let ordinary = module.function(candidate::CONTROL)?;
            let canonical = module.function(candidate::KERNEL)?;
            let sliced = module.function("fp8_a16_small_t_w16s1")?;
            let shared = module.function(candidate::SHARED_KERNEL)?;
            let shared_r80 = module.function(candidate::SHARED_KERNEL_R80)?;
            let functions = [&ordinary, &canonical, &sliced, &shared, &shared_r80];
            for (kind, function) in functions.iter().enumerate() {
                enqueue(function, kind, &pointers, dims)?;
            }
            ctx.synchronize()?;
            let start = Event::new(ctx)?;
            let end = Event::new(ctx)?;
            let mut samples = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for pair in 0..7 {
                let order = if pair % 2 == 0 {
                    [0, 1, 2, 3, 4]
                } else {
                    [4, 3, 2, 1, 0]
                };
                for kind in order {
                    start.record()?;
                    for _ in 0..32 {
                        enqueue(functions[kind], kind, &pointers, dims)?;
                    }
                    end.record()?;
                    end.synchronize()?;
                    samples[kind].push(f64::from(end.elapsed_since(&start)?) * 1000.0 / 32.0);
                }
            }
            let median = |values: &[f64]| {
                let mut sorted = values.to_vec();
                sorted.sort_by(f64::total_cmp);
                sorted[sorted.len() / 2]
            };
            cases.push(json!({"n":n,"k":k,"tokens":tokens,"event_us":samples,
                "ordinary_us":median(&samples[0]),"canonical_us":median(&samples[1]),
                "sliced_w16_us":median(&samples[2]),"shared_us":median(&samples[3]),"shared_r80_us":median(&samples[4]),
                "shared_r80_over_canonical":median(&samples[4])/median(&samples[1]),
                "shared_over_canonical":median(&samples[3])/median(&samples[1]),
                "shared_over_ordinary":median(&samples[3])/median(&samples[0]),
                "canonical_over_ordinary":median(&samples[1])/median(&samples[0]),
                "canonical_over_sliced_w16":median(&samples[1])/median(&samples[2])}));
        }
    }
    Ok(json!({"cases":cases,"repetitions_per_event":32,"pairs":7,
        "order":["ordinary-M1-launches","canonical-token-rows","sliced-w16","shared-tokens","shared-tokens-r80"],
        "scope":"synthetic standalone projection GPU events; sliced arithmetic differs; not model throughput"}))
}

fn enqueue(
    function: &Function<'_, '_>,
    kind: usize,
    pointers: &[u64; 5],
    dims: [u32; 3],
) -> Result<()> {
    let [n, k, tokens] = dims;
    for token in 0..if kind == 0 { tokens } else { 1 } {
        let mut ptrs = *pointers;
        ptrs[0] += u64::from(token) * u64::from(k) * 2;
        ptrs[3] += u64::from(token) * u64::from(n) * 2;
        ptrs[4] += u64::from(token) * u64::from(n) * 4;
        let mut scalars = dims;
        let count = if kind == 0 { 2 } else { 3 };
        let mut args = ptrs
            .iter_mut()
            .map(|p| std::ptr::from_mut(p).cast::<c_void>())
            .chain(
                scalars[..count]
                    .iter_mut()
                    .map(|s| std::ptr::from_mut(s).cast::<c_void>()),
            )
            .collect::<Vec<_>>();
        let grid = [n.div_ceil(16), if kind == 1 { tokens } else { 1 }, 1];
        // SAFETY: All five planes cover dense T/K/N geometry, source pointers are aligned,
        // and each event batch completes before any allocation is released. Scalar storage
        // matches each published ordinary, canonical, or sliced-W16 kernel ABI.
        unsafe {
            function.launch(
                grid,
                [if kind == 2 { 512 } else { 256 }, 1, 1],
                0,
                &mut args,
            )?;
        }
    }
    Ok(())
}
