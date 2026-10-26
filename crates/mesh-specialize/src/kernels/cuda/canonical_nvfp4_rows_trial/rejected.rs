//! Invalid active-token counts must leave every guarded allocation unchanged.
use super::{Context, Device, Fixture, Function, Operator, Pattern};
use anyhow::Result;
use serde_json::{Value, json};
use std::ffi::c_void;

pub(super) fn run(ptx: &str, device: i32) -> Result<Value> {
    use super::super::driver::Module;
    use crate::kernels::canonical_nvfp4_rows::{SHARED_DOWN, SHARED_SWIGLU};
    let context = Context::new(device)?;
    let module = Module::load(&context, ptx)?;
    let mut cases = Vec::new();
    for (op, symbols) in [
        (Operator::DownAdd, SHARED_DOWN),
        (Operator::SwiGlu, SHARED_SWIGLU),
    ] {
        for (index, symbol) in symbols.into_iter().enumerate() {
            let mut result = check(&context, &module.function(symbol)?, op, index + 1)?;
            result["symbol"] = json!(symbol);
            cases.push(result);
        }
    }
    Ok(json!({"kind":"shared-nvfp4-rejected-counts","cases":cases,
        "all_passed":cases.iter().all(|row|row["all_passed"]==true),
        "scope":"invalid count guards only; no arithmetic, timing, or model qualification"}))
}

pub(super) fn check(
    ctx: &Context,
    function: &Function<'_, '_>,
    op: Operator,
    capacity: usize,
) -> Result<Value> {
    let fixture = Fixture::new(op, op.channels_per_cta(), 1, Pattern::Random);
    let device = Device::new(ctx, &fixture, 0xa5)?;
    let mut observations = Vec::new();
    for active in [0, capacity + 1] {
        let mut pointers = match op {
            Operator::SwiGlu => vec![
                device.input.pointer(),
                device.weights[0].pointer(),
                device.weights[1].pointer(),
                device.weights[2].pointer(),
                device.weights[3].pointer(),
                device.output.pointer(),
            ],
            Operator::DownAdd => vec![
                device.input.pointer(),
                device.weights[0].pointer(),
                device.weights[1].pointer(),
                device.residual.pointer(),
                device.output.pointer(),
            ],
        };
        let mut dimensions = [u32::try_from(fixture.n)?, u32::try_from(active)?];
        let mut inverses = [1.0 / fixture.gate.divisor, 1.0 / fixture.up.divisor];
        let inverse_count = match op {
            Operator::SwiGlu => 2,
            Operator::DownAdd => 1,
        };
        let mut args = pointers
            .iter_mut()
            .map(|p| std::ptr::from_mut(p).cast::<c_void>())
            .chain(
                dimensions
                    .iter_mut()
                    .map(|p| std::ptr::from_mut(p).cast::<c_void>()),
            )
            .chain(
                inverses[..inverse_count]
                    .iter_mut()
                    .map(|p| std::ptr::from_mut(p).cast::<c_void>()),
            )
            .collect::<Vec<_>>();
        // SAFETY: The exact shared-entry ABI is preserved. All allocations remain
        // live, aligned, and disjoint. Active count is deliberately invalid, and
        // the documented uniform guard must return before any buffer access.
        // Extra XYZ CTAs exercise those guards at the same rejected count.
        unsafe {
            function.launch([2, 2, 2], [256, 1, 1], 0, &mut args)?;
        }
        ctx.synchronize()?;
        let mut unchanged = device.input.unchanged()?
            && device.residual.unchanged()?
            && device.output.unchanged()?;
        for weight in &device.weights {
            unchanged &= weight.unchanged()?;
        }
        observations.push(json!({"active_tokens":active,"all_buffers_unchanged":unchanged}));
    }
    Ok(json!({"capacity":capacity,"observations":observations,
        "all_passed":observations.iter().all(|row|row["all_buffers_unchanged"]==true)}))
}
