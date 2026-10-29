//! Paired projection events use persistent operands; setup and readback are outside events.
use super::{Context, K, Module, N, Result, Value, json};
use crate::kernels::cuda::{
    driver::{Buffer, Event, Function},
    resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
};
use std::ffi::c_void;

pub(super) fn run(
    context: &Context,
    module: &Module<'_>,
    names: [&str; 2],
    inputs: &[&[u8]; 3],
    tokens: usize,
) -> Result<Value> {
    let operands = inputs
        .iter()
        .map(|data| {
            let buffer = Buffer::new(context, data.len())?;
            buffer.upload(data)?;
            Ok(buffer)
        })
        .collect::<Result<Vec<_>>>()?;
    let values = Buffer::new(context, tokens * N * 2)?;
    let raw = Buffer::new(context, tokens * N * 4)?;
    let completion = ChainCompletion::new(|| drain_chain_context(context));
    let pointers = [
        operands[0].pointer(),
        operands[1].pointer(),
        operands[2].pointer(),
        values.pointer(),
        raw.pointer(),
    ];
    let functions = [module.function(names[0])?, module.function(names[1])?];
    let mut pairs = Vec::new();
    for pair in 0..7 {
        let order = if pair % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut elapsed = [0.0; 2];
        for index in order {
            enqueue(&functions[index], pointers, tokens, index)?;
            context.synchronize()?;
            let start = Event::new(context)?;
            let end = Event::new(context)?;
            start.record()?;
            for _ in 0..16 {
                enqueue(&functions[index], pointers, tokens, index)?;
            }
            end.record()?;
            end.synchronize()?;
            elapsed[index] = f64::from(end.elapsed_since(&start)?) * 1000.0 / 16.0;
        }
        pairs.push(json!({"pair":pair,"order":order,"simt_us":elapsed[0],
            "sliced_us":elapsed[1],"ratio":elapsed[1]/elapsed[0]}));
    }
    context.synchronize()?;
    completion.complete();
    Ok(json!({"pairs":pairs,"iterations":16,"scope":"synthetic projection CUDA events only"}))
}

fn enqueue(
    function: &Function<'_, '_>,
    mut pointers: [u64; 5],
    tokens: usize,
    index: usize,
) -> Result<()> {
    let mut dims = [u32::try_from(N)?, u32::try_from(K)?, u32::try_from(tokens)?];
    let mut args: Vec<*mut c_void> = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast())
        .chain(dims.iter_mut().map(|d| std::ptr::from_mut(d).cast()))
        .collect();
    // SAFETY: Both existing entries use five pointer planes and N/K/T scalars.
    // Full aligned immutable input and disjoint output owners outlive the armed
    // whole-context drain; exact grids cover N5120 with no tails or padding.
    unsafe {
        function.launch(
            [u32::try_from(N / if index == 0 { 8 } else { 16 })?, 1, 1],
            [256, 1, 1],
            0,
            &mut args,
        )
    }
}
