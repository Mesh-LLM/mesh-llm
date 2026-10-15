use super::{SliceKind, parent_planes, validate_parent};
use crate::kernels::{
    cuda::{driver::Buffer, native_mtp_q8_projection::SlicePairProjectionRequest},
    mtp_q8_prefill_schedule,
};
use anyhow::{Context as _, Result, ensure};
use std::ffi::c_void;

mod completion;

pub(in crate::kernels::cuda::native_mtp_q8_projection) fn project<'a, 'ctx>(
    request: SlicePairProjectionRequest<'a, 'ctx>,
) -> Result<[Buffer<'a>; 2]> {
    let plan = mtp_q8_prefill_schedule::current()?
        .kv_launch(request.tokens)?
        .context("Q8 paired KV entry is not admitted for this row count")?;
    ensure!(
        request.module.belongs_to(request.context) && request.resident.belongs_to(request.context),
        "Q8 paired KV owners belong to a different CUDA context"
    );
    let parent = SliceKind::PARENT;
    let mut planes = None;
    for kind in [SliceKind::Key, SliceKind::Value] {
        let carrier = kind.carrier(request.resident.views());
        parent.validate_carrier(request.resident, carrier)?;
        let binding = request.resident.q8(carrier)?;
        ensure!(
            binding.rows_are(kind.first_row()..kind.first_row() + SliceKind::ROWS),
            "Q8 paired KV carrier rows differ from their physical parent slices"
        );
        validate_parent(&binding, parent)?;
        let current = parent_planes(&binding)?;
        if let Some(expected) = planes {
            ensure!(
                current == expected,
                "Q8 paired KV carriers must retain the same parent planes"
            );
        } else {
            planes = Some(current);
        }
    }
    let [codes, scales] = planes.context("Q8 paired KV parent planes unresolved")?;
    let input_bytes = request
        .tokens
        .checked_mul(parent.physical_k())
        .and_then(|count| count.checked_mul(2))
        .context("Q8 paired KV input extent overflow")?;
    ensure!(
        request.input.belongs_to(request.context) && request.input.len() == input_bytes,
        "Q8 paired KV input context or extent mismatch"
    );
    let output_bytes = request
        .tokens
        .checked_mul(SliceKind::ROWS)
        .and_then(|count| count.checked_mul(2))
        .context("Q8 paired KV output extent overflow")?;
    let key = Buffer::new(request.context, output_bytes)?;
    let value = Buffer::new(request.context, output_bytes)?;
    let mut pointers = [
        codes,
        scales,
        request.input.pointer(),
        key.pointer(),
        value.pointer(),
    ];
    ensure!(
        pointers.iter().all(|pointer| pointer.is_multiple_of(16)),
        "Q8 paired KV operand alignment mismatch"
    );
    let function = request.module.function(plan.entry)?;
    ensure!(
        function.max_threads_per_block()? >= 256,
        "Q8 paired KV block exceeds function limit"
    );
    let mut tokens = u32::try_from(request.tokens)?;
    let mut arguments = [std::ptr::null_mut(); 6];
    for (argument, pointer) in arguments[..5].iter_mut().zip(&mut pointers) {
        *argument = std::ptr::from_mut(pointer).cast::<c_void>();
    }
    arguments[5] = std::ptr::from_mut(&mut tokens).cast::<c_void>();
    let pending = completion::PendingOutputs::new([key, value], || request.context.synchronize());
    // SAFETY: Full parent bases, aligned token-major input and owned disjoint K/V
    // outputs match the six-argument ABI; pending drains before error release.
    unsafe { function.launch(plan.grid, [256, 1, 1], 0, &mut arguments) }
        .context("Q8 paired KV launch failed")?;
    request
        .context
        .synchronize_unless_pooled()
        .context("Q8 paired KV completion failed")?;
    Ok(pending.commit())
}
