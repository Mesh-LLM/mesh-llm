// SPDX-License-Identifier: Apache-2.0
// NInfer contributors, pin e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modified: parent-bound Rust driver launch for identity-row Q8 MTP projections and
// K/V row slices of the QKV parent.
use super::super::{
    driver::{Buffer, Context, Module},
    resident_native_mtp::NativeMtpQ8Binding,
};
use super::{
    DeviceProjectionRequest, OutputInitialization, ProjectionKind, ResidentProjectionRequest,
    SliceKind, SliceProjectionRequest,
};
use anyhow::{Context as _, Result, ensure};
use std::ffi::c_void;

pub(super) fn project<'a, 'ctx>(
    request: ResidentProjectionRequest<'a, 'ctx>,
) -> Result<Buffer<'a>> {
    let context = request.context;
    let launched = launch(request);
    let drain = if launched.is_ok() {
        context.synchronize_unless_pooled()
    } else {
        context.synchronize()
    };
    let launched = launched.map_err(|error| {
        error.context(format!(
            "Q8 projection launch failed; synchronized drain: {drain:?}"
        ))
    })?;
    drain.context("Q8 projection synchronized drain failed")?;
    Ok(launched)
}

pub(super) fn launch<'a, 'ctx>(request: ResidentProjectionRequest<'a, 'ctx>) -> Result<Buffer<'a>> {
    ensure!(
        request.module.belongs_to(request.context),
        "Q8 projection module context mismatch"
    );
    ensure!(
        request.resident.belongs_to(request.context),
        "Q8 projection parent context mismatch"
    );
    ensure!(
        matches!(request.tokens, 1 | 5),
        "Q8 projection supports T1 or T5"
    );
    request
        .kind
        .validate_carrier(request.resident, request.carrier_view)?;
    let [rows, k] = request.kind.dimensions();
    let parent_rows = request.kind.parent_rows();
    let binding = request.resident.q8(request.carrier_view)?;
    validate_parent(&binding, request.kind)?;
    let input_bytes = request
        .tokens
        .checked_mul(k)
        .and_then(|count| count.checked_mul(2))
        .context("Q8 projection input extent overflow")?;
    ensure!(
        request.input.belongs_to(request.context) && request.input.len() == input_bytes,
        "Q8 projection input device or extent mismatch"
    );
    let output_bytes = request
        .tokens
        .checked_mul(rows)
        .and_then(|count| count.checked_mul(2))
        .context("Q8 projection output extent overflow")?;
    let output = Buffer::new(request.context, output_bytes)?;
    match request.initialization {
        OutputInitialization::Poison(word) => {
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(output_bytes)
                .context("Q8 poison allocation failed")?;
            for _ in 0..output_bytes / 2 {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            output.upload(&bytes)?;
        }
    }
    let codes = binding.codes_pointer()?;
    let scales = binding.scale_bits_pointer()?;
    let parent_pointer = binding.parent().pointer()?;
    ensure!(
        codes
            == parent_pointer
                .checked_add(binding.view().codes.offset)
                .context("Q8 code parent pointer overflow")?,
        "Q8 codes pointer does not refer to the checked physical parent"
    );
    ensure!(
        scales
            == parent_pointer
                .checked_add(binding.view().scale_bits.offset)
                .context("Q8 scale parent pointer overflow")?,
        "Q8 scales pointer does not refer to the checked physical parent"
    );
    ensure!(
        [codes, scales, request.input.pointer(), output.pointer()]
            .iter()
            .all(|pointer| pointer % 16 == 0),
        "Q8 projection plane is not 16-byte aligned"
    );
    let function = request.module.function(
        request
            .kind
            .entry(request.tokens)
            .context("Q8 projection schedule is unsupported")?,
    )?;
    let threads = request
        .kind
        .split_warps(request.tokens)
        .context("Q8 projection split count is unsupported")?
        .checked_mul(32)
        .context("Q8 projection thread count overflow")?;
    let resources = function.resources()?;
    ensure!(
        resources.max_threads_per_block >= i32::try_from(threads)?,
        "Q8 projection exceeds function block limit"
    );
    let mut pointers = [codes, scales, request.input.pointer(), output.pointer()];
    let mut tokens = u32::try_from(request.tokens)?;
    let mut arguments = [std::ptr::null_mut(); 5];
    for (argument, pointer) in arguments[..4].iter_mut().zip(&mut pointers) {
        *argument = std::ptr::from_mut(pointer).cast::<c_void>();
    }
    arguments[4] = std::ptr::from_mut(&mut tokens).cast::<c_void>();
    // SAFETY: Saved parent planes, full extents, context ownership and argument storage are checked
    // above. The output and source buffers remain live until the caller drains the default stream.
    unsafe {
        function.launch(
            [u32::try_from(parent_rows / 16)?, 1, 1],
            [u32::try_from(threads)?, 1, 1],
            0,
            &mut arguments,
        )
    }?;
    Ok(output)
}

fn validate_parent(binding: &NativeMtpQ8Binding<'_, '_>, kind: ProjectionKind) -> Result<()> {
    let view = binding.view();
    let k = kind.physical_k();
    let parent_rows = kind.parent_rows();
    let parent_code_bytes = parent_rows
        .checked_mul(k)
        .context("Q8 parent code extent overflow")?;
    let parent_scale_count = parent_rows
        .checked_mul(k / 32)
        .context("Q8 parent scale count overflow")?;
    let parent_scale_bytes = parent_scale_count
        .checked_mul(2)
        .context("Q8 parent scale extent overflow")?;
    let padded_code_bytes = parent_code_bytes
        .checked_add((256 - parent_code_bytes % 256) % 256)
        .context("Q8 projection padded code extent overflow")?;
    ensure!(
        view.shape[1] == k && view.padded_k == k && view.group_size == 32,
        "Q8 projection logical view K/group mismatch"
    );
    ensure!(
        view.codes.bytes == u64::try_from(parent_code_bytes)?,
        "Q8 selected binding does not retain the complete packed parent code plane"
    );
    let parent_bytes = padded_code_bytes
        .checked_add(parent_scale_bytes)
        .context("Q8 physical parent extent overflow")?;
    ensure!(
        binding.parent().bytes() == u64::try_from(parent_bytes)?,
        "Q8 selected binding does not retain the complete physical parent"
    );
    ensure!(
        view.codes.offset == 0 && view.codes.bytes == u64::try_from(parent_code_bytes)?,
        "Q8 projection parent codes do not cover the full identity-row matrix"
    );
    ensure!(
        view.scale_bits.offset == u64::try_from(padded_code_bytes)?
            && view.scale_bits.bytes == u64::try_from(parent_scale_bytes)?
            && view.scale_count == parent_scale_count,
        "Q8 projection parent scales do not cover the full identity-row matrix"
    );
    ensure!(
        binding.parent().object_id() == view.object_id,
        "Q8 projection binding changed physical parent"
    );
    Ok(())
}

/// Device-input schedule: `(entry tokens, grid-y windows)`. One token takes the
/// T1 entry; `2..=2048` tokens take the T5 entry in `ceil(tokens / 5)` five-token
/// windows, and the kernel masks the columns of a short window (2..=4 tokens run
/// as one partial window).
fn device_schedule(tokens: usize) -> Result<(usize, u32)> {
    ensure!(
        (1..=2048).contains(&tokens),
        "Q8 projection supports T1 or 2..=2048 tokens in five-token windows (found {tokens})"
    );
    let schedule_tokens = if tokens == 1 { 1 } else { 5 };
    Ok((schedule_tokens, u32::try_from(tokens.div_ceil(5))?))
}

pub(in crate::kernels::cuda) fn project_device<'a, 'ctx>(
    request: DeviceProjectionRequest<'a, 'ctx>,
) -> Result<Buffer<'a>> {
    ensure!(
        request.module.belongs_to(request.context) && request.resident.belongs_to(request.context),
        "Q8 projection owners belong to a different CUDA context"
    );
    let (schedule_tokens, windows) = device_schedule(request.tokens)?;
    request
        .kind
        .validate_carrier(request.resident, request.carrier_view)?;
    let [rows, k] = request.kind.dimensions();
    let binding = request.resident.q8(request.carrier_view)?;
    validate_parent(&binding, request.kind)?;
    let [codes, scales] = parent_planes(&binding)?;
    launch_device(DeviceLaunch {
        context: request.context,
        module: request.module,
        input: request.input,
        tokens: request.tokens,
        k,
        rows,
        codes,
        scales,
        entry: request
            .kind
            .entry(schedule_tokens)
            .context("Q8 projection schedule is unsupported")?,
        warps: request
            .kind
            .split_warps(schedule_tokens)
            .context("Q8 projection split count is unsupported")?,
        grid: [u32::try_from(request.kind.parent_rows() / 16)?, windows, 1],
    })
}

/// The K or V rows of the QKV parent alone, with the QKV device schedule.
pub(in crate::kernels::cuda) fn project_slice_device<'a, 'ctx>(
    request: SliceProjectionRequest<'a, 'ctx>,
) -> Result<Buffer<'a>> {
    ensure!(
        request.module.belongs_to(request.context) && request.resident.belongs_to(request.context),
        "Q8 slice projection owners belong to a different CUDA context"
    );
    let (schedule_tokens, windows) = device_schedule(request.tokens)?;
    let parent = SliceKind::PARENT;
    let carrier = request.kind.carrier(request.resident.views());
    parent.validate_carrier(request.resident, carrier)?;
    let first = request.kind.first_row();
    ensure!(
        first + SliceKind::ROWS <= parent.parent_rows()
            && carrier
                .source_rows
                .iter()
                .copied()
                .eq(first..first + SliceKind::ROWS),
        "Q8 slice carrier rows differ from the physical QKV slice"
    );
    let binding = request.resident.q8(carrier)?;
    validate_parent(&binding, parent)?;
    let [codes, scales] = parent_planes(&binding)?;
    let [code_offset, scale_offset] = request.kind.plane_offsets();
    launch_device(DeviceLaunch {
        context: request.context,
        module: request.module,
        input: request.input,
        tokens: request.tokens,
        k: parent.physical_k(),
        rows: SliceKind::ROWS,
        codes: codes
            .checked_add(u64::try_from(code_offset)?)
            .context("Q8 slice code pointer overflow")?,
        scales: scales
            .checked_add(u64::try_from(scale_offset)?)
            .context("Q8 slice scale pointer overflow")?,
        entry: SliceKind::entry(schedule_tokens)
            .context("Q8 slice projection schedule is unsupported")?,
        warps: SliceKind::split_warps(schedule_tokens)
            .context("Q8 slice projection split count is unsupported")?,
        grid: [u32::try_from(SliceKind::ROWS / 16)?, windows, 1],
    })
}

/// Code and scale plane pointers of a binding, checked against its physical parent.
fn parent_planes(binding: &NativeMtpQ8Binding<'_, '_>) -> Result<[u64; 2]> {
    let codes = binding.codes_pointer()?;
    let scales = binding.scale_bits_pointer()?;
    let parent_pointer = binding.parent().pointer()?;
    ensure!(
        codes
            == parent_pointer
                .checked_add(binding.view().codes.offset)
                .context("Q8 code parent pointer overflow")?
            && scales
                == parent_pointer
                    .checked_add(binding.view().scale_bits.offset)
                    .context("Q8 scale parent pointer overflow")?,
        "Q8 projection planes do not refer to the checked physical parent"
    );
    Ok([codes, scales])
}

/// One admitted device-input launch: `rows` output rows of `k` from the code and
/// scale pointers (the first row the entry reads), over `tokens` input rows.
struct DeviceLaunch<'a, 'm, 'ctx> {
    context: &'a Context,
    module: &'m Module<'ctx>,
    input: &'m Buffer<'ctx>,
    tokens: usize,
    k: usize,
    rows: usize,
    codes: u64,
    scales: u64,
    entry: &'static str,
    warps: usize,
    grid: [u32; 3],
}

fn launch_device<'a>(plan: DeviceLaunch<'a, '_, '_>) -> Result<Buffer<'a>> {
    let input_bytes = plan
        .tokens
        .checked_mul(plan.k)
        .and_then(|count| count.checked_mul(2))
        .context("Q8 projection input extent overflow")?;
    ensure!(
        plan.input.belongs_to(plan.context) && plan.input.len() == input_bytes,
        "Q8 projection device input context or extent mismatch"
    );
    let output_bytes = plan
        .tokens
        .checked_mul(plan.rows)
        .and_then(|count| count.checked_mul(2))
        .context("Q8 projection output extent overflow")?;
    let output = Buffer::new(plan.context, output_bytes)?;
    ensure!(
        [
            plan.codes,
            plan.scales,
            plan.input.pointer(),
            output.pointer()
        ]
        .iter()
        .all(|pointer| pointer % 16 == 0),
        "Q8 projection operand is not 16-byte aligned"
    );
    let function = plan.module.function(plan.entry)?;
    let threads = plan
        .warps
        .checked_mul(32)
        .context("Q8 projection thread count overflow")?;
    ensure!(
        function.resources()?.max_threads_per_block >= i32::try_from(threads)?,
        "Q8 projection exceeds function block limit"
    );
    let mut pointers = [
        plan.codes,
        plan.scales,
        plan.input.pointer(),
        output.pointer(),
    ];
    let mut tokens = u32::try_from(plan.tokens)?;
    let mut arguments = [std::ptr::null_mut(); 5];
    for (argument, pointer) in arguments[..4].iter_mut().zip(&mut pointers) {
        *argument = std::ptr::from_mut(pointer).cast::<c_void>();
    }
    arguments[4] = std::ptr::from_mut(&mut tokens).cast::<c_void>();
    // SAFETY: Verified parent planes, device input/output extents and scalar rows
    // satisfy the projection ABI; the borrowed binding and buffers live through drain.
    // The code and scale pointers name the first parent row the grid reads, and the
    // callers keep `grid x * 16` rows from there inside the checked parent planes.
    // The T5 entry bounds its input loads and output stores by `tokens`, so a
    // 2..=4-token window touches only the live rows.
    let launch = unsafe {
        function.launch(
            plan.grid,
            [u32::try_from(threads)?, 1, 1],
            0,
            &mut arguments,
        )
    };
    let drain = if launch.is_ok() {
        plan.context.synchronize_unless_pooled()
    } else {
        plan.context.synchronize()
    };
    if let Err(error) = launch {
        return Err(error.context(format!(
            "Q8 projection launch failed; synchronized drain: {drain:?}"
        )));
    }
    drain.context("Q8 projection synchronized drain failed")?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{ProjectionKind, SliceKind, device_schedule};

    #[test]
    fn slices_match_the_physical_qkv_rows() {
        assert_eq!(SliceKind::Key.first_row(), 6_144);
        assert_eq!(SliceKind::Value.first_row(), 13_312);
        assert_eq!(
            SliceKind::Value.first_row() + SliceKind::ROWS,
            SliceKind::PARENT.parent_rows()
        );
        assert!(SliceKind::Key.first_row() + SliceKind::ROWS <= SliceKind::Value.first_row());
        for kind in [SliceKind::Key, SliceKind::Value] {
            // Whole 16-row CTAs of the parent, so each slice CTA is one QKV CTA.
            assert_eq!(kind.first_row() % 16, 0);
        }
        assert_eq!(SliceKind::ROWS % 16, 0);
    }

    #[test]
    fn slice_plane_offsets_are_parent_row_offsets_and_aligned() {
        assert_eq!(SliceKind::Key.plane_offsets(), [6_144 * 5_120, 6_144 * 320]);
        assert_eq!(
            SliceKind::Value.plane_offsets(),
            [13_312 * 5_120, 13_312 * 320]
        );
        for kind in [SliceKind::Key, SliceKind::Value] {
            assert!(kind.plane_offsets().iter().all(|offset| offset % 16 == 0));
        }
    }

    #[test]
    fn slices_keep_the_qkv_schedule() {
        for tokens in [1, 5] {
            assert_eq!(
                SliceKind::split_warps(tokens),
                ProjectionKind::QueryKeyValue.split_warps(tokens)
            );
        }
        assert_eq!(SliceKind::entry(1), Some("native_mtp_q8_projection_kv_c4"));
        assert_eq!(SliceKind::entry(5), Some("native_mtp_q8_projection_kv_c8"));
        assert_eq!(SliceKind::entry(2), None);
        assert_eq!(SliceKind::PARENT.physical_k(), 5_120);
    }

    #[test]
    fn device_schedule_keeps_t1_and_full_windows() {
        assert_eq!(device_schedule(1).unwrap(), (1, 1));
        assert_eq!(device_schedule(5).unwrap(), (5, 1));
        assert_eq!(device_schedule(6).unwrap(), (5, 2));
        assert_eq!(device_schedule(2048).unwrap(), (5, 410));
    }

    #[test]
    fn device_schedule_runs_two_to_four_tokens_as_one_t5_window() {
        for tokens in 2..=4 {
            assert_eq!(device_schedule(tokens).unwrap(), (5, 1));
        }
    }

    #[test]
    fn device_schedule_rejects_empty_and_oversized_requests() {
        assert!(device_schedule(0).is_err());
        assert!(device_schedule(2049).is_err());
    }
}
