use super::{GROUP_VALUES, load_v4, quantize_group_packed, thread_index};

#[inline(always)]
pub(crate) fn scale_offset(row: usize, group: usize, groups: usize) -> usize {
    ((row / 256) * (groups / 16) + group / 16) * 4096 + (row % 256) * 16 + group % 16
}

/// Quantize the same BF16 groups as `nvfp4_quantize_ninfer_packed`, storing
/// E4M3 scales in token-major 256-by-16 tiles. The code plane stays row-major.
///
/// # Safety
/// Use 256 threads and round the launch up to `rows.div_ceil(256) * 256 *
/// width / 16` groups. Width must be a nonzero multiple of 256. Input
/// and packed buffers obey the packed quantizer contract for the live rows.
/// Scales must cover the padded group count and be disjoint from both.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_quantize_ninfer_packed_tiled_scales(
    input: *const u16,
    packed: *mut u8,
    scales: *mut u8,
    rows: u32,
    width: u32,
    global_scale: f32,
) {
    let task = thread_index();
    let groups = width as usize / GROUP_VALUES;
    let row = task / groups;
    let group = task % groups;
    let offset = scale_offset(row, group, groups);
    let scale = if row < rows as usize {
        // SAFETY: Both halves belong to this live, aligned K16 group.
        let first = load_v4(unsafe { input.add(task * GROUP_VALUES) });
        // SAFETY: The second half of the same live K16 group is aligned.
        let second = load_v4(unsafe { input.add(task * GROUP_VALUES + 8) });
        let (codes, scale, _) = quantize_group_packed(first, second, global_scale);
        // SAFETY: This task exclusively owns the unchanged row-major code group.
        unsafe { packed.cast::<u64>().add(task).write(codes) };
        scale
    } else {
        0
    };
    // SAFETY: The tile permutation is bijective over the allocated padded plane.
    unsafe { scales.add(offset).write(scale) };
}
