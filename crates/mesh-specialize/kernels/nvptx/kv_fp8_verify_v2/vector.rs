//! Opt-in eight-channel V staging. All arithmetic and split/merge ownership stays v2.
use super::{Inputs, dispatch};

/// Vector-staged verify partial.
///
/// # Safety
/// Identical pointers, extents, alignment, and launch contract to
/// `fp8_kv_verify_v2_kernel`; merge with `fp8_kv_verify_v2_merge`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_kv_verify_vector_kernel(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
    partial: *mut f32,
    rows: u32,
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    past: u32,
    capacity: u32,
    split_slots: u32,
    scale: f32,
) {
    crate::grid_dependency::wait();
    let input = Inputs {
        q,
        k,
        v,
        k_scale,
        v_scale,
        partial,
        rows: rows as usize,
        past: past as usize,
        capacity: capacity as usize,
        slots: split_slots as usize,
        scale,
    };
    // SAFETY: The caller supplies the unchanged v2 allocation and launch contract.
    unsafe { dispatch::<true, false>(input, query_heads, kv_heads, width) };
    crate::grid_dependency::launch_dependents();
}

macro_rules! vector_position {
($entry:ident, $hoist:literal) => {
/// Device-position vector-staged verify partial.
///
/// # Safety
/// Identical to `fp8_kv_verify_v2_kernel_position`, including an initialized,
/// aligned, stream-ordered position scalar and workspace covering every replay.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn $entry(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    k_scale: *const u16,
    v_scale: *const u16,
    partial: *mut f32,
    position: *const u32,
    rows: u32,
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    capacity: u32,
    split_slots: u32,
    scale: f32,
) {
    crate::grid_dependency::wait();
    // SAFETY: The caller initializes this device scalar earlier on the same stream.
    let past = unsafe { position.read_volatile() };
    let input = Inputs {
        q,
        k,
        v,
        k_scale,
        v_scale,
        partial,
        rows: rows as usize,
        past: past as usize,
        capacity: capacity as usize,
        slots: split_slots as usize,
        scale,
    };
    // SAFETY: The caller supplies the unchanged v2 allocation and launch contract.
    unsafe { dispatch::<true, $hoist>(input, query_heads, kv_heads, width) };
    crate::grid_dependency::launch_dependents();
}
};
}

vector_position!(fp8_kv_verify_vector_kernel_position, false);
vector_position!(fp8_kv_verify_vector_hoist_position, true);
