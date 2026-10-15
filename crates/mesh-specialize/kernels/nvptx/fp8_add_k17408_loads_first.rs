//! Private four-phase static-K linear-add candidate. No host registration.

#[path = "fp8_add_k17408_loads_first/accumulation.rs"]
mod accumulation;
#[path = "fp8_add_k17408_loads_first/loads.rs"]
mod loads;
#[path = "fp8_add_k17408_loads_first/mainloop.rs"]
mod mainloop;

use super::fp8_a16_decode::{
    bf16_rn, chain_total, fma_rn, lane0_load_u16, load_scale, warp_reduce_sum, warp_rows,
};

/// Four phases of loads per rolled iteration, with baseline arithmetic order.
///
/// # Safety
/// Host must validate `k == 17408` before launch; the ABI argument is ignored.
/// Launch `[ceil(n/16), 1, 1]` CTAs of `[256, 1, 1]` threads, with nonzero N.
/// `input` covers 17408 finite BF16 elements at 16-byte alignment; `weight`
/// covers N*17408 finite E4M3FN bytes at 8-byte alignment. Both remain immutable.
/// `weight_scale` covers N immutable finite BF16 values; `residual` covers N
/// readable finite BF16 values; `out` covers N writable BF16 values. These
/// three pointers have at least 2-byte alignment. All allocations stay live
/// until completion and are disjoint except that `out == residual` is allowed.
/// No other thread or launch may write these allocations during execution.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_linear_add_decode_k17408_loads_first(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
) {
    let Some(warp) = warp_rows(n) else {
        return;
    };
    // SAFETY: The launch contract covers aligned loads and static K extents.
    let acc = unsafe { mainloop::run(input, weight, &warp) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane 0 alone owns this valid row. Coherent residual load
            // precedes its possibly aliased store; no other warp reads this row.
            unsafe {
                let scale = load_scale(weight_scale.add(row));
                let residual_bits = lane0_load_u16(warp.lane, residual.add(row));
                let sum = fma_rn(total, scale, f32::from_bits(residual_bits << 16));
                out.add(row).write(bf16_rn(sum));
            }
        }
    }
}
