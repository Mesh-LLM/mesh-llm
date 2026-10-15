//! Private loads-first variant of the current FP32 NInfer-SiLU GDN decode entry.

mod epilogue;
mod mainloop;

use super::fp8_a16_decode::{bf16_rn, chain_total, warp_reduce_sum, warp_rows};
use epilogue::{Operands, mul_rn};

/// Same arithmetic and ABI as `fp8_a16_gdn_conv_decode_ninfer_silu`.
/// Only load issue order changes: two phases load before math, and lane 0
/// preloads scales, history, and taps. Row reductions remain serial.
///
/// # Safety
/// Launch grid `[ceil((n + z_rows) / 16), 1, 1]`, block `[256, 1, 1]`.
/// `n` is positive and even, `z_rows` positive, their sum fits u32, and
/// `k > 0` with `k % 256 == 0`. Input covers K BF16 elements aligned to 16
/// bytes. QKV/Z weights cover N*K/Z_rows*K finite E4M3FN codes aligned to
/// 8 bytes, and scales cover N/Z_rows finite BF16 elements. Conv weights
/// cover 4*N BF16 elements in oldest-first tap-major order. History covers
/// 3*N readable/writable BF16 elements in oldest-first row-major order.
/// Outputs cover N/Z_rows writable BF16 elements. All pointers are aligned
/// for their elements and live through completion. Outputs and history are
/// pairwise disjoint and disjoint from inputs. Inputs are finite and remain
/// unmodified during the launch. Lane 0 exclusively owns each history channel.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_gdn_conv_decode_ninfer_silu_loads_first(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    conv_weight: *const u16,
    history: *mut u16,
    out: *mut u16,
    z_weight: *const u8,
    z_scale: *const u16,
    z_out: *mut u16,
    n: u32,
    k: u32,
    z_rows: u32,
) {
    let Some(mut warp) = warp_rows(n + z_rows) else {
        return;
    };
    // NVPTX64 usize represents every u32 dimension without truncation.
    let qkv_rows = n as usize;
    let is_z = warp.rows[0] >= qkv_rows;
    let (weight, scale) = if is_z {
        warp.rows = warp.rows.map(|row| row - qkv_rows);
        warp.n = z_rows as usize;
        (z_weight, z_scale)
    } else {
        warp.n = qkv_rows;
        (weight, weight_scale)
    };
    // SAFETY: Clamped scale addresses are in the selected matrix. Predicates
    // suppress invalid rows and every convolution read for Z; history is lane-owned.
    let operands = unsafe {
        warp.rows.map(|row| {
            Operands::load(
                if row < warp.n { warp.lane } else { 1 },
                scale.add(row.min(warp.n - 1)),
                epilogue::Channel {
                    taps: conv_weight.wrapping_add(row),
                    history: history.wrapping_add(row),
                    channels: qkv_rows,
                },
                is_z,
            )
        })
    };
    // SAFETY: The selected matrix and input meet the documented K/alignment bounds.
    let acc = unsafe { mainloop::run(input, weight, &warp, k) };
    for (index, chains) in acc.into_iter().enumerate() {
        let total = warp_reduce_sum(chain_total(chains));
        let row = warp.rows[index];
        if warp.lane == 0 && row < warp.n {
            let projected = mul_rn(total, operands[index].scale());
            // SAFETY: This lane exclusively owns this valid output/history channel.
            unsafe {
                if is_z {
                    z_out.add(row).write(bf16_rn(projected));
                } else {
                    out.add(row).write(operands[index].finish(projected));
                }
            }
        }
    }
}
