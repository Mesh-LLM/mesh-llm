use super::prefill_small_ops::{
    add, bf16, coordinates, div, load_pairs, mul, sqrt, square_sum, unroll,
};

/// Normalize eight Q/K head pairs per CTA with the original FP32 reduction tree.
/// # Safety
/// Same allocations as gdn_qk_norm; width=128 or 256, four-byte aligned input.
/// Launch ceil(rows*key_heads/8) CTAs of 256 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_qk_norm_rows(
    qkv: *const u16,
    q: *mut f32,
    k: *mut f32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
) {
    let (block, thread) = coordinates();
    let head_row = block * 8 + thread / 32;
    if head_row >= rows * key_heads {
        return;
    }
    let lane = thread & 31;
    let row = head_row / key_heads;
    let head = head_row % key_heads;
    let start = (row * (2 * key_heads + value_heads) * width + head * width) as usize;
    // SAFETY: Every live warp owns one aligned Q/K head.
    let qs = unsafe { load_pairs(qkv, start, lane, width) };
    // SAFETY: The K head follows the Q head bank in this row.
    let ks = unsafe { load_pairs(qkv, start + (key_heads * width) as usize, lane, width) };
    let qi = div(1.0, sqrt(add(square_sum(&qs, width), 1.0e-6)));
    let ki = div(1.0, sqrt(add(square_sum(&ks, width), 1.0e-6)));
    let root = sqrt(width as f32);
    // Constant pair indices keep `qs` and `ks` in registers.
    unroll!(i in [0, 1, 2, 3] {
        if (i as u32) < width / 64 {
            let col = lane * 2 + i as u32 * 64;
            let base = (head_row * width + col) as usize;
            let (qp, kp) = (qs[i], ks[i]);
            // SAFETY: This lane exclusively owns two contiguous FP32 output channels.
            unsafe {
                q.add(base).write(div(mul(bf16(qp as u16), qi), root));
                q.add(base + 1)
                    .write(div(mul(bf16((qp >> 16) as u16), qi), root));
                k.add(base).write(mul(bf16(kp as u16), ki));
                k.add(base + 1).write(mul(bf16((kp >> 16) as u16), ki));
            }
        }
    });
}
