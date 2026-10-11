// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' fused FP8 GDN input projection and convolution at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d (Neroued/ninfer):
// src/ops/gdn_input_proj/fp8/fp8_gdn_conv_fused.cu (launch_snapshot_decode:
// Fp8A16GemvSchedule<8, 2, 8, 4, Default, 2, 2> with Fp8GdnConvEpilogue), the
// convolution epilogue of src/ops/gdn_input_proj/gdn_conv.cuh (GdnConvEpilogue::store),
// src/ops/linear/fp8/fp8_a16_gemv.cuh (unpaired row finish), and the SiLU of
// src/ops/common/math.cuh.
// Modification notice: Rust NVPTX port with dynamic N/K (K % 256 == 0) and guarded
// tail rows, reusing the `fp8_a16_decode.rs` mainloop. Differences from NInfer:
// (1) Q/K/V and Z use separate weight/scale pointers rather than a concatenated matrix;
// (2) the conv weight is NInfer's tap-major `[4, channels]` BF16 layout; (3) the three-row history is updated in place
// (each row is read and rewritten only by its owning lane), replacing NInfer's
// snapshot-slot publish, and stores BF16 round-to-nearest projections, which is what
// the separate path's BF16 QKV row held; (4) SiLU is the repository's shared FP64
// stable SiLU converted once to FP32, not `x / (1 + expf(-x))`; (5) a single token with
// every column valid, so no valid-column masking.
use super::fp8_a16_decode::{
    bf16_rn, chain_total, fma_rn, load_scale, mainloop, warp_reduce_sum, warp_rows,
};

#[inline(always)]
fn decode_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline(always)]
fn mul_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only round-to-nearest multiplication.
    unsafe {
        core::arch::asm!(
            "mul.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            options(pure, nomem, nostack),
        )
    };
    result
}

/// One channel's convolution taps and its three history elements (stride `channels`).
struct Channel {
    /// First of four BF16 taps, oldest first, stride `channels` (`conv_weight + row`).
    taps: *const u16,
    /// Oldest history element (`history + row`).
    history: *mut u16,
    channels: usize,
}

impl Channel {
    /// Four-tap convolution `fma(w3, p, fma(w2, s2, fma(w1, s1, fma(w0, s0, 0))))` and
    /// SiLU, then the in-place history shift `(s1, s2, bf16(p))`. Returns BF16 output bits.
    ///
    /// # Safety
    /// `taps + t * channels` is readable for taps `t` in 0..4; `history`, `history + channels`, and
    /// `history + 2 * channels` are readable and writable BF16 elements that this lane
    /// exclusively owns.
    #[inline(always)]
    unsafe fn convolve(&self, projected: f32) -> u16 {
        // SAFETY: Per the function contract all addresses are in range.
        let (s0, s1, s2, w0, w1, w2, w3) = unsafe {
            (
                self.history.read(),
                self.history.add(self.channels).read(),
                self.history.add(2 * self.channels).read(),
                decode_bf16(*self.taps),
                decode_bf16(*self.taps.add(self.channels)),
                decode_bf16(*self.taps.add(2 * self.channels)),
                decode_bf16(*self.taps.add(3 * self.channels)),
            )
        };
        let mut conv = fma_rn(w0, decode_bf16(s0), 0.0);
        conv = fma_rn(w1, decode_bf16(s1), conv);
        conv = fma_rn(w2, decode_bf16(s2), conv);
        conv = fma_rn(w3, projected, conv);
        // SAFETY: Per the function contract all addresses are in range.
        unsafe {
            self.history.write(s1);
            self.history.add(self.channels).write(s2);
            self.history
                .add(2 * self.channels)
                .write(bf16_rn(projected));
        }
        bf16_rn(super::silu::silu(conv))
    }
}

/// One-row FP8 A16 QKV/Z projection fused with NInfer's depthwise convolution,
/// SiLU, and history update for QKV only. Z uses the standalone A16 BF16 epilogue.
///
/// Same mainloop and reduction as `fp8_a16_decode`. Lane 0 of each warp finishes row
/// `r` as `p = total * scale[r]` (FP32, not rounded to BF16 before the convolution),
/// writes `out[r] = bf16(silu(conv4(history[0..3][r], p)))`, and shifts the history.
///
/// # Safety
/// Launch `grid = [ceil((n + z_rows) / 16), 1, 1]`, `block = [256, 1, 1]`, with
/// nonzero even `n`, nonzero `z_rows`, and `n + z_rows` fitting in u32,
/// nonzero `k`, and `k % 256 == 0`. `input` covers `k` readable BF16 values and is
/// 16-byte aligned. `weight` covers `n * k` readable finite E4M3FN bytes, is 8-byte
/// aligned, and stays unmodified during the launch. `weight_scale` covers `n` BF16
/// values, `conv_weight` covers `4 * n` BF16 values (tap-major `[4, n]`, oldest tap
/// first). `history` covers `3 * n` readable and writable BF16 values laid out
/// `[3][n]`, oldest row first; it is updated in place. `out` covers `n` writable BF16
/// values. `out` and `history` are disjoint from every other pointer and from each
/// other, and all pointers are aligned and live until completion. Inputs must be
/// finite. `z_weight` and `z_scale` cover `z_rows * k` E4M3 bytes and `z_rows` BF16
/// scales with the same alignment as QKV. `z_out` covers `z_rows` writable BF16
/// values, disjoint from all other pointers. The even QKV boundary ensures every
/// two-row warp reads just one matrix; each segment clamps its own tail loads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_gdn_conv_decode(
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
        // Warp-uniform exit: no later instruction needs this warp's lanes.
        return;
    };
    let qkv_rows = n as usize;
    let is_z = warp.rows[0] >= qkv_rows;
    let (weight, weight_scale) = if is_z {
        warp.rows = warp.rows.map(|row| row - qkv_rows);
        warp.n = z_rows as usize;
        (z_weight, z_scale)
    } else {
        warp.n = qkv_rows;
        (weight, weight_scale)
    };
    // SAFETY: The launch contract covers the mainloop's input, weight, and K bounds.
    let acc = unsafe { mainloop(input, weight, &warp, k) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane 0 of this warp exclusively owns in-range row `row`.
            unsafe {
                let projected = mul_rn(total, load_scale(weight_scale.add(row)));
                if is_z {
                    z_out.add(row).write(bf16_rn(projected));
                } else {
                    let channel = Channel {
                        taps: conv_weight.add(row),
                        history: history.add(row),
                        channels: warp.n,
                    };
                    out.add(row).write(channel.convolve(projected));
                }
            }
        }
    }
}
