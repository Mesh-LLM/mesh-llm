// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu and
// src/ops/linear_swiglu/token_major_mma_epilogue.cuh (SwiGluTokenMajorMmaEpilogue).
// Modification notice: scales gate and up exactly as fp8_a8_prefill (acc * row_scale,
// then * weight_scale, both mul.rn.f32), evaluates NInfer's FP32 `x / (1 + expf(-x))`
// with ex2.approx.f32 standing in for CUDA expf, rounds silu(gate) * up once to BF16
// nearest-even, and stages a 64x64 tile through shared memory (row stride 72).
use core::arch::asm;

/// BF16 row stride in elements (64 channels + 8 padding), as NInfer's `rows + 8`.
const STRIDE: u32 = 72;

pub(super) struct Output {
    pub row_scales: *const f32,
    pub gate_scales: *const u16,
    pub up_scales: *const u16,
    pub out: *mut u16,
    pub m: u32,
    pub n: u32,
    pub shared: u32,
    pub token_begin: u32,
    pub channel_begin: u32,
    pub lane: u32,
    pub warp_token: u32,
    pub warp_row: u32,
}

#[inline(always)]
fn scale(acc: f32, activation: f32, weight: f32) -> f32 {
    let value: f32;
    // SAFETY: Explicit RN preserves (acc * row_scale) * weight_scale order.
    unsafe {
        asm!("mul.rn.f32 {value}, {acc}, {activation};", "mul.rn.f32 {value}, {value}, {weight};",
            value = out(reg32) value, acc = in(reg32) acc,
            activation = in(reg32) activation, weight = in(reg32) weight,
            options(nomem, nostack));
    }
    value
}

#[inline(always)]
fn multiply_rn(left: f32, right: f32) -> f32 {
    let product: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects.
    unsafe {
        asm!("mul.rn.f32 {product}, {left}, {right};",
            product = out(reg32) product, left = in(reg32) left,
            right = in(reg32) right, options(nomem, nostack));
    }
    product
}

/// NInfer's FP32 `x / (1 + expf(-x))`; `expf` is `ex2.approx.f32(-x * log2(e))`.
#[inline(always)]
fn silu(x: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 arithmetic with no memory or stack effects.
    unsafe {
        asm!("mul.rn.f32 {t}, {x}, 0fBFB8AA3B;",
            "ex2.approx.f32 {t}, {t};",
            "add.rn.f32 {t}, {t}, 0f3F800000;",
            "div.rn.f32 {result}, {x}, {t};",
            t = out(reg32) _, x = in(reg32) x, result = out(reg32) result,
            options(nomem, nostack));
    }
    result
}

/// `silu(gate) * up` with both branches scaled like `fp8_a8_prefill`; unrounded.
#[inline(always)]
pub(crate) fn swiglu(gate: f32, up: f32, activation: f32, weights: [f32; 2]) -> f32 {
    let gate = scale(gate, activation, weights[0]);
    let up = scale(up, activation, weights[1]);
    multiply_rn(silu(gate), up)
}

/// Widen the BF16 scale at `channel`.
///
/// # Safety
/// `scales + channel` is a readable, aligned BF16 element.
#[inline(always)]
unsafe fn bf16_weight(scales: *const u16, channel: u32) -> f32 {
    // SAFETY: Forwarded from the caller; BF16 widens by a 16-bit shift.
    let bits = unsafe { *scales.add(channel as usize) };
    f32::from_bits(u32::from(bits) << 16)
}

impl Output {
    /// Stage one BF16 pair: channels `column_local, column_local + 1` of one token.
    /// `weights` is `[[gate0, gate1], [up0, up1]]` for those two channels.
    #[inline(always)]
    unsafe fn pair(&self, [token_local, column_local]: [u32; 2], acc: [[f32; 2]; 2], weights: [[f32; 2]; 2]) {
        let token = self.token_begin + token_local;
        let (v0, v1) = if token < self.m {
            // SAFETY: Guarded token keeps the row scale in bounds.
            let activation = unsafe { *self.row_scales.add(token as usize) };
            let v0 = swiglu(acc[0][0], acc[1][0], activation, [weights[0][0], weights[1][0]]);
            let v1 = swiglu(acc[0][1], acc[1][1], activation, [weights[0][1], weights[1][1]]);
            (v0, v1)
        } else { (0.0, 0.0) };
        let destination = self.shared + (token_local * STRIDE + column_local) * 2;
        // SAFETY: Unique BF16 pair in the aliased shared epilogue after all MMA reads.
        unsafe {
            asm!(
                "{{ .reg .b16 h0, h1; .reg .b32 pair;",
                "cvt.rn.bf16.f32 h0, {v0};", "cvt.rn.bf16.f32 h1, {v1};",
                "mov.b32 pair, {{h0, h1}};", "st.shared.b32 [{destination}], pair; }}",
                v0 = in(reg32) v0, v1 = in(reg32) v1,
                destination = in(reg32) destination, options(nostack));
        }
    }

    /// Stage the fragments of `ROW` (channels `16*warp_row + ROW*8 + 0..8`): `gate` holds
    /// the gate accumulators and `up` those of the same channels (fragment `ROW + 2`).
    ///
    /// # Safety
    /// Every MMA stage read has retired; each lane owns distinct pairs of the 64x64 tile;
    /// `channel_begin + 64 <= n` and both scale vectors cover `n` BF16 values.
    #[inline(always)]
    pub(super) unsafe fn stage<const TOKEN: u32, const ROW: u32>(&self, gate: [f32; 4], up: [f32; 4]) {
        let token = self.warp_token * 32 + TOKEN * 16 + (self.lane >> 2);
        let column = self.warp_row * 16 + ROW * 8 + 2 * (self.lane & 3);
        let channel = self.channel_begin + column;
        // SAFETY: The caller's contract keeps channel and channel + 1 inside the admitted n
        // (channel_begin + 64 <= n) for both BF16 scale vectors.
        let weights = unsafe {
            [[bf16_weight(self.gate_scales, channel), bf16_weight(self.gate_scales, channel + 1)],
             [bf16_weight(self.up_scales, channel), bf16_weight(self.up_scales, channel + 1)]]
        };
        // SAFETY: Forward the caller's disjoint-ownership contract.
        unsafe {
            self.pair([token, column], [[gate[0], gate[1]], [up[0], up[1]]], weights);
            self.pair([token + 8, column], [[gate[2], gate[3]], [up[2], up[3]]], weights);
        }
    }

    /// Copy the staged tile to `out` as 16-byte vectors, guarding M tails.
    ///
    /// # Safety
    /// A CTA barrier separates all `stage` calls from this call; `out` covers
    /// `m * n` BF16 values, is 16-byte aligned, and `n % 64 == 0`.
    #[inline(always)]
    pub(super) unsafe fn finish(&self, thread: u32) {
        let mut task = thread;
        while task < 512 {
            let token_local = task / 8;
            let vector = task % 8;
            let token = self.token_begin + token_local;
            if token < self.m {
                let source = self.shared + token_local * STRIDE * 2 + vector * 16;
                let index = u64::from(token) * u64::from(self.n)
                    + u64::from(self.channel_begin + vector * 8);
                // SAFETY: A full in-range 8-channel vector inside the m * n output.
                let destination = unsafe { self.out.add(index as usize) };
                // SAFETY: Row stride 144 B and vector offset keep shared reads 16-byte
                // aligned; every task writes a distinct aligned global vector.
                unsafe {
                    asm!(
                        "{{ .reg .b32 v0, v1, v2, v3;",
                        "ld.shared.v4.b32 {{v0, v1, v2, v3}}, [{source}];",
                        "st.global.v4.b32 [{destination}], {{v0, v1, v2, v3}}; }}",
                        source = in(reg32) source, destination = in(reg64) destination,
                        options(nostack));
                }
            }
            task += 256;
        }
    }
}
