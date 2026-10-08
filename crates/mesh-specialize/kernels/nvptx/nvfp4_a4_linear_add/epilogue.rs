// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_add/nvfp4/nvfp4_linear_add_a4.cu (LinearResidualAddEpilogue)
// plus our nvfp4_a4_prefill and nvfp4_a4_swiglu epilogue staging.
// Modification notice: scales the accumulator exactly as nvfp4_a4_prefill's
// store_scaled_output (mul.rn.f32 by global_factor), adds the decoded BF16 residual
// with add.rn.f32, rounds once to BF16 nearest-even, and stages a 256x128 tile (or
// 128x128 for the 128-token variant) through shared memory (row stride 136) for
// 16-byte global stores. No raw FP32 output.
use crate::nvfp4_a4_prefill::Acc;
use core::arch::asm;

/// BF16 row stride in elements (128 columns + 8 padding); 272 B keeps rows 16-byte
/// aligned and makes the pair stores bank-conflict free (word stride 68).
const STRIDE: u32 = 136;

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

#[inline(always)]
fn add_rn(left: f32, right: f32) -> f32 {
    let sum: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects; the
    // explicit .rn asm keeps it separate from the multiply (no FMA contraction).
    unsafe {
        asm!("add.rn.f32 {sum}, {left}, {right};",
            sum = out(reg32) sum, left = in(reg32) left,
            right = in(reg32) right, options(nomem, nostack));
    }
    sum
}

/// Same integer round-to-nearest-even as `nvfp4_linear::encode_bf16_rne`.
#[inline(always)]
fn encode_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
        return 0x7fc0;
    }
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// BF16 bits to FP32 (exact: BF16 is the high half of an FP32).
#[inline(always)]
fn decode_bf16(bits: u32) -> f32 {
    f32::from_bits((bits & 0xffff) << 16)
}

/// `bf16_rne(mul.rn(acc, factor) + residual)`: one rounding, to BF16.
#[inline(always)]
fn fuse(acc: f32, factor: f32, residual: u32) -> u16 {
    encode_bf16_rne(add_rn(multiply_rn(acc, factor), decode_bf16(residual)))
}

pub(super) struct Epilogue {
    pub shared: u32,
    pub factor: f32,
    pub residual: *const u16,
    pub out: *mut u16,
    /// `[m, n]`.
    pub shape: [u32; 2],
    /// `[first token, first column]` of this CTA.
    pub origin: [u32; 2],
}

impl Epilogue {
    /// Fuse two adjacent columns of one token; rows past `m` stage zero (never stored).
    #[inline(always)]
    unsafe fn fused_pair(&self, [token, channel]: [u32; 2], [x, y]: [f32; 2]) -> u32 {
        let row = self.origin[0] + token;
        if row >= self.shape[0] {
            return 0;
        }
        let index = u64::from(row) * u64::from(self.shape[1])
            + u64::from(self.origin[1] + channel);
        // SAFETY: row < m and the column pair is inside n (n % 128 == 0); the entry
        // contract gives m * n readable BF16 residuals, 4-byte aligned for even columns.
        let word = unsafe { self.residual.add(index as usize).cast::<u32>().read() };
        u32::from(fuse(x, self.factor, word))
            | (u32::from(fuse(y, self.factor, word >> 16)) << 16)
    }

    #[inline(always)]
    unsafe fn put(&self, [token, channel]: [u32; 2], word: u32) {
        let address = self.shared + (token * STRIDE + channel) * 2;
        // SAFETY: Unique aligned BF16 pair in the window after the last MMA read.
        unsafe {
            asm!("st.shared.b32 [{address}], {word};",
                address = in(reg32) address, word = in(reg32) word, options(nostack));
        }
    }

    /// Fuse and stage one fragment: rows `token` and `token + 8`, columns `channel`, `+1`.
    ///
    /// # Safety
    /// Every MMA stage read has retired, and `token + 8 < TOKENS`, `channel + 2 <= 128`
    /// are CTA-local with `channel` even; each lane owns four distinct elements. The
    /// residual contract of the entry point holds.
    #[inline(always)]
    pub(super) unsafe fn stage(&self, [token, channel]: [u32; 2], acc: Acc) {
        // SAFETY: Forward the caller's disjoint-ownership and residual contracts.
        unsafe {
            let top = self.fused_pair([token, channel], [acc.0, acc.1]);
            self.put([token, channel], top);
            let bottom = self.fused_pair([token + 8, channel], [acc.2, acc.3]);
            self.put([token + 8, channel], bottom);
        }
    }

    /// Copy the staged `TOKENS` x 128 tile to `out` as 16-byte vectors, guarding M tails.
    ///
    /// # Safety
    /// A CTA barrier separates all `stage` calls from this call; `out` covers
    /// `m * n` BF16 values, is 16-byte aligned, and `n % 128 == 0`.
    #[inline(always)]
    pub(super) unsafe fn finish<const TOKENS: u32>(&self, thread: u32) {
        let mut task = thread;
        while task < TOKENS * 16 {
            let token = task / 16;
            let vector = task % 16;
            let row = self.origin[0] + token;
            if row < self.shape[0] {
                let source = self.shared + token * STRIDE * 2 + vector * 16;
                let index = u64::from(row) * u64::from(self.shape[1])
                    + u64::from(self.origin[1] + vector * 8);
                // SAFETY: A full in-range 8-column vector inside the m * n output.
                let destination = unsafe { self.out.add(index as usize) };
                // SAFETY: Row stride 272 B and vector offset keep shared reads 16-byte
                // aligned; every task writes a distinct aligned global vector.
                unsafe {
                    asm!("{{ .reg .b32 v0, v1, v2, v3;",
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
