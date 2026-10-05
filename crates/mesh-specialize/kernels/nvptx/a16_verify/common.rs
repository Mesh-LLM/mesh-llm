// SPDX-License-Identifier: Apache-2.0
// See `../a16_verify.rs` for the NInfer source pin and modification notice.
// Shared pieces of `fp8_a16_sliced_k_mma_kernel` / `nvfp4_a16_sliced_k_mma_kernel`:
// activation staging (`stage_activation`), the B fragment `ldmatrix`, and the in-CTA
// pairwise split-K reduction.
use super::ptx;

pub(super) const ROWS: u32 = 16;
pub(super) const TILE_K: u32 = 64;
/// `activations[stage][warp][kBlockTokens * kTileK]` BF16 bytes per warp slot with
/// `kBlockTokens = 8`: one m16n8k16 token MMA; inactive columns are masked.
pub(super) const ACTIVATION_WARP_BYTES: u32 = 8 * TILE_K * 2;

/// Per-thread CTA coordinates.
pub(super) struct Warp {
    pub(super) shared: u32,
    pub(super) warp: u32,
    pub(super) lane: u32,
    /// Live token columns, `1..=8`.
    pub(super) live: u32,
}

impl Warp {
    pub(super) fn new(thread: u32, shared: u32, live: u32) -> Self {
        Self {
            shared,
            warp: thread >> 5,
            lane: thread & 31,
            live,
        }
    }
}

/// `fp8_a16_shared_col_64(row, col)`. NVFP4's `col ^ ((row & 7) << 3)` is the same
/// permutation for the 64-column tile (`col < 64`, so `col >> 3 < 8`).
#[inline(always)]
pub(super) fn shared_col(row: u32, col: u32) -> u32 {
    (((col >> 3) ^ (row & 7)) << 3) | (col & 7)
}

/// `stage_activation`, masked-column branch: 8 tokens x 8 K8 items over 32 lanes.
/// Inactive tokens copy zero bytes from token 0, zero-filling their slots.
///
/// # Safety
/// `input` covers `live * k` readable 16-byte aligned BF16 values and the group is in range.
#[inline(always)]
pub(super) unsafe fn stage_activation(
    w: &Warp,
    input: *const u16,
    k: u32,
    slot: u32,
    group_k0: u32,
) {
    for pass in 0..2 {
        let item = w.lane + pass * 32;
        let token = item / (TILE_K / 8);
        let k8 = item - token * (TILE_K / 8);
        let destination = slot + (token * TILE_K + shared_col(token, k8 * 8)) * 2;
        let live = token < w.live;
        let source_token = if live { token } else { 0 };
        let element = u64::from(source_token) * u64::from(k)
            + u64::from(group_k0 + w.warp * TILE_K + k8 * 8);
        // SAFETY: The source element lies in a live input row and is 16-byte aligned.
        unsafe { ptx::copy_ca_fill(destination, input, element * 2, if live { 16 } else { 0 }) };
    }
}

/// B fragment for k step `k_step` of this warp's slice (`ldmatrix_x2`).
#[inline(always)]
pub(super) fn b_operand(w: &Warp, slot: u32, k_step: u32) -> [u32; 2] {
    let b_row = w.lane & 7;
    let b_k_offset = ((w.lane >> 3) & 1) << 3;
    let column = shared_col(b_row, k_step * 16 + b_k_offset);
    ptx::matrix(slot + (b_row * TILE_K + column) * 2)
}

/// Pairwise split-K reduction in shared memory (odd warp -> even warp, then warp zero adds
/// the even slots 2, 4, ... in order). Returns the reduced fragment on warp zero only.
/// Every thread reaches every barrier; the partial plane aliases the staging union at
/// byte zero, `(warp * 32 + lane) * 16` per slot.
#[inline(always)]
pub(super) fn reduce<const W: u32>(w: &Warp, acc: [f32; 4]) -> Option<[f32; 4]> {
    let own = w.shared + (w.warp * 32 + w.lane) * 16;
    ptx::barrier();
    ptx::store_odd_partial_barrier(own, w.warp, acc);
    let mut sum = acc;
    if w.warp & 1 == 0 {
        sum = ptx::add4(
            sum,
            ptx::partial(w.shared + ((w.warp + 1) * 32 + w.lane) * 16),
        );
        if w.warp != 0 {
            ptx::store_partial(own, sum);
        }
    }
    ptx::barrier();
    if w.warp != 0 {
        // Warp-uniform exit after the final CTA barrier.
        return None;
    }
    let mut split = 2;
    while split < W {
        sum = ptx::add4(sum, ptx::partial(w.shared + (split * 32 + w.lane) * 16));
        split += 2;
    }
    Some(sum)
}

/// Token columns this lane owns in the accumulator fragment: `2 * lid` and `2 * lid + 1`.
#[inline(always)]
pub(super) fn token_pair(w: &Warp) -> [u32; 2] {
    let first = 2 * (w.lane & 3);
    [first, first + 1]
}

/// Output planes, token-major `[token][n]`: BF16 values and FP32 pre-rounding products.
pub(super) struct Planes {
    pub(super) out: *mut u16,
    pub(super) unrounded: *mut f32,
    pub(super) n: u32,
}

impl Planes {
    /// Store `value` for output row `row` and token column `token`.
    ///
    /// # Safety
    /// `row < n`, `token < live`, and the calling lane exclusively owns this element.
    #[inline(always)]
    pub(super) unsafe fn store(&self, row: u32, token: u32, value: f32) {
        let index = u64::from(token) * u64::from(self.n) + u64::from(row);
        // SAFETY: Forwarded to the caller.
        unsafe {
            ptx::store_bf16(self.out, index * 2, value);
            ptx::store_f32(self.unrounded, index * 4, value);
        }
    }
}
