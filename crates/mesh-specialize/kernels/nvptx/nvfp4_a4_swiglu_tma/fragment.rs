// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh
// (+ linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4_tma.cu, common/mbarrier.cuh)
// Modification notice: MMA operands are read with `ld.shared.b32` in the same lane
// mapping as nvfp4_a4_prefill (not NInfer's `ldmatrix`), so every operand word and
// block scale equals the cooperative kernel's. Only the addresses differ: code rows
// use TMA 64B-swizzle addressing (`chunk ^ ((row >> 1) & 3)`), and scales are the
// unswizzled 16-byte-per-row boxes TMA delivers for two consecutive K128 tiles.
use super::ptx::word;
use crate::nvfp4_a4_prefill::Acc;
use crate::nvfp4_linear::mma_nvfp4;

/// Shared addresses of the current K128 tile.
#[derive(Clone, Copy)]
pub(crate) struct Tile {
    /// 256 activation code rows of 64 bytes (64B swizzle).
    pub a: u32,
    /// 128 weight code rows of 64 bytes: 64 gate rows then 64 up rows.
    pub b: u32,
    /// Activation scales: 16 bytes per row, advanced to this tile's 8-byte half.
    pub sa: u32,
    /// Weight scales: 16 bytes per row (gate rows then up rows), same half advance.
    pub sb: u32,
}

/// Lane identity of a consumer thread.
#[derive(Clone, Copy)]
pub(crate) struct Who {
    pub lane: u32,
    /// Column warp (0 or 1): 32 gate and the matching 32 up channels.
    pub warp_n: u32,
    /// CTA-local token row of this lane's first fragment row.
    pub token: u32,
}

/// Address of `byte` (0..64) in row `row` of a 64-byte-row tile under 64B swizzle.
#[inline(always)]
fn swizzled(base: u32, row: u32, byte: u32) -> u32 {
    base + row * 64 + (((byte >> 4) ^ ((row >> 1) & 3)) << 4) + (byte & 15)
}

/// Tile row of weight fragment `fragment` (0..8): 0..4 gate, 4..8 the matching up rows.
#[inline(always)]
pub(crate) fn weight_row(warp_n: u32, lane: u32, fragment: u32) -> u32 {
    (fragment / 4) * 64 + warp_n * 32 + (fragment % 4) * 8 + lane / 4
}

#[derive(Clone, Copy)]
pub(crate) struct Fragment {
    codes: [u32; 4],
    scale: u32,
}

/// Load one 16-token activation fragment for K64 `half` of the tile.
#[inline(always)]
pub(crate) fn activation(tile: Tile, [row, lane, half]: [u32; 3]) -> Fragment {
    let byte = half * 32 + (lane & 3) * 4;
    let scale = match lane & 3 {
        0 => word(tile.sa + row * 16 + half * 4),
        1 => word(tile.sa + (row + 8) * 16 + half * 4),
        _ => 0,
    };
    Fragment {
        codes: [
            word(swizzled(tile.a, row, byte)),
            word(swizzled(tile.a, row + 8, byte)),
            word(swizzled(tile.a, row, byte + 16)),
            word(swizzled(tile.a, row + 8, byte + 16)),
        ],
        scale,
    }
}

/// Block-scaled MMA of one activation fragment against one 8-row weight group.
#[inline(always)]
pub(crate) fn accumulate(tile: Tile, a: Fragment, [row, lane, half]: [u32; 3], acc: Acc) -> Acc {
    let byte = half * 32 + (lane & 3) * 4;
    let scale = if lane & 3 == 0 { word(tile.sb + row * 16 + half * 4) } else { 0 };
    mma_nvfp4(a.codes[0], a.codes[1], a.codes[2], a.codes[3],
        word(swizzled(tile.b, row, byte)), word(swizzled(tile.b, row, byte + 16)),
        a.scale, scale, acc)
}
