// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh
// (+ linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4_tma.cu, common/mbarrier.cuh)
// Modification notice: MMA operands are read with `ld.shared.b32` in the same lane
// mapping as nvfp4_a4_prefill (not NInfer's `ldmatrix`), so every operand word and
// block scale equals the cooperative kernel's. Only the addresses differ: code rows
// use TMA 64B-swizzle addressing (`chunk ^ ((row >> 1) & 3)`), and scales are the
// unswizzled 16-byte-per-row boxes TMA delivers for two consecutive K128 tiles
// (activations). Weight scales are read in NInfer's native M128x4 swizzled layout:
// the 512-byte tiles arrive verbatim (four tiles = 16 K16 groups per 128-row block
// per box) and are indexed with `swizzled_scale_offset`'s in-tile arithmetic.
// Modification notice (`_ws` entries): `activation_ldmatrix`/`weight_ldmatrix` fetch the
// same 32-bit code words with `ldmatrix.x4`/`x2` (NInfer's lane mapping: `a_matrix =
// lane >> 3`, `b_column_byte = ((lane >> 3) & 1) * 16`) from the same 64B-swizzled
// addresses; scales stay `ld.shared.b32`. `activation`/`accumulate` keep their behavior.
use super::ptx::{ldmatrix_x2, ldmatrix_x4, word};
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
    /// Weight scales: first 512-byte M128x4 tile of this K128 tile in region 0 (the
    /// slot holds four tiles per region; a K128 tile uses two of them).
    pub sb: u32,
    /// `log2` of the weight rows per scale region (6 for gate/up pairs, 7 otherwise).
    pub region_shift: u32,
    /// Position of the CTA's first weight row inside its 128-row scale block (0 or 64).
    pub row_bias: u32,
}

/// Bytes of one weight-scale region: four 512-byte M128x4 tiles (16 K16 groups).
pub(crate) const WEIGHT_REGION_BYTES: u32 = 4 * 512;

/// Address of the swizzled scale word (K16 groups `4*half..4*half+4` of this K128
/// tile) for tile weight row `row`: tile `half`, byte `(r % 32) * 16 + (r / 32) * 4`
/// with `r` the row inside its 128-row block.
#[inline(always)]
fn weight_scale(tile: Tile, row: u32, half: u32) -> u32 {
    let region = row >> tile.region_shift;
    let local = tile.row_bias + (row & ((1 << tile.region_shift) - 1));
    tile.sb + region * WEIGHT_REGION_BYTES + half * 512 + (local % 32) * 16 + (local / 32) * 4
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

/// Weight fragment of one 8-row group for K64 `half`: B words `b0`, `b1` and the scale word.
#[derive(Clone, Copy)]
pub(crate) struct Weight {
    codes: [u32; 2],
    scale: u32,
}

/// `activation` through one `ldmatrix.x4`. `row_base` is the tile row of fragment row 0
/// (a multiple of 8, without the `lane / 4` offset). Matrix `i = lane >> 3` supplies the
/// rows of lanes `8i..8i+8`: rows `row_base + (lane & 7) + 8 * (i & 1)` at byte
/// `half * 32 + 16 * (i >> 1)`, so lane `l` receives word `l & 3` of row `l / 4` of matrix
/// `i` in register `i`: exactly `codes[i]` of `activation` (`[row, b]`, `[row + 8, b]`,
/// `[row, b + 16]`, `[row + 8, b + 16]`). Scales are the same `ld.shared.b32` words.
#[inline(always)]
pub(crate) fn activation_ldmatrix(tile: Tile, [row_base, lane, half]: [u32; 3]) -> Fragment {
    let matrix = lane >> 3;
    let source = row_base + (lane & 7) + ((matrix & 1) << 3);
    let codes = ldmatrix_x4(swizzled(tile.a, source, half * 32 + (matrix >> 1) * 16));
    let row = row_base + lane / 4;
    let scale = match lane & 3 {
        0 => word(tile.sa + row * 16 + half * 4),
        1 => word(tile.sa + (row + 8) * 16 + half * 4),
        _ => 0,
    };
    Fragment { codes, scale }
}

/// `accumulate`'s weight operands through one `ldmatrix.x2`: matrix `i = (lane >> 3) & 1`
/// holds rows `row_base + (lane & 7)` at byte `half * 32 + 16 * i`, so lane `l` receives
/// word `l & 3` of row `l / 4`: `b0` is `swizzled(b, row, byte)` and `b1` the word at
/// `byte + 16`, with `row = row_base + lane / 4` as in `accumulate`. Lanes 16..32 pass
/// valid in-tile addresses that the hardware ignores. The scale word is unchanged.
#[inline(always)]
pub(crate) fn weight_ldmatrix(tile: Tile, [row_base, lane, half]: [u32; 3]) -> Weight {
    let matrix = (lane >> 3) & 1;
    let codes = ldmatrix_x2(swizzled(tile.b, row_base + (lane & 7), half * 32 + matrix * 16));
    let scale = if lane & 3 == 0 {
        word(weight_scale(tile, row_base + lane / 4, half))
    } else {
        0
    };
    Weight { codes, scale }
}

/// `accumulate` with the weight operands already loaded: the same `mma_nvfp4` call.
#[inline(always)]
pub(crate) fn accumulate_loaded(a: Fragment, w: Weight, acc: Acc) -> Acc {
    mma_nvfp4(a.codes[0], a.codes[1], a.codes[2], a.codes[3], w.codes[0], w.codes[1],
        a.scale, w.scale, acc)
}

/// Block-scaled MMA of one activation fragment against one 8-row weight group.
#[inline(always)]
pub(crate) fn accumulate(tile: Tile, a: Fragment, [row, lane, half]: [u32; 3], acc: Acc) -> Acc {
    let byte = half * 32 + (lane & 3) * 4;
    let scale = if lane & 3 == 0 { word(weight_scale(tile, row, half)) } else { 0 };
    mma_nvfp4(a.codes[0], a.codes[1], a.codes[2], a.codes[3],
        word(swizzled(tile.b, row, byte)), word(swizzled(tile.b, row, byte + 16)),
        a.scale, scale, acc)
}
