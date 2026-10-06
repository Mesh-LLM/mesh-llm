// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' src/ops/gdn_gating_proj/bf16/
// bf16_gdn_gating_proj_gemm_mma.cuh (`bf16_gdn_gating_proj_gemm_mma_kernel<Bf16Gdn27Geometry,
// SplitK, FullTokens = false, Warps>`) at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modification notice: Rust NVPTX port of the split-K MMA main loop with only the
// Predicated token variant. NInfer's cooperative grid sync and in-kernel reduction are
// removed: every CTA writes its raw FP32 K-slice partials in NInfer's workspace layout
// and `gdn_gating_ninfer_finish` performs the fixed-order reduction and gate epilogue.
// Warp count and split are const generics; accumulators are fixed-size arrays indexed
// only by constants so they stay in registers.
use super::instructions::{
    barrier, commit, cp_async_16, ldmatrix_x2, ldmatrix_x4, mma_bf16, swizzle, wait_one,
    Coordinates,
};
use super::{
    BLOCK_K, BLOCK_M, BLOCK_N, HEADS, HIDDEN, K_TILES, LOGICAL_ROWS, SM_AW, SM_BW, W_STAGE_BYTES,
    X_STAGE_BYTES,
};

/// Bytes of one tile row: 64 BF16 values.
const ROW_BYTES: u32 = BLOCK_K * 2;
/// Bytes of one global row of `x` or of a weight.
const GLOBAL_ROW_BYTES: usize = HIDDEN as usize * 2;

/// Global operands and CTA coordinates shared by every stage copy.
struct Tile {
    x: *const u8,
    a: *const u8,
    b: *const u8,
    rows: u32,
    token0: u32,
    head0: u32,
    thread: u32,
    shared: u32,
}

impl Tile {
    /// NInfer `stage_load`: x tile (128 tokens x 64 K) plus the Wa and Wb tiles (16 rows
    /// x 64 K each), all through 16-byte `cp.async.cg`; tokens past `rows` zero-fill from
    /// token 0's live address.
    ///
    /// # Safety
    /// `stage` is 0 or 1 and `tile_k < K_TILES`. `x` covers `rows * 5120` BF16 values and
    /// each weight `48 * 5120`, all 16-byte aligned and live.
    #[inline(always)]
    unsafe fn stage<const THREADS: u32>(&self, stage: u32, tile_k: u32) {
        let mut vector = self.thread;
        while vector < BLOCK_N * (BLOCK_K / 8) {
            let token_local = vector / 8;
            let byte = (vector % 8) * 16;
            let token = self.token0 + token_local;
            let valid = token < self.rows;
            let safe_token = if valid { token } else { 0 };
            let destination = self.shared
                + stage * X_STAGE_BYTES
                + token_local * ROW_BYTES
                + swizzle(token_local, byte);
            // SAFETY: `safe_token < rows` (rows >= 1 here), so the 16-byte span lies in `x`.
            let source = unsafe {
                self.x
                    .add(safe_token as usize * GLOBAL_ROW_BYTES + (tile_k * ROW_BYTES + byte) as usize)
            };
            // SAFETY: Unique aligned shared vector; aligned live source.
            unsafe { cp_async_16(destination, source, if valid { 16 } else { 0 }) };
            vector += THREADS;
        }
        let weight_vectors = BLOCK_M * (BLOCK_K / 8);
        let mut all = self.thread;
        while all < 2 * weight_vectors {
            let is_b = all >= weight_vectors;
            let vector = if is_b { all - weight_vectors } else { all };
            let row = vector / 8;
            let byte = (vector % 8) * 16;
            let base = if is_b { SM_BW } else { SM_AW };
            let destination = self.shared + base + stage * W_STAGE_BYTES + row * ROW_BYTES
                + swizzle(row, byte);
            let weight = if is_b { self.b } else { self.a };
            // SAFETY: `head0 + row < 48`, `tile_k < 80`; the span lies in the weight.
            let source = unsafe {
                weight.add(
                    (self.head0 + row) as usize * GLOBAL_ROW_BYTES
                        + (tile_k * ROW_BYTES + byte) as usize,
                )
            };
            // SAFETY: Unique aligned shared vector; aligned live source.
            unsafe { cp_async_16(destination, source, 16) };
            all += THREADS;
        }
    }
}

/// `partial[(split * rows + token) * 96 + row] = a`, `... + 48 + row = b`.
///
/// # Safety
/// `token < rows`, `row < 48`, `split` below the launched split count, and `partial`
/// covers `splits * rows * 96` writable f32 values.
#[inline(always)]
unsafe fn store(partial: *mut f32, split: u32, rows: u32, token: u32, row: u32, a: f32, b: f32) {
    let base = (split as usize * rows as usize + token as usize) * LOGICAL_ROWS as usize;
    // SAFETY: Each (split, token, row) element has exactly one writing thread.
    unsafe {
        partial.add(base + row as usize).write(a);
        partial.add(base + HEADS as usize + row as usize).write(b);
    }
}

/// Split-K partial GEMM for one 128-token x 16-head tile and one K slice of
/// `80 / SPLIT` tiles. `WARPS` is 8 (split 8) or 16 (split 4); the block holds
/// `WARPS * 32` threads.
///
/// # Safety
/// Launch `grid = [ceil(rows / 128), 3, SPLIT]`, `block = [WARPS * 32, 1, 1]`. Pointer
/// extents and alignment follow `gdn_gating_ninfer_partial_split8`.
#[inline(always)]
pub(super) unsafe fn partial<const WARPS: u32, const SPLIT: u32>(
    x: *const u16,
    a_weight: *const u16,
    b_weight: *const u16,
    workspace: *mut f32,
    rows: u32,
    c: Coordinates,
) {
    const { assert!(WARPS == 8 || WARPS == 16) };
    const { assert!(K_TILES % SPLIT == 0) };
    let warp_tokens = BLOCK_N / WARPS;
    let fragments = warp_tokens / 8;
    let token0 = c.token_tile * BLOCK_N;
    // Uniform per CTA: zero rows or an over-launched tile exits before any barrier.
    if token0 >= rows {
        return;
    }
    let tile = Tile {
        x: x.cast(),
        a: a_weight.cast(),
        b: b_weight.cast(),
        rows,
        token0,
        head0: c.head_tile * BLOCK_M,
        thread: c.thread,
        shared: c.shared,
    };
    let tiles = K_TILES / SPLIT;
    let tile_begin = c.split * tiles;

    let mut stage_index = 0_u32;
    while stage_index < 2 {
        if stage_index < tiles {
            // SAFETY: Stage 0/1, tile below 80, extents per the launch contract.
            unsafe { dispatch_stage::<WARPS>(&tile, stage_index, tile_begin + stage_index) };
        }
        commit();
        stage_index += 1;
    }

    let lane = c.thread & 31;
    let warp = c.thread >> 5;
    // ldmatrix lane offsets: A is [M, K]; the token-major x tile is the col-major B.
    let a_matrix = lane >> 3;
    let a_row = (lane & 7) + ((a_matrix & 1) << 3);
    let a_column = (a_matrix >> 1) << 3;
    let x_row = lane & 7;
    let x_column = ((lane >> 3) & 1) << 3;

    // Per-slab accumulators for A and B; slab 1 exists only when a warp owns 16 tokens.
    let (mut a_acc0, mut a_acc1, mut b_acc0, mut b_acc1) = ([0.0_f32; 4], [0.0_f32; 4], [0.0_f32; 4], [0.0_f32; 4]);
    let mut iteration = 0_u32;
    while iteration < tiles {
        let stage = iteration & 1;
        wait_one();
        barrier();
        let x_base = c.shared + stage * X_STAGE_BYTES;
        let a_base = c.shared + SM_AW + stage * W_STAGE_BYTES;
        let b_base = c.shared + SM_BW + stage * W_STAGE_BYTES;
        let mut ki = 0_u32;
        while ki < BLOCK_K / 16 {
            let column = ki * 16;
            let row0 = warp * warp_tokens + x_row;
            let x0 = ldmatrix_x2(x_base + row0 * ROW_BYTES + swizzle(row0, (column + x_column) * 2));
            let x1 = if fragments > 1 {
                let row1 = row0 + 8;
                ldmatrix_x2(x_base + row1 * ROW_BYTES + swizzle(row1, (column + x_column) * 2))
            } else {
                [0, 0]
            };
            let weight_byte = (column + a_column) * 2;
            let a_fragment =
                ldmatrix_x4(a_base + a_row * ROW_BYTES + swizzle(a_row, weight_byte));
            let b_fragment =
                ldmatrix_x4(b_base + a_row * ROW_BYTES + swizzle(a_row, weight_byte));
            a_acc0 = mma_bf16(a_acc0, a_fragment, x0);
            b_acc0 = mma_bf16(b_acc0, b_fragment, x0);
            if fragments > 1 {
                a_acc1 = mma_bf16(a_acc1, a_fragment, x1);
                b_acc1 = mma_bf16(b_acc1, b_fragment, x1);
            }
            ki += 1;
        }
        barrier();
        let next = iteration + 2;
        if next < tiles {
            // SAFETY: Slot `stage` was consumed behind the barrier above.
            unsafe { dispatch_stage::<WARPS>(&tile, stage, tile_begin + next) };
        }
        commit();
        iteration += 1;
    }

    // Epilogue: raw FP32 partials; token tails are predicated per column.
    let (gid, lid) = (lane >> 2, lane & 3);
    let row0 = tile.head0 + gid;
    let row1 = row0 + 8;
    let column_base = token0 + warp * warp_tokens + 2 * lid;
    let mut ni = 0_u32;
    while ni < fragments {
        let (a, b) = if ni == 0 { (a_acc0, b_acc0) } else { (a_acc1, b_acc1) };
        let col0 = column_base + ni * 8;
        let col1 = col0 + 1;
        if col0 < rows {
            // SAFETY: `col0 < rows`, `row0/row1 < 48` (3 head tiles of 16), one writer
            // per (split, token, row) element.
            unsafe {
                store(workspace, c.split, rows, col0, row0, a[0], b[0]);
                store(workspace, c.split, rows, col0, row1, a[2], b[2]);
            }
        }
        if col1 < rows {
            // SAFETY: As above for the odd column.
            unsafe {
                store(workspace, c.split, rows, col1, row0, a[1], b[1]);
                store(workspace, c.split, rows, col1, row1, a[3], b[3]);
            }
        }
        ni += 1;
    }
}

/// Selects the const thread count for the stage copy loops.
///
/// # Safety
/// As `Tile::stage`.
#[inline(always)]
unsafe fn dispatch_stage<const WARPS: u32>(tile: &Tile, stage: u32, tile_k: u32) {
    if WARPS == 8 {
        // SAFETY: Forwarded caller contract.
        unsafe { tile.stage::<256>(stage, tile_k) };
    } else {
        // SAFETY: Forwarded caller contract.
        unsafe { tile.stage::<512>(stage, tile_k) };
    }
}
