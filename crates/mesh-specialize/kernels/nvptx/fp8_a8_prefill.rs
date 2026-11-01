// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' src/ops/linear/fp8/fp8_a8_mma.cuh and
// fp8_instances.cuh at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modification notice: Rust NVPTX port of Fp8A8T64R128K128, dynamic admitted K,
// guarded token tails, existing runtime A8 quantization, and extra FP32 output.

#[path = "fp8_a8_prefill/instructions.rs"]
pub(crate) mod instructions;
#[path = "fp8_a8_prefill/staging.rs"]
mod staging;
#[path = "fp8_a8_prefill/epilogue.rs"]
mod epilogue;

/// NInfer A8 schedule: 64x128x128, 2x4 warps, two cp.async.cg stages.
///
/// # Safety
/// Launch grid `[n/128 * ceil(m/64),1,1]`, block `[256,1,1]`, dynamic shared 0.
/// Static shared memory is 49152 bytes. Require 9<=m<=2048 and (n,k) one of
/// (14336,5120), (16384,5120), (34816,5120), (5120,17408), (5120,6144), or the
/// unfused parts of those projections: n in {12288, 1024, 10240, 6144, 17408}
/// with k 5120. Every admitted n is a multiple of 128.
/// `a` and `w` cover row-major E4M3FN [m,k] and [n,k], are 16-byte aligned,
/// and contain finite codes. Scales cover m FP32 and n BF16 finite values.
/// `out` and `unrounded` cover m*n BF16 and FP32 elements; out is 16-byte aligned.
/// All allocations are disjoint, element-aligned, and live until completion.
/// Device address arithmetic must fit usize. Unsupported dimensions skip writes.
/// The host additionally applies the pinned shape's A8 token crossover.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_ninfer(
    a: *const u8,
    w: *const u8,
    row_scales: *const f32,
    weight_scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    m: u32,
    n: u32,
    k: u32,
) {
    if !(9..=2048).contains(&m)
        || !matches!(
            (n, k),
            (14336 | 12288 | 1024 | 16384 | 10240 | 6144 | 34816 | 17408, 5120)
                | (5120, 17408 | 6144)
        )
    {
        return;
    }
    let (thread, block, shared) = instructions::coordinates();
    let token_tiles = m.div_ceil(64);
    // TokenFast raster, as in the pinned instance.
    let token_begin = (block % token_tiles) * 64;
    let row_begin = (block / token_tiles) * 128;
    let tile = staging::Tile { a, w, m, k, token_begin, row_begin, thread, shared };
    // SAFETY: Admitted K contains at least two complete K128 tiles.
    unsafe {
        tile.stage(0, 0);
        tile.stage(1, 1);
    }
    let lane = thread & 31;
    let warp = thread / 32;
    let fragments = instructions::Layout { lane, warp_token: warp / 4, warp_row: warp % 4 };
    let mut accumulators = [[0.0_f32; 4]; 8];
    let tiles_k = k / 128;
    let mut tile_k = 0;
    while tile_k < tiles_k {
        instructions::wait(tile_k + 2 <= tiles_k);
        instructions::barrier();
        let activation = shared + (tile_k & 1) * 8192;
        let weight = shared + 16384 + (tile_k & 1) * 16384;
        let f0 = fragments.load(activation, weight, 0);
        // Literal accumulator indices survive Rust codegen without indexed local depots.
        macro_rules! compute {
            ($f:ident) => {{
                accumulators[0] = instructions::mma($f.a0, $f.b0, accumulators[0]);
                accumulators[1] = instructions::mma($f.a0, $f.b1, accumulators[1]);
                accumulators[2] = instructions::mma($f.a0, $f.b2, accumulators[2]);
                accumulators[3] = instructions::mma($f.a0, $f.b3, accumulators[3]);
                accumulators[4] = instructions::mma($f.a1, $f.b0, accumulators[4]);
                accumulators[5] = instructions::mma($f.a1, $f.b1, accumulators[5]);
                accumulators[6] = instructions::mma($f.a1, $f.b2, accumulators[6]);
                accumulators[7] = instructions::mma($f.a1, $f.b3, accumulators[7]);
            }};
        }
        // Ping-pong fragments: load the next K32 before computing the current K32.
        let f1 = fragments.load(activation, weight, 1);
        compute!(f0);
        let f2 = fragments.load(activation, weight, 2);
        compute!(f1);
        let f3 = fragments.load(activation, weight, 3);
        compute!(f2);
        compute!(f3);
        instructions::barrier();
        if tile_k + 2 < tiles_k {
            // SAFETY: Readers have finished; the recycled stage receives a full K tile.
            unsafe { tile.stage(tile_k & 1, tile_k + 2) };
        }
        tile_k += 1;
    }
    let output = epilogue::Output {
        row_scales, weight_scales, out, unrounded, m, n, shared,
        token_begin, row_begin, lane, warp_token: warp / 4, warp_row: warp % 4,
    };
    // SAFETY: The entry contract covers the row and weight scales of this tile.
    let scales = unsafe { output.scales() };
    macro_rules! store {
        ($index:literal, $token:literal, $row:literal) => {
            // SAFETY: Each lane owns distinct accumulator coordinates; M tails are guarded.
            unsafe { output.stage::<$token, $row>(&scales, accumulators[$index]) };
        };
    }
    store!(0, 0, 0);
    store!(1, 0, 1);
    store!(2, 0, 2);
    store!(3, 0, 3);
    store!(4, 1, 0);
    store!(5, 1, 1);
    store!(6, 1, 2);
    store!(7, 1, 3);
    instructions::barrier();
    // SAFETY: All BF16 pairs are staged; vector stores guard the public token extent.
    unsafe { output.finish(thread) };
}
