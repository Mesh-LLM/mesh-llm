//! Draft K/V uses the FC tile with 32 K rows and 32 V rows.
use super::super::Operands;
use super::{Tile, consume, dequantize, pipe, ptx, stage};

const WIDTH: usize = 5120;
const KEY_ROW: usize = 6144;
const VALUE_ROW: usize = 13312;
const PLANE_WIDTH: usize = 1024;

/// Both panels consume the same activation tile and keep independent accumulators.
///
/// # Safety
/// Grid `[32, ceil(tokens/128), 1]`, block `[256, 1, 1]`, `1 <= tokens <= 2048`.
/// The full aligned parent has 14336 rows with 5120 codes and 160 FP16 scales
/// each. Input and both disjoint outputs are 16-byte aligned token-major BF16
/// planes with 5120, 1024 and 1024 columns respectively. Operands are finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_q8_kv_mma(
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    key: *mut u16,
    value: *mut u16,
    tokens: u32,
) {
    let operands = Operands {
        codes,
        scales,
        input,
        output: key,
        tokens: ptx::widen(tokens),
    };
    let (thread, block, window) = ptx::coordinates();
    let tile = Tile {
        shared: pipe::base(),
        thread,
        row0: block * 32,
        token0: window * 128,
    };
    let mut accumulators = [[[0.0; 4]; 2]; 4];
    // SAFETY: The launch contract covers both parent slices and the first input tile.
    unsafe { stage::<WIDTH, KEY_ROW, VALUE_ROW>(&tile, &operands, 0, None) };
    for iteration in 0..WIDTH / 64 {
        pipe::wait();
        ptx::barrier();
        dequantize(&tile, iteration);
        ptx::barrier();
        if iteration + 1 < WIDTH / 64 {
            // SAFETY: All threads finished reading raw weights. The next input
            // tile occupies the other slot and does not overlap current MMA reads.
            unsafe { stage::<WIDTH, KEY_ROW, VALUE_ROW>(&tile, &operands, iteration + 1, None) };
        }
        consume(&tile, iteration, &mut accumulators);
    }
    let lane = thread % 32;
    let warp = thread / 32;
    for (mi, row) in accumulators.iter().enumerate() {
        let output = if mi < 2 { key } else { value };
        for (ni, accumulator) in row.iter().enumerate() {
            for (index, &sum) in accumulator.iter().enumerate() {
                let channel = tile.row0 + mi % 2 * 16 + lane / 4 + index / 2 * 8;
                let token = tile.token0 + warp * 16 + ni * 8 + lane % 4 * 2 + index % 2;
                if token < operands.tokens {
                    // SAFETY: The fragment map uniquely owns each in-bounds output word.
                    unsafe {
                        output
                            .add(token * PLANE_WIDTH + channel)
                            .write(ptx::bf16(sum))
                    };
                }
            }
        }
    }
}
