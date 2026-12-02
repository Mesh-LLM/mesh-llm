//! N5120/K10240 scaled-BF16 Q8 MMA, 64 channels x 128 tokens x K64.
//! CHANGED versus C8: BF16 scaled weights, ascending K, no split reduction.
#[path = "mma_instructions.rs"]
mod instructions;
#[path = "../native_mtp_q8_kv_mma.rs"]
mod kv;
#[path = "../native_mtp_q8_fc_split_input.rs"]
mod split_input;

use super::instructions as ptx;
use instructions as pipe;

const WEIGHTS: usize = 0;
const INPUT: usize = 8192;
const CODES: usize = 40960;
const SCALES: usize = 45056;

struct Tile {
    shared: usize,
    thread: usize,
    row0: usize,
    token0: usize,
}

#[inline(always)]
fn swizzle(row: usize, column: usize) -> usize {
    (((column >> 3) ^ (row & 7)) << 3) | (column & 7)
}

#[inline(always)]
unsafe fn stage<const INPUT_WIDTH: usize, const K_OFFSET: usize, const V_OFFSET: usize>(
    tile: &Tile,
    operands: &super::Operands,
    iteration: usize,
    right: Option<*const u16>,
) {
    let (source, input_stride, input_col) = match right {
        Some(pointer) if iteration >= INPUT_WIDTH / 128 => {
            (pointer, INPUT_WIDTH / 2, iteration * 64 - INPUT_WIDTH / 2)
        }
        Some(_) => (operands.input, INPUT_WIDTH / 2, iteration * 64),
        None => (operands.input, INPUT_WIDTH, iteration * 64),
    };
    for item in 0..4 {
        let index = tile.thread + item * 256;
        let token = tile.token0 + index / 8;
        let column = index % 8 * 8;
        let destination = tile.shared
            + INPUT
            + (iteration % 2 * 8192 + index / 8 * 64 + swizzle(index / 8, column)) * 2;
        // SAFETY: Even inactive lanes form a pointer within row zero. cp.async
        // zero-fills 16 bytes for inactive tokens, without reading that pointer.
        unsafe {
            pipe::copy(
                destination,
                source
                    .add(if token < operands.tokens {
                        token * input_stride + input_col + column
                    } else {
                        0
                    })
                    .cast(),
                if token < operands.tokens { 16 } else { 0 },
            )
        };
    }
    let row = tile.thread / 4;
    let column = tile.thread % 4 * 16;
    let parent_row = if K_OFFSET == V_OFFSET {
        tile.row0 + row
    } else {
        tile.row0 + row % 32 + if row < 32 { K_OFFSET } else { V_OFFSET }
    };
    // SAFETY: 256 disjoint aligned copies exactly cover the 64x64 code tile.
    unsafe {
        pipe::copy(
            tile.shared + CODES + row * 64 + column,
            operands
                .codes
                .add(parent_row * INPUT_WIDTH + iteration * 64 + column),
            16,
        )
    };
    if iteration % 4 == 0 && tile.thread < 64 {
        let row = if K_OFFSET == V_OFFSET {
            tile.row0 + tile.thread
        } else {
            tile.row0 + tile.thread % 32 + if tile.thread < 32 { K_OFFSET } else { V_OFFSET }
        };
        // SAFETY: Both input widths are divisible by 256, so every scale
        // refresh reads eight complete groups inside the selected parent row.
        unsafe {
            pipe::copy(
                tile.shared + SCALES + tile.thread * 16,
                operands
                    .scales
                    .add(row * (INPUT_WIDTH / 32) + iteration * 2)
                    .cast(),
                16,
            )
        };
    }
    pipe::commit();
}

#[inline(always)]
fn dequantize(tile: &Tile, iteration: usize) {
    for item in 0..2 {
        let index = tile.thread + item * 256;
        let row = index / 8;
        let column = index % 8 * 8;
        let scale =
            pipe::scale(tile.shared + SCALES + row * 16 + (iteration % 4 * 2 + column / 32) * 2);
        for pair in 0..4 {
            let bits = pipe::scaled_pair(tile.shared + CODES + row * 64 + column + pair * 2, scale);
            pipe::store_pair(
                tile.shared + WEIGHTS + (row * 64 + swizzle(row, column) + pair * 2) * 2,
                bits,
            );
        }
    }
}

struct Fragments {
    weights: [[u32; 4]; 4],
    input: [[u32; 2]; 2],
}

#[inline(always)]
fn fragments(tile: &Tile, iteration: usize, step: usize) -> Fragments {
    let lane = tile.thread % 32;
    let warp = tile.thread / 32;
    let mut result = Fragments {
        weights: [[0; 4]; 4],
        input: [[0; 2]; 2],
    };
    for (mi, weight) in result.weights.iter_mut().enumerate() {
        let row = mi * 16 + lane % 8 + (lane / 8 % 2) * 8;
        let column = step * 16 + lane / 16 * 8;
        *weight = pipe::matrix4(tile.shared + (row * 64 + swizzle(row, column)) * 2);
    }
    for (ni, input) in result.input.iter_mut().enumerate() {
        let row = warp * 16 + ni * 8 + lane % 8;
        let column = step * 16 + (lane / 8 % 2) * 8;
        *input = pipe::matrix2(
            tile.shared + INPUT + (iteration % 2 * 8192 + row * 64 + swizzle(row, column)) * 2,
        );
    }
    result
}

#[inline(always)]
fn consume(tile: &Tile, iteration: usize, accumulators: &mut [[[f32; 4]; 2]; 4]) {
    let mut current = fragments(tile, iteration, 0);
    for step in 0..4 {
        // Issue the next ldmatrix set before consuming the current set.
        let next = if step < 3 {
            Some(fragments(tile, iteration, step + 1))
        } else {
            None
        };
        for (mi, row) in accumulators.iter_mut().enumerate() {
            for (ni, accumulator) in row.iter_mut().enumerate() {
                *accumulator = ptx::mma(current.weights[mi], current.input[ni], *accumulator);
            }
        }
        if let Some(next) = next {
            current = next;
        }
    }
}

#[inline(always)]
unsafe fn store(tile: &Tile, operands: &super::Operands, accumulators: [[[f32; 4]; 2]; 4]) {
    let lane = tile.thread % 32;
    let warp = tile.thread / 32;
    for (mi, row) in accumulators.iter().enumerate() {
        for (ni, accumulator) in row.iter().enumerate() {
            for (index, &value) in accumulator.iter().enumerate() {
                let channel = tile.row0 + mi * 16 + lane / 4 + index / 2 * 8;
                let token = tile.token0 + warp * 16 + ni * 8 + lane % 4 * 2 + index % 2;
                if token < operands.tokens {
                    // SAFETY: The m16n8 output map uniquely owns this live word.
                    unsafe {
                        operands
                            .output
                            .add(token * 5120 + channel)
                            .write(ptx::bf16(value))
                    };
                }
            }
        }
    }
}

/// Whole-chunk scaled-BF16 FC candidate. No scratch or host repacking.
///
/// # Safety
/// SM80+, grid [80,ceil(tokens/128),1], block [256,1,1], tokens=1..=2048.
/// Complete disjoint codes[5120,10240] i8, scales[5120,320] FP16,
/// input[tokens,10240] BF16 and output[tokens,5120] BF16; all bases aligned
/// to 16 bytes. All values/intermediates finite. Static shared is 46080 bytes.
/// Every warp executes all barriers and MMA/ldmatrix instructions uniformly.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_q8_fc_mma(
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    output: *mut u16,
    tokens: u32,
) {
    let operands = super::Operands {
        codes,
        scales,
        input,
        output,
        tokens: ptx::widen(tokens),
    };
    // SAFETY: The entry contract supplies the complete, contiguous activation plane.
    unsafe { run_fc(&operands, None) };
}

#[inline(always)]
unsafe fn run_fc(operands: &super::Operands, right: Option<*const u16>) {
    let (thread, block, window) = ptx::coordinates();
    let tile = Tile {
        shared: pipe::base(),
        thread,
        row0: block * 64,
        token0: window * 128,
    };
    let mut accumulators = [[[0.0; 4]; 2]; 4];
    // SAFETY: Launch contract covers the complete first code/input/scale tile.
    unsafe { stage::<10240, 0, 0>(&tile, operands, 0, right) };
    for iteration in 0..160 {
        pipe::wait();
        ptx::barrier();
        dequantize(&tile, iteration);
        ptx::barrier();
        if iteration + 1 < 160 {
            // SAFETY: Raw codes/scales were consumed by every thread before this
            // barrier. The next activation slot is disjoint from the current one.
            unsafe { stage::<10240, 0, 0>(&tile, operands, iteration + 1, right) };
        }
        consume(&tile, iteration, &mut accumulators);
    }
    // SAFETY: Unique output map masks the last partial token tile.
    unsafe { store(&tile, operands, accumulators) };
}
