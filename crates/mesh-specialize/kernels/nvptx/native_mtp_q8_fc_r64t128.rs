//! Fixed N5120/K10240 FC with separate G32 and bounded K64 staging entries.
#[path = "native_mtp_q8_fc_r64t128/instructions.rs"]
mod instructions;
#[path = "native_mtp_q8_fc_r64t128/mma.rs"]
mod mma;
#[path = "native_mtp_q8_fc_r64t128/staging.rs"]
mod staging;

use instructions as ptx;

struct Operands {
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    output: *mut u16,
    tokens: usize,
}

struct Tile {
    shared: usize,
    row0: usize,
    token0: usize,
    thread: usize,
}

#[inline(always)]
fn consume(tile: &Tile, accumulators: &mut [[f32; 4]; 8]) {
    let lane = tile.thread % 32;
    let warp = tile.thread / 32;
    let row = warp / 2 * 16 + lane / 4;
    let column = lane % 4 * 2;
    let scales = [
        ptx::load_f32(tile.shared + 10240 + row * 4),
        ptx::load_f32(tile.shared + 10240 + (row + 8) * 4),
    ];
    for (fragment, accumulator) in accumulators.iter_mut().enumerate() {
        let token = warp % 2 * 64 + fragment * 8 + lane / 4;
        let mut dot = [0.0; 4];
        for half in 0..2 {
            let k = half * 16 + column;
            let weights = [
                ptx::signed_pair(tile.shared + row * 32 + k),
                ptx::signed_pair(tile.shared + (row + 8) * 32 + k),
                ptx::signed_pair(tile.shared + row * 32 + k + 8),
                ptx::signed_pair(tile.shared + (row + 8) * 32 + k + 8),
            ];
            let address = tile.shared + 2048 + token * 64 + k * 2;
            dot = ptx::mma(
                weights,
                [ptx::load_word(address), ptx::load_word(address + 16)],
                dot,
            );
        }
        for index in 0..4 {
            accumulator[index] = ptx::fma(dot[index], scales[index / 2], accumulator[index]);
        }
    }
}

#[inline(always)]
fn consume_reused(tile: &Tile, accumulators: &mut [[f32; 4]; 8]) {
    let lane = tile.thread % 32;
    let warp = tile.thread / 32;
    let row = warp / 2 * 16 + lane / 4;
    let column = lane % 4 * 2;
    let scales = [
        ptx::load_f32(tile.shared + 10240 + row * 4),
        ptx::load_f32(tile.shared + 10240 + (row + 8) * 4),
    ];
    // Both K16 weight fragments are invariant across all eight token fragments.
    // Keep the per-output MMA order and the ascending G32 scale FMA unchanged.
    let mut weights = [[0; 4]; 2];
    for (half, fragment) in weights.iter_mut().enumerate() {
        let k = half * 16 + column;
        *fragment = [
            ptx::signed_pair(tile.shared + row * 32 + k),
            ptx::signed_pair(tile.shared + (row + 8) * 32 + k),
            ptx::signed_pair(tile.shared + row * 32 + k + 8),
            ptx::signed_pair(tile.shared + (row + 8) * 32 + k + 8),
        ];
    }
    for (fragment, accumulator) in accumulators.iter_mut().enumerate() {
        let token = warp % 2 * 64 + fragment * 8 + lane / 4;
        let mut dot = [0.0; 4];
        for (half, &weight) in weights.iter().enumerate() {
            let k = half * 16 + column;
            let address = tile.shared + 2048 + token * 64 + k * 2;
            dot = ptx::mma(
                weight,
                [ptx::load_word(address), ptx::load_word(address + 16)],
                dot,
            );
        }
        for index in 0..4 {
            accumulator[index] = ptx::fma(dot[index], scales[index / 2], accumulator[index]);
        }
    }
}

#[inline(always)]
unsafe fn store(tile: &Tile, operands: &Operands, accumulators: [[f32; 4]; 8]) {
    let lane = tile.thread % 32;
    let warp = tile.thread / 32;
    for (fragment, accumulator) in accumulators.iter().enumerate() {
        for (index, &value) in accumulator.iter().enumerate() {
            let token = tile.token0 + warp % 2 * 64 + fragment * 8 + lane % 4 * 2 + index % 2;
            let row = tile.row0 + warp / 2 * 16 + lane / 4 + index / 2 * 8;
            if token < operands.tokens {
                // SAFETY: The fragment map gives every live token/row exactly one writer.
                unsafe {
                    operands
                        .output
                        .add(token * 5120 + row)
                        .write(ptx::bf16(value))
                };
            }
        }
    }
}

/// Wide signed-G32 FC candidate, sequential groups without split-K reduction.
///
/// # Safety
/// sm80+, grid [80,ceil(tokens/128),1], block [256,1,1], tokens=1..=2048.
/// Static shared memory 10496 bytes, dynamic shared memory zero, no scratch.
/// Supply disjoint, live codes[5120,10240] signed-i8 bits, scales[5120,320]
/// FP16 words, input[tokens,10240] BF16 and output[tokens,5120] BF16.
/// Codes require byte alignment; all word planes require two-byte alignment.
/// Scales may be negative or zero. Inputs, scales and intermediates must be finite.
/// No transpose, repack, row selection, input padding, or output padding is allowed.
/// All threads execute every barrier; inactive tokens are explicitly zero staged.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_q8_fc_r64t128(
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    output: *mut u16,
    tokens: u32,
) {
    let operands = Operands {
        codes,
        scales,
        input,
        output,
        tokens: ptx::widen(tokens),
    };
    let (thread, block, window) = ptx::coordinates();
    let tile = Tile {
        shared: ptx::base(),
        row0: block * 64,
        token0: window * 128,
        thread,
    };
    let mut accumulators = [[0.0; 4]; 8];
    for group in 0..320 {
        // SAFETY: Launch contract covers complete parent planes and live input rows.
        unsafe { staging::stage(&tile, &operands, group) };
        ptx::barrier();
        consume(&tile, &mut accumulators);
        ptx::barrier();
    }
    // SAFETY: Launch geometry and token mask cover exactly the writable output plane.
    unsafe { store(&tile, &operands, accumulators) };
}

/// K64 staging of two ascending G32 groups with weight-fragment reuse.
///
/// # Safety
/// Same operand, geometry, finite-value and sm80+ contract as
/// `native_mtp_q8_fc_r64t128`. Static shared memory is 20992 bytes, dynamic
/// shared memory zero. Two disjoint 10496-byte group slots are filled before
/// consumption; every thread executes both barriers in all 160 iterations.
/// No split-K, scaled-weight BF16 rounding, scratch or padded input is used.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_q8_fc_r64t128_k64(
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    output: *mut u16,
    tokens: u32,
) {
    let operands = Operands {
        codes,
        scales,
        input,
        output,
        tokens: ptx::widen(tokens),
    };
    let (thread, block, window) = ptx::coordinates();
    let tile = Tile {
        shared: ptx::base_k64(),
        row0: block * 64,
        token0: window * 128,
        thread,
    };
    let next = Tile {
        shared: tile.shared + 10496,
        ..tile
    };
    let mut accumulators = [[0.0; 4]; 8];
    for pair in 0..160 {
        // SAFETY: Complete parent planes cover groups 2*pair and 2*pair+1;
        // disjoint slots stay within the 20992-byte CTA allocation.
        unsafe { staging::stage(&tile, &operands, pair * 2) };
        // SAFETY: The second slot has the same extent and masked input contract.
        unsafe { staging::stage(&next, &operands, pair * 2 + 1) };
        ptx::barrier();
        consume_reused(&tile, &mut accumulators);
        consume_reused(&next, &mut accumulators);
        ptx::barrier();
    }
    // SAFETY: Same unique output fragment map and live-token mask as the G32 entry.
    unsafe { store(&tile, &operands, accumulators) };
}
