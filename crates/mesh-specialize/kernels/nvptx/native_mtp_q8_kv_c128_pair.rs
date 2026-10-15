//! Private wide Q8 K/V projection, 16 rows per output and 128 tokens per CTA.
#[path = "native_mtp_q8_projection/instructions.rs"]
mod instructions;
#[path = "native_mtp_q8_kv_c128_pair/staging.rs"]
mod staging;
use instructions as ptx;

struct Operands {
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    key: *mut u16,
    value: *mut u16,
    tokens: u32,
}

struct Tile<'a> {
    operands: &'a Operands,
    shared: u32,
    row0: u32,
    token0: u32,
    thread: u32,
}

type Accumulators = [[[f32; 4]; 2]; 2];

#[inline(always)]
fn consume(tile: &Tile<'_>, iteration: u32, acc: &mut Accumulators) {
    let lane = tile.thread & 31;
    let warp = tile.thread >> 5;
    let gid = lane >> 2;
    let lid = lane & 3;
    for projection in 0..2_usize {
        let parent0 = if projection == 0 { 6_144 } else { 13_312 };
        let mut scales = 0;
        if lid < 2 {
            let row = parent0 + tile.row0 + gid + lid * 8;
            let offset = u64::from(row) * 160 + u64::from(iteration) * 2;
            // SAFETY: Each complete parent row contains 160 scales; offset selects an aligned pair.
            scales = unsafe { ptx::global_scale(tile.operands.scales.add(offset as usize)) };
        }
        let top = ptx::shuffle(scales, lane & !3);
        let bottom = ptx::shuffle(scales, (lane & !3) + 1);
        for group in 0..2_u32 {
            let mut dots = [[0.0; 4]; 2];
            for half_group in 0..2_u32 {
                let column = (group * 2 + half_group) * 16 + lid * 2;
                let code = |row: u32, col: u32| {
                    let offset = row * 64 + ((col >> 4) ^ (row & 3)) * 16 + (col & 15);
                    ptx::signed_pair(ptx::load_code(
                        tile.shared + (projection as u32) * 1_024 + offset,
                    ))
                };
                let weights = [code(gid, column), code(gid + 8, column),
                    code(gid, column + 8), code(gid + 8, column + 8)];
                for column_tile in 0..2_usize {
                    let row = warp * 16 + (column_tile as u32) * 8 + (lane & 7);
                    let col = (group * 2 + half_group) * 16 + ((lane >> 3) & 1) * 8;
                    let address = tile.shared + 2_048
                        + (row * 64 + staging::swizzle(row, col)) * 2;
                    dots[column_tile] = ptx::mma(weights, ptx::matrix(address), dots[column_tile]);
                }
            }
            for column_tile in 0..2_usize {
                for index in 0..4_usize {
                    let scale = ptx::half((if index < 2 { top } else { bottom }) >> (group * 16));
                    acc[projection][column_tile][index] = ptx::fma(
                        dots[column_tile][index], scale, acc[projection][column_tile][index],
                    );
                }
            }
        }
    }
}

#[inline(always)]
fn store(tile: &Tile<'_>, acc: Accumulators) {
    let lane = tile.thread & 31;
    let warp = tile.thread >> 5;
    for projection in 0..2_usize {
        let output = if projection == 0 { tile.operands.key } else { tile.operands.value };
        for column_tile in 0..2_usize {
            for index in 0..4_usize {
                let token = u64::from(tile.token0) + u64::from(warp * 16)
                    + (column_tile as u64) * 8 + u64::from((lane & 3) * 2) + (index as u64 & 1);
                if token < u64::from(tile.operands.tokens) {
                    let row = tile.row0 + (lane >> 2) + (index as u32 / 2) * 8;
                    let offset = token * 1_024 + u64::from(row);
                    // SAFETY: Each lane owns distinct live token/row words in disjoint output planes.
                    unsafe { output.add(offset as usize).write(ptx::bf16(acc[projection][column_tile][index])) };
                }
            }
        }
    }
}

/// Compute both K and V from the full physical QKV parent in one launch.
///
/// # Safety
/// Launch block=(256,1,1), grid=(64,ceil(tokens/128),1), no dynamic shared memory.
/// Supply 16-byte aligned codes[14336,5120], FP16 scales[14336,160], and
/// BF16 input[tokens,5120]. Key/value are separate writable BF16[tokens,1024]
/// allocations, disjoint from every input. Tokens and all operand values are finite;
/// offsets must fit the target's usize. Zero tokens requires no launch.
/// Exact scheduled reference checks use the bounded BF16 dyadic fixture domain.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_q8_kv_c128_pair(
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    key: *mut u16,
    value: *mut u16,
    tokens: u32,
) {
    let operands = Operands { codes, scales, input, key, value, tokens };
    let (thread, block) = ptx::coordinates();
    let token0 = ptx::window() * 128;
    if token0 >= tokens { return; }
    let tile = Tile { operands: &operands, shared: staging::base(),
        row0: block * 16, token0, thread };
    let mut acc = [[[0.0; 4]; 2]; 2];
    for iteration in 0..80 {
        // SAFETY: Fixed CTA geometry covers complete parent K tiles and masks token tails.
        unsafe { staging::issue(&tile, iteration) };
        ptx::wait();
        ptx::barrier();
        consume(&tile, iteration, &mut acc);
        ptx::barrier();
    }
    store(&tile, acc);
}
