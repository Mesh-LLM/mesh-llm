use super::{Operands, Tile, instructions as ptx};

#[inline(always)]
pub(super) unsafe fn stage(tile: &Tile, operands: &Operands, group: usize) {
    let mut item = tile.thread;
    while item < 2048 {
        let row = item / 32;
        let column = group * 32 + item % 32;
        // SAFETY: 64 complete parent rows, exactly one loader per byte.
        let code = unsafe { operands.codes.add((tile.row0 + row) * 10240 + column).read() };
        ptx::store_byte(tile.shared + item, code);
        item += 256;
    }
    if tile.thread < 64 {
        // SAFETY: Each output row has all 320 aligned FP16 scales.
        let bits = unsafe { operands.scales.add((tile.row0 + tile.thread) * 320 + group).read() };
        ptx::store_f32(tile.shared + 10240 + tile.thread * 4, ptx::half(bits));
    }
    let mut item = tile.thread;
    while item < 4096 {
        let token = tile.token0 + item / 32;
        let bits = if token < operands.tokens {
            // SAFETY: The mask precedes both pointer construction and load, with no tail padding.
            unsafe { operands.input.add(token * 10240 + group * 32 + item % 32).read() }
        } else {
            0
        };
        ptx::store_half(tile.shared + 2048 + item * 2, bits);
        item += 256;
    }
}
