//! Frozen codec staging and shared tile access.
use super::{Inputs, KEYS, THREADS, WIDTH, codec, math};
use core::arch::asm;

#[inline(always)]
pub(super) fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Three CTA-local aligned BF16 [32,256] tiles occupy 49152 bytes.
    unsafe {
        asm!(".shared .align 16 .b8 attention_split_fp8_v2_tiles[49152];",
            "mov.u32 {base}, attention_split_fp8_v2_tiles;",
            base=out(reg32)base, options(nostack));
    }
    base
}

#[inline(always)]
fn dequant(code: u8, scale: f32) -> u16 {
    codec::fp32_to_bf16_rn(codec::fp32_mul_rn(codec::decode_e4m3fn(code), scale))
}

#[inline(always)]
pub(super) unsafe fn stage<const HW: bool>(input: Inputs, tile: (u32, usize), head: usize, thread: usize, key: bool) {
    let (destination, start) = tile;
    let (codes, scales) = if key { (input.k, input.k_scale) } else { (input.v, input.v_scale) };
    let mut word = thread;
    while word < KEYS * WIDTH / 2 {
        let row = word / (WIDTH / 2);
        let column = word % (WIDTH / 2);
        let position = start + row;
        let packed = if position < input.past + input.rows {
            let source_row = position * 4 + head;
            let offset = source_row * WIDTH + column * 2;
            // SAFETY: Prefix predicate bounds both byte codes and the aligned FP16 scale.
            unsafe {
                let scale = codec::f16_to_fp32(scales.add(source_row).read());
                if HW {
                    // `offset` is even, so the aligned 2-code word lies inside the row.
                    codec::dequant_pair::<true>(codes.add(offset).cast::<u16>().read(), scale)
                } else {
                    u32::from(dequant(codes.add(offset).read(), scale))
                        | (u32::from(dequant(codes.add(offset + 1).read(), scale)) << 16)
                }
            }
        } else { 0 };
        let physical = if key { column ^ ((row & 7) * 4) } else { column };
        math::store_word(destination + (row * 512 + physical * 4) as u32, packed);
        word += THREADS;
    }
}

#[inline(always)]
pub(super) fn load(address: u32) -> [f32; 8] {
    let (first, second, third, fourth): (u32, u32, u32, u32);
    // SAFETY: Callers address a 16-byte-aligned chunk in a barrier-published tile.
    unsafe {
        asm!("ld.shared.v4.b32 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a=out(reg32)first, b=out(reg32)second, c=out(reg32)third,
            d=out(reg32)fourth, address=in(reg32)address, options(nostack));
    }
    unpack([first, second, third, fourth])
}

#[inline(always)]
pub(super) fn unpack(words: [u32; 4]) -> [f32; 8] {
    [f32::from_bits(words[0] << 16), f32::from_bits(words[0] & 0xffff0000),
     f32::from_bits(words[1] << 16), f32::from_bits(words[1] & 0xffff0000),
     f32::from_bits(words[2] << 16), f32::from_bits(words[2] & 0xffff0000),
     f32::from_bits(words[3] << 16), f32::from_bits(words[3] & 0xffff0000)]
}
