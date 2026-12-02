//! Packed single-row native MTP decode kernels.
use super::{block_and_thread, decode_bf16, encode_bf16, multiply_rn, source_silu};
use crate::attention_prompt_pipelined::unroll;
use crate::embedding_norm::{fp32_add_rn, fp32_multiply_rn};
use crate::fp8_embedding_gather::decode_e4m3;
use crate::grid_dependency::{launch_dependents, wait};
use core::arch::asm;

const HIDDEN: usize = 5120;
const FF: usize = 17408;

#[inline(always)]
unsafe fn copy8(input: *const u16, output: *mut u16) {
    // SAFETY: Caller supplies two aligned, valid, disjoint 16-byte packs.
    unsafe {
        asm!(
            "{{ .reg .u32 a, b, c, d;",
            "ld.global.v4.u32 {{a,b,c,d}}, [{input}];",
            "st.global.v4.u32 [{output}], {{a,b,c,d}}; }}",
            input = in(reg64) input, output = in(reg64) output, options(nostack)
        )
    };
}

/// Same gather arithmetic as the scalar entry.
///
/// # Safety
/// One width-5120 row, grid 10 and block 128. The scalar gather contract
/// applies, with code and output buffers additionally aligned to four bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_small_embedding(
    codes: *const u8,
    scales: *const u16,
    tokens: *const u32,
    output: *mut u16,
    _width: u32,
) {
    wait();
    let (block, thread) = block_and_thread();
    let index = (block as usize * 128 + thread as usize) * 4;
    // SAFETY: The token is in range and the grid covers exactly one row.
    unsafe {
        let token = tokens.read() as usize;
        let scale = decode_bf16(scales.add(token).read());
        let packed = codes.add(token * HIDDEN + index).cast::<u32>().read();
        unroll!(pair in [0, 1] {
            let lo = (packed >> (16 * pair)) as u8;
            let hi = (packed >> (16 * pair + 8)) as u8;
            let lo = encode_bf16(fp32_multiply_rn(decode_e4m3(lo), scale));
            let hi = encode_bf16(fp32_multiply_rn(decode_e4m3(hi), scale));
            output.add(index + 2 * pair).cast::<u32>()
                .write(u32::from(lo) | (u32::from(hi) << 16));
        });
    }
    launch_dependents();
}

/// Concatenate two rows of width 5120 using one aligned copy per lane.
///
/// # Safety
/// Grid 5, block 256. Two readable 5120-element inputs and a writable
/// 10240-element output, all BF16, disjoint and 16-byte aligned.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_small_concat(
    left: *const u16,
    right: *const u16,
    output: *mut u16,
    _count: u32,
    _width: u32,
) {
    wait();
    let (block, thread) = block_and_thread();
    let index = (block as usize * 256 + thread as usize) * 8;
    // SAFETY: All packs are in bounds; HIDDEN never bisects a pack.
    unsafe {
        let input = if index < HIDDEN {
            left.add(index)
        } else {
            right.add(index - HIDDEN)
        };
        copy8(input, output.add(index));
    }
    launch_dependents();
}

/// Split `[Q6144 | K1024 | gate6144 | V1024]` into `[Q | gate]`, K, and V.
///
/// # Safety
/// Grid 7, block 256. BF16 buffers cover all their declared planes, are
/// disjoint, and have 16-byte alignment.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_small_split(
    input: *const u16,
    query_gate: *mut u16,
    key: *mut u16,
    value: *mut u16,
) {
    wait();
    let (block, thread) = block_and_thread();
    let index = (block as usize * 256 + thread as usize) * 8;
    // SAFETY: All plane boundaries are pack-aligned and the grid covers 14336 elements.
    unsafe {
        let output = if index < 6144 {
            query_gate.add(index)
        } else if index < 7168 {
            key.add(index - 6144)
        } else if index < 13312 {
            query_gate.add(index - 1024)
        } else {
            value.add(index - 13312)
        };
        copy8(input.add(index), output);
    }
    launch_dependents();
}

/// Four BF16 pairs per lane, with the scalar SiLU and multiply unchanged.
///
/// # Safety
/// Grid 17, block 128. Combined holds 34816 BF16 values and output holds
/// 17408. Both are four-byte aligned and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_small_swiglu(
    combined: *const u16,
    output: *mut u16,
    _count: u32,
    _width: u32,
) {
    wait();
    let (block, thread) = block_and_thread();
    let base = block as usize * 1024 + thread as usize * 2;
    for offset in [0, 256, 512, 768] {
        let index = base + offset;
        // SAFETY: This pair is aligned and in range in both input planes and the output.
        unsafe {
            let gate = combined.add(index).cast::<u32>().read();
            let up = combined.add(index + FF).cast::<u32>().read();
            let lo = encode_bf16(multiply_rn(
                source_silu(decode_bf16(gate as u16)),
                decode_bf16(up as u16),
            ));
            let hi = encode_bf16(multiply_rn(
                source_silu(decode_bf16((gate >> 16) as u16)),
                decode_bf16((up >> 16) as u16),
            ));
            output
                .add(index)
                .cast::<u32>()
                .write(u32::from(lo) | (u32::from(hi) << 16));
        }
    }
    launch_dependents();
}

#[inline(always)]
unsafe fn load8(input: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller supplies an aligned, valid 16-byte pack.
    unsafe {
        asm!("ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
            a=out(reg32) a, b=out(reg32) b, c=out(reg32) c, d=out(reg32) d,
            p=in(reg64) input, options(nostack))
    };
    [a, b, c, d]
}

/// One aligned eight-value residual pack per lane.
///
/// # Safety
/// Grid 3, block 256. Three disjoint, 16-byte-aligned 5120-element BF16
/// rows. The scalar residual add's finite-value contract applies.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_small_residual(
    residual: *const u16,
    branch: *const u16,
    output: *mut u16,
    _count: u32,
) {
    wait();
    let (block, thread) = block_and_thread();
    let index = (block as usize * 256 + thread as usize) * 8;
    if index < HIDDEN {
        // SAFETY: The guarded pack is aligned and in bounds of all three rows.
        unsafe {
            let left = load8(residual.add(index));
            let right = load8(branch.add(index));
            let mut pack = [0_u32; 4];
            unroll!(pair in [0, 1, 2, 3] {
                let round = |shift| {
                    let l = decode_bf16((left[pair] >> shift) as u16);
                    let r = decode_bf16((right[pair] >> shift) as u16);
                    let bits = fp32_add_rn(l, r).to_bits();
                    (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
                };
                pack[pair] = round(0_u32) | (round(16_u32) << 16);
            });
            let [a, b, c, d] = pack;
            asm!("st.global.v4.u32 [{p}], {{{a}, {b}, {c}, {d}}};",
                a=in(reg32) a, b=in(reg32) b, c=in(reg32) c, d=in(reg32) d,
                p=in(reg64) output.add(index), options(nostack));
        }
    }
    launch_dependents();
}
