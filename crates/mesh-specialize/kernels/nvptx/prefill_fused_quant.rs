//! Width-5120 v2 RMSNorm (optionally after the BF16 residual add) followed by the
//! existing exact activation quantizers, in one 256-thread CTA per row.
//!
//! The norm half is `norm_prefill::residual_body`/`embedding_body` arithmetic: two
//! virtual 512-thread lanes per thread, the v2 per-lane order, `block_sum_halves`, and
//! `normalize_pair`. Each thread owns BF16 pairs `thread + k * 256` for k in 0..10,
//! exactly the pairs `fp8_quantize_bf16_rows` assigns it, so the FP8 epilogue runs from
//! registers with that kernel's warp/CTA maximum, `div.rn` scale and E4M3 encode. The
//! NVFP4 epilogue needs eight consecutive pairs per group, so the rounded row is staged
//! in CTA shared memory and `nvfp4_quantize_ninfer::quantize_group` runs per group.
//! No arithmetic differs from the separate launches; only the global BF16 plane may be
//! omitted. `prefill_fused_quant_packed` (default-off
//! `MESH_SPECIALIZE_PREFILL_FUSED_QUANT_PACKED`) is the same body with a packed NVFP4
//! epilogue: two `ld.shared.v4.u32` per group and `quantize_group_packed`, which writes
//! the same code, scale and effective bytes.
use super::embedding_norm::{
    encode_bf16_rne, fp32_add_rn, inverse_rms_rn, load_partial, reduction_barrier, store_partial,
    thread_and_row,
};
use super::fp8_quantize::{encode_e4m3fn_rne, fp32_abs_max};
use super::norm_prefill::{block_sum_halves, pair_of};
use super::norm_v2::{add_square, high, low, normalize_pair, pack};
use super::prefill_small_ops::{div, shuffle, unroll};
use core::arch::asm;

const PAIRS: usize = 2560;
const GROUPS: usize = 320;
/// 16 FP32 reduction words, then the 2560-word rounded row (NVFP4 only).
const ROW_OFFSET: u32 = 64;

#[inline(always)]
fn scratch() -> u32 {
    let base: u32;
    // SAFETY: One CTA-private declaration: 16 reduction words and 2560 BF16 pairs.
    unsafe {
        asm!(".shared .align 16 .b8 prefill_fused_quant_scratch[10304];",
        "mov.u32 {b}, prefill_fused_quant_scratch;", b = out(reg32) base, options(nostack))
    };
    base
}

#[inline(always)]
fn store_word(base: u32, pair: usize, word: u32) {
    // SAFETY: Caller assigns one distinct pair in the 2560-word CTA row.
    unsafe {
        asm!("st.shared.u32 [{a}], {w};", a = in(reg32) base + pair as u32 * 4,
        w = in(reg32) word, options(nostack))
    };
}

#[inline(always)]
fn load_word(base: u32, pair: usize) -> u32 {
    let word: u32;
    // SAFETY: Caller reads a published pair in the 2560-word CTA row after its barrier.
    unsafe {
        asm!("ld.shared.u32 {w}, [{a}];", a = in(reg32) base + pair as u32 * 4,
        w = out(reg32) word, options(nostack))
    };
    word
}

#[inline(always)]
fn load_quad(base: u32, pair: usize) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller reads four published, 16-byte-aligned pairs of the CTA row.
    unsafe {
        asm!("ld.shared.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];", p = in(reg32) base + pair as u32 * 4,
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, options(nostack))
    };
    [a, b, c, d]
}

/// # Safety
/// Launch `grid = [rows, 1, 1]`, `block = [256, 1, 1]`, width fixed at 5120. A
/// non-null `ids` holds one source-row index per grid row (embedding-norm gather) and
/// requires a null `branch`; null reads source row = grid row. `input` covers every
/// source row and a non-null `branch` `rows * 5120` BF16 values, `weight` 5120; all are
/// four-byte aligned. `sum` and `normalized` are null or cover `rows * 5120` BF16
/// values. FP8 (`nvfp4 == 0`): `codes` covers `rows * 5120` bytes, `scales` `rows`
/// FP32 values (two-byte-aligned codes), `effective` is unused. NVFP4: `codes` is
/// eight-byte aligned and covers `rows * 2560` bytes, `scales` `rows * 320` bytes,
/// `effective` `rows * 320` FP32 values, and `global_scale` is finite and positive.
/// Outputs are disjoint from the inputs and each other, inputs and normalized
/// values are finite, and every buffer stays live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn prefill_fused_quant(
    input: *const u32,
    ids: *const u32,
    branch: *const u32,
    weight: *const u32,
    sum: *mut u32,
    normalized: *mut u32,
    codes: *mut u8,
    scales: *mut u8,
    effective: *mut f32,
    global_scale: f32,
    nvfp4: u32,
) {
    // SAFETY: Forwarded entry contract.
    unsafe {
        fused::<false, false>(
            [input, ids, branch, weight],
            [sum, normalized],
            [codes, scales],
            effective,
            global_scale,
            nvfp4,
        )
    };
}

/// `prefill_fused_quant` with the packed NVFP4 group epilogue; identical ABI, launch
/// geometry and output bytes.
///
/// # Safety
/// Same as `prefill_fused_quant`, except that `effective` may be null (no effective
/// plane is stored). The host selects it only for NVFP4 (`nvfp4 != 0`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn prefill_fused_quant_packed(
    input: *const u32,
    ids: *const u32,
    branch: *const u32,
    weight: *const u32,
    sum: *mut u32,
    normalized: *mut u32,
    codes: *mut u8,
    scales: *mut u8,
    effective: *mut f32,
    global_scale: f32,
    nvfp4: u32,
) {
    // SAFETY: Forwarded entry contract.
    unsafe {
        fused::<true, false>(
            [input, ids, branch, weight],
            [sum, normalized],
            [codes, scales],
            effective,
            global_scale,
            nvfp4,
        )
    };
}

/// `prefill_fused_quant_packed` with the scale bytes in 256-by-16 tiles.
///
/// # Safety
/// Same as `prefill_fused_quant_packed`, with rows divisible by 256 and NVFP4
/// selected. The code and scale extents are unchanged for full tiles.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn prefill_fused_quant_packed_tiled_scales(
    input: *const u32,
    ids: *const u32,
    branch: *const u32,
    weight: *const u32,
    sum: *mut u32,
    normalized: *mut u32,
    codes: *mut u8,
    scales: *mut u8,
    effective: *mut f32,
    global_scale: f32,
    _nvfp4: u32,
) {
    // SAFETY: Forwarded entry contract; tiled scales are supported only for NVFP4.
    unsafe {
        fused::<true, true>(
            [input, ids, branch, weight],
            [sum, normalized],
            [codes, scales],
            effective,
            global_scale,
            1,
        )
    };
}

/// The fused row body; the selectors affect only the NVFP4 epilogue.
#[inline(always)]
unsafe fn fused<const PACKED: bool, const TILED_SCALES: bool>(
    [input, ids, branch, weight]: [*const u32; 4],
    [sum, normalized]: [*mut u32; 2],
    [codes, scales]: [*mut u8; 2],
    effective: *mut f32,
    global_scale: f32,
    nvfp4: u32,
) {
    let (thread, row) = thread_and_row();
    let base = scratch();
    let row_base = row as usize * PAIRS;
    let source = if ids.is_null() {
        row_base
    } else {
        // SAFETY: A non-null ids table supplies one valid source row per grid row.
        unsafe { *ids.add(row as usize) as usize * PAIRS }
    };
    let mut words = [[0_u32; 5]; 2];
    let mut weights = [[0_u32; 5]; 2];
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let pair = pair_of(thread, half, slot);
            // SAFETY: Fixed row geometry covers every input and weight pair once.
            unsafe {
                words[half][slot] = *input.add(source + pair);
                weights[half][slot] = *weight.add(pair);
            }
        });
    });
    let mut partials = [0.0_f32; 2];
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let pair = pair_of(thread, half, slot);
            let mut word = words[half][slot];
            if !branch.is_null() {
                // SAFETY: A non-null branch has the same extent as input.
                let b = unsafe { *branch.add(row_base + pair) };
                word = pack(
                    encode_bf16_rne(fp32_add_rn(low(word), low(b))),
                    encode_bf16_rne(fp32_add_rn(high(word), high(b))),
                );
                words[half][slot] = word;
            }
            if !sum.is_null() {
                // SAFETY: This lane exclusively owns the pair in the output row.
                unsafe { sum.add(row_base + pair).write(word) };
            }
            partials[half] = add_square(add_square(partials[half], low(word)), high(word));
        });
    });
    let factor = inverse_rms_rn(block_sum_halves(partials, base, thread), 5120, 1.0e-6);
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let pair = pair_of(thread, half, slot);
            let word = normalize_pair(words[half][slot], weights[half][slot], factor);
            words[half][slot] = word;
            if !normalized.is_null() {
                // SAFETY: Optional global BF16 output has the same exclusive pair owner.
                unsafe { normalized.add(row_base + pair).write(word) };
            }
            if nvfp4 != 0 {
                store_word(base + ROW_OFFSET, pair, word);
            }
        });
    });
    // Every thread has read the 16 norm partials before any reuse of the scratch.
    reduction_barrier();
    if nvfp4 != 0 {
        // SAFETY: The entry contract supplies the NVFP4 output extents.
        unsafe {
            quantize_nvfp4::<PACKED, TILED_SCALES>(
                base + ROW_OFFSET,
                thread,
                row,
                [codes, scales],
                effective,
                global_scale,
            )
        };
    } else {
        // SAFETY: The entry contract supplies the FP8 output extents.
        unsafe { quantize_fp8(&words, base, thread, row, codes, scales.cast()) };
    }
}

/// `fp8_quantize_bf16_rows` at width 5120 on this thread's ten register pairs.
#[inline(always)]
unsafe fn quantize_fp8(
    words: &[[u32; 5]; 2],
    base: u32,
    thread: u32,
    row: u32,
    codes: *mut u8,
    scales: *mut f32,
) {
    let mut maximum = 0.0_f32;
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let word = words[half][slot];
            maximum = fp32_abs_max(maximum, low(word).abs());
            maximum = fp32_abs_max(maximum, high(word).abs());
        });
    });
    let mut offset = 16;
    while offset > 0 {
        maximum = fp32_abs_max(maximum, shuffle(maximum, offset));
        offset /= 2;
    }
    if thread % 32 == 0 {
        store_partial(base, thread / 32, maximum);
    }
    reduction_barrier();
    maximum = 0.0;
    let mut warp = 0;
    while warp < 8 {
        maximum = fp32_abs_max(maximum, load_partial(base, warp));
        warp += 1;
    }
    let raw = div(maximum, 448.0);
    let scale = if raw == 0.0 { 1.0 } else { raw };
    if thread == 0 {
        // SAFETY: This CTA owns its row scale.
        unsafe { scales.add(row as usize).write(scale) };
    }
    let encode = |b: u16| {
        let scaled = div(f32::from_bits(u32::from(b) << 16), scale);
        ((b & 0x8000) >> 8) as u8 | encode_e4m3fn_rne(scaled.abs())
    };
    let codes = codes.cast::<u16>();
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let w = words[half][slot];
            let pair = u16::from(encode(w as u16)) | u16::from(encode((w >> 16) as u16)) << 8;
            let index = row as usize * PAIRS + pair_of(thread, half, slot);
            // SAFETY: Each lane owns its aligned code pair in this row.
            unsafe { codes.add(index).write(pair) };
        });
    });
}

/// `nvfp4_quantize_ninfer` groups of this row from the staged rounded row.
#[inline(always)]
unsafe fn quantize_nvfp4<const PACKED: bool, const TILED_SCALES: bool>(
    row_words: u32,
    thread: u32,
    row: u32,
    [codes, scales]: [*mut u8; 2],
    effective: *mut f32,
    global_scale: f32,
) {
    let mut group = thread as usize;
    while group < GROUPS {
        let p = group * 8;
        let output = row as usize * GROUPS + group;
        if PACKED {
            let scale_offset = if TILED_SCALES {
                super::nvfp4_quantize_ninfer::tiled_scales::scale_offset(
                    row as usize,
                    group,
                    GROUPS,
                )
            } else {
                output
            };
            // Group `p` starts at a 32-byte offset of the 16-byte-aligned row.
            let (packed, scale, decoded) = super::nvfp4_quantize_ninfer::quantize_group_packed(
                load_quad(row_words, p),
                load_quad(row_words, p + 4),
                global_scale,
            );
            // SAFETY: Disjoint lane groups index the validated output extents; the
            // packed entry alone accepts a null effective plane (E-1).
            unsafe {
                codes.cast::<u64>().add(output).write(packed);
                scales.add(scale_offset).write(scale);
                if !effective.is_null() {
                    effective.add(output).write(decoded);
                }
            }
            group += 256;
            continue;
        }
        let first = [
            load_word(row_words, p),
            load_word(row_words, p + 1),
            load_word(row_words, p + 2),
            load_word(row_words, p + 3),
        ];
        let second = [
            load_word(row_words, p + 4),
            load_word(row_words, p + 5),
            load_word(row_words, p + 6),
            load_word(row_words, p + 7),
        ];
        let (packed, scale, decoded) =
            super::nvfp4_quantize_ninfer::quantize_group(first, second, global_scale);
        // SAFETY: Disjoint lane groups index the validated output extents.
        unsafe {
            codes.cast::<u64>().add(output).write(packed);
            scales.add(output).write(scale);
            effective.add(output).write(decoded);
        }
        group += 256;
    }
}
