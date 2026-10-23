use super::prefill_small_ops::{
    add, bf16, coordinates, div, load_pairs, mul, rounded, rsqrt, square_sum,
};

#[inline(always)]
unsafe fn norm(
    input: *const u16,
    weight: *const u16,
    start: usize,
    col: usize,
    inverse: f32,
) -> f32 {
    // SAFETY: Caller selects one channel of a live head and its shared weight.
    unsafe {
        mul(
            mul(bf16(*input.add(start + col)), inverse),
            add(1.0, bf16(*weight.add(col))),
        )
    }
}

/// Eight independent Q/K heads per CTA, preserving control arithmetic and outputs.
/// # Safety
/// Same ABI/extents as attention_qk_prepare, width=128 or 256, aligned input.
/// Launch ceil(rows*heads/8) CTAs of 256 threads, with even rotary_dim.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_qk_prepare_rows(
    input: *const u16,
    weight: *const u16,
    cos: *const u16,
    sin: *const u16,
    output: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    gate: *mut u16,
    rows: u32,
    heads: u32,
    width: u32,
    rotary_dim: u32,
    with_gate: u32,
    epsilon: f32,
) {
    let (block, thread) = coordinates();
    let head_row = block * 8 + thread / 32;
    if head_row >= rows * heads {
        return;
    }
    let lane = thread & 31;
    let row = head_row / heads;
    let head = head_row % heads;
    let start = (row * heads * width * (1 + with_gate) + head * width) as usize;
    // SAFETY: This live warp owns one aligned head.
    let values = unsafe { load_pairs(input, start, lane, width) };
    let inverse = rsqrt(add(div(square_sum(&values, width), width as f32), epsilon));
    let mut pair = 0;
    while pair < width / 64 {
        let col = lane * 2 + pair * 64;
        let mut half_pair = 0;
        while half_pair < 2 {
            let column = (col + half_pair) as usize;
            let index = head_row as usize * width as usize + column;
            // SAFETY: Column is inside this head and weight.
            let value = unsafe { norm(input, weight, start, column, inverse) };
            let bits = rounded(value);
            // SAFETY: Distinct diagnostic outputs belong to this lane.
            unsafe {
                normalized.add(index).write(bits);
                unrounded.add(index).write(value);
            }
            if with_gate == 1 {
                // SAFETY: Gates follow all Q heads in the source row.
                unsafe {
                    gate.add(index)
                        .write(*input.add(start + (heads * width) as usize + column));
                }
            }
            let result = if column < rotary_dim as usize {
                let half = (rotary_dim / 2) as usize;
                let partner = if column < half {
                    column + half
                } else {
                    column - half
                };
                // SAFETY: Partner and trig indices lie within this head and row.
                let (partner, c, s) = unsafe {
                    (
                        rounded(norm(input, weight, start, partner, inverse)),
                        *cos.add(row as usize * half + column % half),
                        *sin.add(row as usize * half + column % half),
                    )
                };
                let a = bf16(rounded(mul(bf16(bits), bf16(c))));
                let b = bf16(rounded(mul(bf16(partner), bf16(s))));
                rounded(if column < half { a - b } else { add(a, b) })
            } else {
                bits
            };
            // SAFETY: Each lane writes its own two channels per iteration.
            unsafe {
                output.add(index).write(result);
            }
            half_pair += 1;
        }
        pair += 1;
    }
}
