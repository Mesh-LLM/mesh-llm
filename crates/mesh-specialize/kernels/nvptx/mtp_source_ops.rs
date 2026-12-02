use core::arch::asm;

#[path = "mtp_small.rs"]
mod small;

const BLOCK_THREADS: u32 = 256;
const LOG2_E: f32 = core::f32::consts::LOG2_E;

#[inline(always)]
fn block_and_thread() -> (u32, u32) {
    let block: u32;
    let thread: u32;
    // SAFETY: Reads thread coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {thread}, %tid.x;",
            block = out(reg32) block,
            thread = out(reg32) thread,
            options(nomem, nostack),
        )
    };
    (block, thread)
}

#[inline(always)]
fn decode_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline(always)]
fn encode_bf16(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Converts one FP32 register to BF16 with round-to-nearest-even.
    unsafe {
        asm!(
            "cvt.rn.bf16.f32 {bits}, {value};",
            bits = out(reg16) bits,
            value = in(reg32) value,
            options(nomem, nostack),
        )
    };
    bits
}

#[inline(always)]
fn source_exp(value: f32) -> f32 {
    let exponent: f32;
    let scaled = value * LOG2_E;
    // SAFETY: Approximate exponentiation reads and writes registers only.
    unsafe {
        asm!(
            "ex2.approx.ftz.f32 {exponent}, {scaled};",
            exponent = out(reg32) exponent,
            scaled = in(reg32) scaled,
            options(nomem, nostack),
        )
    };
    exponent
}

#[inline(always)]
fn source_sigmoid(value: f32) -> f32 {
    let denominator = 1.0_f32 + source_exp(-value);
    let result: f32;
    // SAFETY: The scalar division has no memory or stack effects.
    unsafe {
        asm!(
            "div.rn.f32 {result}, {one}, {denominator};",
            result = out(reg32) result,
            one = in(reg32) 1.0_f32,
            denominator = in(reg32) denominator,
            options(nomem, nostack),
        )
    };
    result
}

#[inline(always)]
fn source_silu(value: f32) -> f32 {
    let denominator = 1.0_f32 + source_exp(-value);
    let result: f32;
    // SAFETY: The scalar division has no memory or stack effects.
    unsafe {
        asm!(
            "div.rn.f32 {result}, {value}, {denominator};",
            result = out(reg32) result,
            value = in(reg32) value,
            denominator = in(reg32) denominator,
            options(nomem, nostack),
        )
    };
    result
}

#[inline(always)]
fn multiply_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: The scalar multiply has no memory or stack effects.
    unsafe {
        asm!(
            "mul.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            options(nomem, nostack),
        )
    };
    result
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_attention_gate(
    attention: *const u16,
    gate: *const u16,
    output: *mut u16,
    count: u32,
) {
    crate::grid_dependency::wait();
    let (block, thread) = block_and_thread();
    let index = block * BLOCK_THREADS + thread;
    if index >= count {
        return;
    }
    let index = index as usize;
    // SAFETY: The host-provided equal-sized BF16 vectors cover this guarded index.
    let (attention_value, gate_value) = unsafe {
        (
            decode_bf16(*attention.add(index)),
            decode_bf16(*gate.add(index)),
        )
    };
    let product = multiply_rn(attention_value, source_sigmoid(gate_value));
    // SAFETY: Each in-range lane uniquely owns this BF16 output element.
    unsafe { output.add(index).write(encode_bf16(product)) };
    crate::grid_dependency::launch_dependents();
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_silu_mul(
    gate: *const u16,
    up: *const u16,
    output: *mut u16,
    count: u32,
) {
    let (block, thread) = block_and_thread();
    let index = block * BLOCK_THREADS + thread;
    if index >= count {
        return;
    }
    let index = index as usize;
    // SAFETY: The host-provided equal-sized BF16 vectors cover this guarded index.
    let (gate_value, up_value) =
        unsafe { (decode_bf16(*gate.add(index)), decode_bf16(*up.add(index))) };
    let product = multiply_rn(source_silu(gate_value), up_value);
    // SAFETY: Each in-range lane uniquely owns this BF16 output element.
    unsafe { output.add(index).write(encode_bf16(product)) };
}

/// SiLU(gate) * up over the fused `[gate | up]` rows of the MLP gate/up
/// projection, so the host does not split the rows with per-row copies.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_silu_mul_paired(
    combined: *const u16,
    output: *mut u16,
    count: u32,
    width: u32,
) {
    crate::grid_dependency::wait();
    let (block, thread) = block_and_thread();
    let index = block * BLOCK_THREADS + thread;
    if index >= count || width == 0 {
        return;
    }
    let row = (index / width) as usize;
    let column = (index % width) as usize;
    let gate_index = row * 2 * width as usize + column;
    // SAFETY: The host passes `count / width` fused rows of `2 * width` BF16
    // values, so both the gate and the up element of this guarded index exist.
    let (gate_value, up_value) = unsafe {
        (
            decode_bf16(*combined.add(gate_index)),
            decode_bf16(*combined.add(gate_index + width as usize)),
        )
    };
    let product = multiply_rn(source_silu(gate_value), up_value);
    // SAFETY: Each in-range lane uniquely owns this BF16 output element.
    unsafe { output.add(index as usize).write(encode_bf16(product)) };
    crate::grid_dependency::launch_dependents();
}

/// Copies `rows` output rows of `width` BF16 values out of wider input rows.
/// Output column `c` reads input column `first + c` when `c < split`, else
/// `second + (c - split)`, so one launch can join two column ranges.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_gather_columns(
    input: *const u16,
    output: *mut u16,
    count: u32,
    width: u32,
    input_stride: u32,
    first: u32,
    second: u32,
    split: u32,
) {
    crate::grid_dependency::wait();
    let (block, thread) = block_and_thread();
    let index = block * BLOCK_THREADS + thread;
    if index >= count || width == 0 {
        return;
    }
    let row = (index / width) as usize;
    let column = index % width;
    let source_column = if column < split {
        first + column
    } else {
        second + (column - split)
    };
    let source = row * input_stride as usize + source_column as usize;
    // SAFETY: The host checks that every source column of every row lies inside
    // an input of `rows * input_stride` BF16 values; each lane owns one output.
    unsafe { output.add(index as usize).write(*input.add(source)) };
    crate::grid_dependency::launch_dependents();
}

/// Joins two `rows x width` BF16 matrices row by row into `rows x 2*width`:
/// output row `r` is `left[r] | right[r]`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_concat_rows(
    left: *const u16,
    right: *const u16,
    output: *mut u16,
    count: u32,
    width: u32,
) {
    crate::grid_dependency::wait();
    let (block, thread) = block_and_thread();
    let index = block * BLOCK_THREADS + thread;
    if index >= count || width == 0 {
        return;
    }
    let output_width = width * 2;
    let row = index / output_width;
    let column = index % output_width;
    let source = if column < width {
        (row * width + column) as usize
    } else {
        (row * width + column - width) as usize
    };
    // SAFETY: The host checks both inputs hold `count / 2` BF16 values and the
    // output holds `count`; each lane reads one in-range input and owns one output.
    let value = unsafe {
        if column < width {
            *left.add(source)
        } else {
            *right.add(source)
        }
    };
    // SAFETY: Each in-range lane uniquely owns this BF16 output element.
    unsafe { output.add(index as usize).write(value) };
    crate::grid_dependency::launch_dependents();
}
