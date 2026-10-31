// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' fused GDN norm and gating projection at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d (Neroued/ninfer):
// src/ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_proj_27.cu
// (gdn_norm_gating_27_simt<Tile = 1, Threads = 512>) with the scalar helpers of
// src/ops/common/math.cuh and src/ops/common/warp.cuh.
// Modification notice: Rust NVPTX port with dynamic width (width % 8 == 0) and the
// head count taken from the grid, explicit PTX arithmetic, constant-index
// accumulators, and a different output contract. The gate arithmetic is the
// repository's shared `gate_values` (stable ex2/lg2 sigmoid and softplus) instead of
// NInfer's expf/log1pf; beta is written as BF16 and `decay = exp(g)` is written too,
// because the downstream `gdn_recurrent_ninfer` consumes exactly those tensors.
// NInfer's `a * inv + bias` is emitted as one `fma.rn` (nvcc's default `-fmad=true`
// contraction). A/B parameters may be BF16 or FP32 (`f32_params`).
use core::arch::asm;

use super::fp8_a16_decode::{add_rn, bf16_rn, fma_rn, warp_reduce_sum};
use crate::gdn_prepare::gate_values;

const THREADS: usize = 512;
const WARPS: u32 = 16;
/// Shared layout in f32 slots: `partial[3][WARPS]` (A dot, B dot, sum of squares), then 1/rms.
const INVERSE_SLOT: u32 = 3 * WARPS;
const LOAD_VALUES: usize = 8;

/// Per-thread running (A dot, B dot, sum of squares).
type Dots = (f32, f32, f32);

/// Eight values of the A row, B row, norm weight, and activation as BF16x2 words.
struct Chunk {
    a: [u32; 4],
    b: [u32; 4],
    n: [u32; 4],
    x: [u32; 4],
}

#[inline(always)]
fn coordinates() -> (u32, u32, u32, u32) {
    let thread: u32;
    let head: u32;
    let heads: u32;
    let row: u32;
    // SAFETY: Register-only reads of the thread, CTA, and grid identifiers.
    unsafe {
        asm!(
            "mov.u32 {thread}, %tid.x;",
            "mov.u32 {head}, %ctaid.x;",
            "mov.u32 {heads}, %nctaid.x;",
            "mov.u32 {row}, %ctaid.y;",
            thread = out(reg32) thread,
            head = out(reg32) head,
            heads = out(reg32) heads,
            row = out(reg32) row,
            options(nomem, nostack),
        )
    };
    (thread, head, heads, row)
}

#[inline(always)]
fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Declares this CTA's 196-byte scratch (3 * 16 partials and one inverse).
    unsafe {
        asm!(
            ".shared .align 4 .b8 gdn_norm_gating_partials[196];",
            "mov.u32 {base}, gdn_norm_gating_partials;",
            base = out(reg32) base,
            options(nostack),
        )
    };
    base
}

#[inline(always)]
fn store_shared(base: u32, slot: u32, value: f32) {
    let address = base + slot * 4;
    // SAFETY: Callers use slots 0..=INVERSE_SLOT of the 196-byte array.
    unsafe {
        asm!(
            "st.shared.f32 [{address}], {value};",
            address = in(reg32) address,
            value = in(reg32) value,
            options(nostack),
        )
    };
}

#[inline(always)]
fn load_shared(base: u32, slot: u32) -> f32 {
    let value: f32;
    let address = base + slot * 4;
    // SAFETY: Callers use slots 0..=INVERSE_SLOT of the 196-byte array.
    unsafe {
        asm!(
            "ld.shared.f32 {value}, [{address}];",
            value = out(reg32) value,
            address = in(reg32) address,
            options(nostack),
        )
    };
    value
}

#[inline(always)]
fn barrier() {
    // SAFETY: All 512 threads of the CTA reach each barrier uniformly.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
fn mul_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only round-to-nearest multiplication.
    unsafe {
        asm!(
            "mul.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            options(pure, nomem, nostack),
        )
    };
    result
}

#[inline(always)]
fn div_rn(numerator: f32, denominator: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only round-to-nearest division (nvcc's default `-prec-div=true`).
    unsafe {
        asm!(
            "div.rn.f32 {result}, {numerator}, {denominator};",
            result = out(reg32) result,
            numerator = in(reg32) numerator,
            denominator = in(reg32) denominator,
            options(pure, nomem, nostack),
        )
    };
    result
}

/// CUDA `rsqrtf` without fast-math.
#[inline(always)]
fn rsqrt_approx(value: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only approximate reciprocal square root.
    unsafe {
        asm!(
            "rsqrt.approx.f32 {result}, {value};",
            result = out(reg32) result,
            value = in(reg32) value,
            options(pure, nomem, nostack),
        )
    };
    result
}

/// `bf16x2_bits_to_float2`: low half is `.0`, high half is `.1`.
#[inline(always)]
fn split(bits: u32) -> (f32, f32) {
    (
        f32::from_bits(bits << 16),
        f32::from_bits(bits & 0xffff_0000),
    )
}

/// Eight BF16 values as four BF16x2 words through the read-only data path.
#[inline(always)]
unsafe fn load_immutable(pointer: *const u16) -> [u32; 4] {
    let (x, y, z, w): (u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned, readable span of eight BF16 values
    // that stays unmodified during the launch.
    unsafe {
        asm!(
            "ld.global.nc.v4.u32 {{{x}, {y}, {z}, {w}}}, [{pointer}];",
            x = out(reg32) x,
            y = out(reg32) y,
            z = out(reg32) z,
            w = out(reg32) w,
            pointer = in(reg64) pointer as u64,
            options(pure, readonly, nostack),
        )
    };
    [x, y, z, w]
}

/// As `load_immutable`, coherent: the activation is written by the previous kernel.
#[inline(always)]
unsafe fn load_activation(pointer: *const u16) -> [u32; 4] {
    let (x, y, z, w): (u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned, readable span of eight BF16 values.
    unsafe {
        asm!(
            "ld.global.v4.u32 {{{x}, {y}, {z}, {w}}}, [{pointer}];",
            x = out(reg32) x,
            y = out(reg32) y,
            z = out(reg32) z,
            w = out(reg32) w,
            pointer = in(reg64) pointer as u64,
            options(pure, readonly, nostack),
        )
    };
    [x, y, z, w]
}

/// `rows = [a_row, b_row, norm_weight]`; `base` is a multiple of eight below `width`.
#[inline(always)]
unsafe fn load_chunk(rows: [*const u16; 3], x: *const u16, base: usize) -> Chunk {
    // SAFETY: The caller keeps `base + 8 <= width` and 16-byte alignment for every span.
    unsafe {
        Chunk {
            a: load_immutable(rows[0].add(base)),
            b: load_immutable(rows[1].add(base)),
            n: load_immutable(rows[2].add(base)),
            x: load_activation(x.add(base)),
        }
    }
}

/// One BF16x2 word of `[a, b, n, x]`. `z = v * (1 + n)`; dots use FMA in pair order;
/// the sum of squares of the raw (unnormalized) activation uses FMA.
#[inline(always)]
fn step(acc: Dots, words: [u32; 4]) -> Dots {
    let (a_x, a_y) = split(words[0]);
    let (b_x, b_y) = split(words[1]);
    let (n_x, n_y) = split(words[2]);
    let (v_x, v_y) = split(words[3]);
    let z_x = mul_rn(v_x, add_rn(1.0, n_x));
    let z_y = mul_rn(v_y, add_rn(1.0, n_y));
    let (mut a_dot, mut b_dot, mut squares) = acc;
    a_dot = fma_rn(a_x, z_x, a_dot);
    a_dot = fma_rn(a_y, z_y, a_dot);
    b_dot = fma_rn(b_x, z_x, b_dot);
    b_dot = fma_rn(b_y, z_y, b_dot);
    squares = fma_rn(v_x, v_x, squares);
    squares = fma_rn(v_y, v_y, squares);
    (a_dot, b_dot, squares)
}

impl Chunk {
    /// Constant word indices only, so every array stays in registers.
    #[inline(always)]
    fn accumulate(&self, acc: Dots) -> Dots {
        let acc = step(acc, [self.a[0], self.b[0], self.n[0], self.x[0]]);
        let acc = step(acc, [self.a[1], self.b[1], self.n[1], self.x[1]]);
        let acc = step(acc, [self.a[2], self.b[2], self.n[2], self.x[2]]);
        step(acc, [self.a[3], self.b[3], self.n[3], self.x[3]])
    }
}

/// Thread 0's sequential sum over the 16 warp partials (`a += partial[0][w]`, ...).
#[inline(always)]
fn block_totals(shared: u32) -> Dots {
    let mut totals: Dots = (0.0, 0.0, 0.0);
    let mut warp = 0;
    while warp < WARPS {
        totals = (
            add_rn(totals.0, load_shared(shared, warp)),
            add_rn(totals.1, load_shared(shared, WARPS + warp)),
            add_rn(totals.2, load_shared(shared, 2 * WARPS + warp)),
        );
        warp += 1;
    }
    totals
}

/// One per-head parameter, FP32 or BF16.
#[inline(always)]
unsafe fn load_parameter(pointer: *const u8, index: usize, is_f32: bool) -> f32 {
    if is_f32 {
        // SAFETY: The caller supplies `heads` aligned readable f32 values.
        unsafe { *pointer.cast::<f32>().add(index) }
    } else {
        // SAFETY: The caller supplies `heads` aligned readable BF16 values.
        f32::from_bits(u32::from(unsafe { *pointer.cast::<u16>().add(index) }) << 16)
    }
}

/// Fused single-row GDN input norm, both gating dots, and gate arithmetic.
///
/// One CTA per value head. Each of 512 threads walks eight-value chunks strided by
/// 4096 values and accumulates, in FP32 with FMA, `A·z`, `B·z` (`z = x * (1 + norm)`,
/// the weight applied before the RMS factor) and `sum(x * x)`. Warp shuffle-down sums
/// feed 16 shared partials; thread 0 adds them in warp order, forms
/// `inv = rsqrt(sum / width + epsilon)`, and writes
/// `beta = bf16(sigmoid(B·z * inv))`, `g = -exp(a_log) * softplus(fma(A·z, inv,
/// dt_bias))`, and `decay = exp(g)`. All CTAs then recompute the same `inv` from shared
/// memory and each writes a disjoint pair-aligned slice of
/// `normalized = bf16((x * inv) * (1 + norm))`.
///
/// # Safety
/// Launch `grid = [heads, rows, 1]`, `block = [512, 1, 1]`; CTA row `y` reads and writes
/// row `y` of every row-major span below (`grid.y = 1` is the single-row decode). `width` is a
/// multiple of 8 with `ceil(width / 2 / heads) <= 512`; `heads <= 65535`. `x`,
/// `norm_weight`, `a_weight`, and `b_weight` are 16-byte aligned BF16 spans of `width`,
/// `width` per row, `heads * width`, and `heads * width` values; the weights stay unmodified
/// during the launch. `a_log` and `dt_bias` each hold `heads` aligned values, FP32 when
/// `f32_params != 0`, otherwise BF16. `normalized` and `beta` cover `width` and `heads`
/// writable BF16 values per row; `gate` and `decay` cover `heads` writable f32 values per
/// row. All
/// inputs and outputs are pairwise disjoint and live until completion. Inputs and
/// `a_log` must be finite with `a_log` in [-80, 80].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_norm_gating_ninfer(
    x: *const u16,
    norm_weight: *const u16,
    a_weight: *const u16,
    b_weight: *const u16,
    a_log: *const u8,
    dt_bias: *const u8,
    normalized: *mut u16,
    beta: *mut u16,
    gate: *mut f32,
    decay: *mut f32,
    width: u32,
    epsilon: f32,
    f32_params: u32,
) {
    crate::grid_dependency::wait();
    let shared = shared_base();
    let (thread, head, heads, row) = coordinates();
    let (width_usize, head_usize) = (width as usize, head as usize);
    let row_usize = row as usize;
    // SAFETY: The caller sizes every activation and output span for `grid.y` rows; row 0
    // leaves the pointers unchanged, so the single-row launch is the decode kernel.
    let (x, normalized, beta, gate, decay) = unsafe {
        let heads_usize = heads as usize;
        (
            x.add(row_usize * width_usize),
            normalized.add(row_usize * width_usize),
            beta.add(row_usize * heads_usize),
            gate.add(row_usize * heads_usize),
            decay.add(row_usize * heads_usize),
        )
    };
    // SAFETY: Head rows lie inside the `heads * width` weight spans.
    let (a_row, b_row) = unsafe {
        (
            a_weight.add(head_usize * width_usize),
            b_weight.add(head_usize * width_usize),
        )
    };
    let mut acc: Dots = (0.0, 0.0, 0.0);
    let mut base = thread as usize * LOAD_VALUES;
    while base < width_usize {
        // SAFETY: `base + 8 <= width` because width is a multiple of eight.
        let chunk = unsafe { load_chunk([a_row, b_row, norm_weight], x, base) };
        acc = chunk.accumulate(acc);
        base += THREADS * LOAD_VALUES;
    }
    let (lane, warp) = (thread & 31, thread >> 5);
    let a_dot = warp_reduce_sum(acc.0);
    let b_dot = warp_reduce_sum(acc.1);
    let squares = warp_reduce_sum(acc.2);
    if lane == 0 {
        store_shared(shared, warp, a_dot);
        store_shared(shared, WARPS + warp, b_dot);
        store_shared(shared, 2 * WARPS + warp, squares);
    }
    barrier();

    if thread == 0 {
        let (a_total, b_total, squares_total) = block_totals(shared);
        let mean = div_rn(squares_total, width as f32);
        let inverse = rsqrt_approx(add_rn(mean, epsilon));
        store_shared(shared, INVERSE_SLOT, inverse);
        let is_f32 = f32_params != 0;
        // SAFETY: Per-head parameters cover `heads` values.
        let (log, bias) = unsafe {
            (
                load_parameter(a_log, head_usize, is_f32),
                load_parameter(dt_bias, head_usize, is_f32),
            )
        };
        // `gate_values` computes `a + dt_bias`; passing the fused `fma(a, inv, bias)` with a
        // zero bias reproduces NInfer's single-rounding `a * inv + bias` exactly.
        let softplus_input = fma_rn(a_total, inverse, bias);
        let (beta_value, gate_value, decay_value) =
            gate_values(softplus_input, mul_rn(b_total, inverse), log, 0.0);
        // SAFETY: Thread 0 of each CTA exclusively owns this head's three outputs.
        unsafe {
            beta.add(head_usize).write(beta_value);
            gate.add(head_usize).write(gate_value);
            decay.add(head_usize).write(decay_value);
        }
    }
    barrier();

    let inverse = load_shared(shared, INVERSE_SLOT);
    let pairs = width_usize / 2;
    let per_head = pairs.div_ceil(heads as usize);
    let pair = head_usize * per_head + thread as usize;
    if (thread as usize) < per_head && pair < pairs {
        // SAFETY: `pair < width / 2` and both spans are 4-byte aligned.
        let (norm_bits, x_bits) = unsafe {
            (
                *norm_weight.cast::<u32>().add(pair),
                *x.cast::<u32>().add(pair),
            )
        };
        let (n_x, n_y) = split(norm_bits);
        let (v_x, v_y) = split(x_bits);
        let low = bf16_rn(mul_rn(mul_rn(v_x, inverse), add_rn(1.0, n_x)));
        let high = bf16_rn(mul_rn(mul_rn(v_y, inverse), add_rn(1.0, n_y)));
        // SAFETY: The per-head pair slices are disjoint and cover `width / 2` pairs.
        unsafe {
            normalized
                .cast::<u32>()
                .add(pair)
                .write(u32::from(low) | (u32::from(high) << 16));
        }
    }
    crate::grid_dependency::launch_dependents();
}
