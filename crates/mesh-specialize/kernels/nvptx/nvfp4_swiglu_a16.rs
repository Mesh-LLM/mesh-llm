// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' NVFP4 A16 GEMV and SwiGLU decode at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d: src/ops/linear/nvfp4/nvfp4_a16_gemv.cuh,
// src/ops/linear/nvfp4/nvfp4_codec.cuh, and
// src/ops/linear_swiglu/nvfp4/{nvfp4_linear_swiglu_decode.cu,nvfp4_linear_swiglu_epilogue.cuh}.
// Modification notice: Rust NVPTX port of
// Nvfp4A16GemvSchedule<8, 2, 16, 4, Direct, Default, 2> with the paired
// Nvfp4SwiGluRows<1> policy, rewritten for two separate row-major gate/up matrices
// whose K16 scales are read in NInfer's native M128x4 swizzled layout (no row
// permutation), one reciprocal weight global scale per matrix, dynamic K (K % 64 == 0)
// unrolled by two
// phases with a lane-guarded partial tail phase, guarded tail channels, explicit PTX
// conversion and reduction, the repository SiLU arithmetic, and extra BF16/FP32
// gate, up, and raw-product outputs in the legacy entry; a second activation-only
// entry shares the same mainloop and writes only the final BF16 product.
use core::arch::asm;

use super::fp8_a16_decode::warp_reduce_pair;
use super::nvfp4_linear::swizzled_scale_offset;

pub(super) const WARP_SIZE: u32 = 32;
/// Gate/up pairs per CTA: eight warps, each owning the two paired rows of one channel.
const CHANNELS_PER_CTA: usize = 8;
pub(super) const VALUES_PER_LANE: usize = 16;
pub(super) const VALUES_PER_PHASE: usize = WARP_SIZE as usize * VALUES_PER_LANE;
/// Swizzled scale bytes advanced per phase: 32 K16 groups are eight 512-byte tiles.
const SCALE_BYTES_PER_PHASE: usize = VALUES_PER_PHASE / 64 * 512;
pub(super) const CODE_BYTES_PER_LANE: usize = VALUES_PER_LANE / 2;
pub(super) const ACCUMULATOR_CHAINS: usize = 4;

pub(super) type Chains = [f32; ACCUMULATOR_CHAINS];
/// `accumulators[kRowsPerWarp][kAccumulatorChains]`: index 0 is gate, 1 is up.
pub(super) type Accumulators = [Chains; 2];
/// Sixteen BF16 activations as eight `(x, y)` pairs.
type Values = [(f32, f32); 8];

/// Per-row lane-relative sources: packed codes, the lane's K16 scale byte, and the
/// reciprocal weight global scale (`alpha`).
#[derive(Clone, Copy)]
pub(super) struct Row {
    pub(super) codes: *const u8,
    pub(super) scale: *const u8,
    pub(super) inverse_divisor: f32,
}

#[inline(always)]
pub(super) fn coordinates() -> (u32, u32) {
    let thread: u32;
    let block: u32;
    // SAFETY: Register-only reads of the thread and CTA identifiers.
    unsafe {
        asm!(
            "mov.u32 {thread}, %tid.x;",
            "mov.u32 {block}, %ctaid.x;",
            thread = out(reg32) thread,
            block = out(reg32) block,
            options(pure, nomem, nostack),
        )
    };
    (thread, block)
}

/// `load_nvfp4_codes<Default, 16>`: one naturally aligned 8-byte pack of 16 E2M1 codes.
#[inline(always)]
unsafe fn load_codes(pointer: *const u8) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: The caller supplies an 8-byte aligned, readable span of immutable codes.
    unsafe {
        asm!(
            "ld.global.nc.v2.u32 {{{low}, {high}}}, [{pointer}];",
            low = out(reg32) low,
            high = out(reg32) high,
            pointer = in(reg64) pointer as u64,
            options(pure, readonly, nostack),
        )
    };
    [low, high]
}

/// `Nvfp4ScaleAccess::Direct`: one E4M3 K16 scale byte, zero-extended.
#[inline(always)]
unsafe fn load_scale(pointer: *const u8) -> u32 {
    let bits: u32;
    // SAFETY: The caller supplies one readable, immutable scale byte.
    unsafe {
        asm!(
            "ld.global.nc.u8 {bits}, [{pointer}];",
            bits = out(reg32) bits,
            pointer = in(reg64) pointer as u64,
            options(pure, readonly, nostack),
        )
    };
    bits
}

/// Sixteen BF16 activations as eight BF16x2 words (`activation_pairs[0..8]`).
#[inline(always)]
unsafe fn load_activation_pairs(pointer: *const u16) -> [u32; 8] {
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned, readable span of sixteen BF16 values.
    unsafe {
        asm!(
            "ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{pointer}];",
            "ld.global.v4.u32 {{{e}, {f}, {g}, {h}}}, [{pointer}+16];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            e = out(reg32) e,
            f = out(reg32) f,
            g = out(reg32) g,
            h = out(reg32) h,
            pointer = in(reg64) pointer as u64,
            options(pure, readonly, nostack),
        )
    };
    [a, b, c, d, e, f, g, h]
}

/// `bf16x2_bits_to_float2`: low half is `.x`, high half is `.y`.
#[inline(always)]
fn bf16x2_to_f32x2(bits: u32) -> (f32, f32) {
    (
        f32::from_bits(bits << 16),
        f32::from_bits(bits & 0xffff_0000),
    )
}

/// `decode_nvfp4_e4m3`: the low byte of `bits` is one E4M3 scale. Finite E4M3 is
/// exact in FP16 and therefore in FP32.
#[inline(always)]
fn e4m3_to_f32(bits: u32) -> f32 {
    let value: f32;
    // SAFETY: Register-only conversions; SM89+ provides the FP8x2 to FP16x2 form.
    unsafe {
        asm!(
            "{{ .reg .b16 code, low, high; .reg .b32 halves;",
            "cvt.u16.u32 code, {bits};",
            "cvt.rn.f16x2.e4m3x2 halves, code;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 {value}, low; }}",
            bits = in(reg32) bits,
            value = out(reg32) value,
            options(pure, nomem, nostack),
        )
    };
    value
}

/// `decode_nvfp4_e2m1x2` over one code word: byte `b` holds pair `b`, and each
/// byte's low nibble is `.x`. Every E2M1 value is exact in FP16 and FP32.
#[inline(always)]
fn e2m1x8_to_f32(word: u32) -> [(f32, f32); 4] {
    let (x0, y0, x1, y1, x2, y2, x3, y3): (f32, f32, f32, f32, f32, f32, f32, f32);
    // SAFETY: Register-only conversions; SM100a/SM120a provide the FP4x2 to FP16x2 form.
    unsafe {
        asm!(
            "{{ .reg .b8 q0, q1, q2, q3; .reg .b32 h0, h1, h2, h3;",
            ".reg .b16 l0, u0, l1, u1, l2, u2, l3, u3;",
            "mov.b32 {{q0, q1, q2, q3}}, {word};",
            "cvt.rn.f16x2.e2m1x2 h0, q0;",
            "cvt.rn.f16x2.e2m1x2 h1, q1;",
            "cvt.rn.f16x2.e2m1x2 h2, q2;",
            "cvt.rn.f16x2.e2m1x2 h3, q3;",
            "mov.b32 {{l0, u0}}, h0;",
            "mov.b32 {{l1, u1}}, h1;",
            "mov.b32 {{l2, u2}}, h2;",
            "mov.b32 {{l3, u3}}, h3;",
            "cvt.f32.f16 {x0}, l0;",
            "cvt.f32.f16 {y0}, u0;",
            "cvt.f32.f16 {x1}, l1;",
            "cvt.f32.f16 {y1}, u1;",
            "cvt.f32.f16 {x2}, l2;",
            "cvt.f32.f16 {y2}, u2;",
            "cvt.f32.f16 {x3}, l3;",
            "cvt.f32.f16 {y3}, u3; }}",
            word = in(reg32) word,
            x0 = out(reg32) x0,
            y0 = out(reg32) y0,
            x1 = out(reg32) x1,
            y1 = out(reg32) y1,
            x2 = out(reg32) x2,
            y2 = out(reg32) y2,
            x3 = out(reg32) x3,
            y3 = out(reg32) y3,
            options(pure, nomem, nostack),
        )
    };
    [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]
}

#[inline(always)]
fn fma_rn(left: f32, right: f32, accumulator: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only round-to-nearest fused multiply-add.
    unsafe {
        asm!(
            "fma.rn.f32 {result}, {left}, {right}, {accumulator};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            accumulator = in(reg32) accumulator,
            options(pure, nomem, nostack),
        )
    };
    result
}

#[inline(always)]
fn add_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only round-to-nearest addition.
    unsafe {
        asm!(
            "add.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            options(pure, nomem, nostack),
        )
    };
    result
}

#[inline(always)]
pub(super) fn mul_rn(left: f32, right: f32) -> f32 {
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
pub(super) fn bf16_rn(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Register-only BF16 round-to-nearest-even conversion.
    unsafe {
        asm!(
            "cvt.rn.bf16.f32 {bits}, {value};",
            bits = out(reg16) bits,
            value = in(reg32) value,
            options(pure, nomem, nostack),
        )
    };
    bits
}

/// `warp_reduce_sum`: `x += __shfl_down_sync(full, x, offset)` for 16, 8, 4, 2, 1.
/// Lane 0 holds the reduced value.
#[inline(always)]
fn warp_reduce_sum(value: f32) -> f32 {
    let mut sum = value;
    let mut offset = WARP_SIZE / 2;
    while offset > 0 {
        let partner: u32;
        // SAFETY: All 32 lanes of the warp execute every full-mask shuffle uniformly.
        // Not `pure`: the convergent shuffle must stay in warp-uniform control flow.
        unsafe {
            asm!(
                "shfl.sync.down.b32 {partner}, {value}, {offset}, 0x1f, 0xffffffff;",
                partner = out(reg32) partner,
                value = in(reg32) sum.to_bits(),
                offset = in(reg32) offset,
                options(nomem, nostack),
            )
        };
        sum = add_rn(sum, f32::from_bits(partner));
        offset >>= 1;
    }
    sum
}

/// One pair: `fmaf(code.x * coefficient, activation.x, chain)` and the `.y` twin.
#[inline(always)]
fn accumulate_pair(
    chains: (f32, f32),
    code: (f32, f32),
    coefficient: f32,
    values: (f32, f32),
) -> (f32, f32) {
    (
        fma_rn(mul_rn(code.0, coefficient), values.0, chains.0),
        fma_rn(mul_rn(code.1, coefficient), values.1, chains.1),
    )
}

/// One row of the pair loop: pair `p` feeds chains `(2p) & 3` and `(2p + 1) & 3`.
/// Sixteen values span one K16 group, so a single coefficient covers the lane.
/// Written with constant indices only so the chains stay in registers.
#[inline(always)]
fn accumulate_row(acc: Chains, codes: [u32; 2], coefficient: f32, values: &Values) -> Chains {
    let low = e2m1x8_to_f32(codes[0]);
    let high = e2m1x8_to_f32(codes[1]);
    let (c0, c1) = accumulate_pair((acc[0], acc[1]), low[0], coefficient, values[0]);
    let (c2, c3) = accumulate_pair((acc[2], acc[3]), low[1], coefficient, values[1]);
    let (c0, c1) = accumulate_pair((c0, c1), low[2], coefficient, values[2]);
    let (c2, c3) = accumulate_pair((c2, c3), low[3], coefficient, values[3]);
    let (c0, c1) = accumulate_pair((c0, c1), high[0], coefficient, values[4]);
    let (c2, c3) = accumulate_pair((c2, c3), high[1], coefficient, values[5]);
    let (c0, c1) = accumulate_pair((c0, c1), high[2], coefficient, values[6]);
    let (c2, c3) = accumulate_pair((c2, c3), high[3], coefficient, values[7]);
    [c0, c1, c2, c3]
}

/// One 512-value K phase (`compute_nvfp4_rows` body): per row, the coefficient and
/// code pack; then the shared activation pairs feed both rows.
#[inline(always)]
unsafe fn phase(
    rows: [Row; 2],
    activations: *const u16,
    index: usize,
    acc: Accumulators,
) -> Accumulators {
    let code_offset = index * (VALUES_PER_PHASE / 2);
    let scale_offset = index * SCALE_BYTES_PER_PHASE;
    // SAFETY: The caller keeps this lane's 16-value slice of phase `index` within K, so
    // the code pack, swizzled scale byte, and activation span are in bounds for both rows.
    let (scales, codes, pairs) = unsafe {
        let scales = [
            load_scale(rows[0].scale.wrapping_add(scale_offset)),
            load_scale(rows[1].scale.wrapping_add(scale_offset)),
        ];
        let codes = [
            load_codes(rows[0].codes.wrapping_add(code_offset)),
            load_codes(rows[1].codes.wrapping_add(code_offset)),
        ];
        let activations = activations.wrapping_add(index * VALUES_PER_PHASE);
        (scales, codes, load_activation_pairs(activations))
    };
    let coefficients = [
        mul_rn(e4m3_to_f32(scales[0]), rows[0].inverse_divisor),
        mul_rn(e4m3_to_f32(scales[1]), rows[1].inverse_divisor),
    ];
    let values = [
        bf16x2_to_f32x2(pairs[0]),
        bf16x2_to_f32x2(pairs[1]),
        bf16x2_to_f32x2(pairs[2]),
        bf16x2_to_f32x2(pairs[3]),
        bf16x2_to_f32x2(pairs[4]),
        bf16x2_to_f32x2(pairs[5]),
        bf16x2_to_f32x2(pairs[6]),
        bf16x2_to_f32x2(pairs[7]),
    ];
    [
        accumulate_row(acc[0], codes[0], coefficients[0], &values),
        accumulate_row(acc[1], codes[1], coefficients[1], &values),
    ]
}

/// `sum = 0; sum += chain[c]` for c = 0..3, then the down-shuffle warp reduction.
#[inline(always)]
fn row_total(chains: Chains) -> f32 {
    let sum = add_rn(
        add_rn(add_rn(add_rn(0.0, chains[0]), chains[1]), chains[2]),
        chains[3],
    );
    warp_reduce_sum(sum)
}

/// Fused one-row A16 NVFP4 gate/up GEMV with the paired SwiGLU epilogue.
///
/// Ninfer's T=1 decode schedule: eight warps per CTA, two paired rows per warp
/// (the gate row and the up row of one channel), sixteen values per lane per
/// 512-value K phase, one K16 scale read directly per lane and row, four FP32
/// FMA chains per row, and phases unrolled by two. Chains are summed 0..3 and
/// warp-reduced with down shuffles; lane 0 applies `silu(gate) * up`.
///
/// Weights use canonical row-major low-nibble-first E2M1 and one E4M3 scale per K16
/// group in NInfer's M128x4 swizzled layout (`swizzled_scale_offset`, base at a
/// 128-row boundary); each coefficient is `e4m3(scale) * inverse_divisor`.
///
/// # Safety
/// Launch `grid = [ceil(channels / 8), 1, 1]`, `block = [256, 1, 1]`, with no
/// dynamic shared memory. Require `1 <= channels <= 32768` and `width` a multiple
/// of 64 in `64..=32768`. `input` covers `width` BF16 elements and is 16-byte
/// aligned. Each packed matrix covers `channels * width / 2` bytes and is 8-byte
/// aligned; each scale plane covers `ceil(channels / 128) * 128 * width / 16` bytes. Weights stay
/// unmodified during the launch. Both inverse weight divisors are finite and
/// positive. The two BF16 outputs cover `channels` elements, both raw outputs cover
/// `channels` FP32 elements, the raw product covers `channels` FP32 elements, and
/// activation covers `channels` BF16 elements. All buffers are aligned for their
/// element types, pairwise disjoint, and live through launch completion. The host
/// validates finite inputs/weights and outputs before accepting the report.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_a16(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    gate_output: *mut u16,
    gate_raw: *mut f32,
    up_output: *mut u16,
    up_raw: *mut f32,
    activation_raw: *mut f32,
    activation: *mut u16,
    channels: u32,
    width: u32,
    gate_inverse_divisor: f32,
    up_inverse_divisor: f32,
) {
    let rows = [
        Row {
            codes: gate_codes,
            scale: gate_scales,
            inverse_divisor: gate_inverse_divisor,
        },
        Row {
            codes: up_codes,
            scale: up_scales,
            inverse_divisor: up_inverse_divisor,
        },
    ];
    // SAFETY: The entry contract supplies immutable, aligned input and weight spans.
    let Some((lane, channel, gate, up)) = (unsafe { paired_totals(input, rows, channels, width) })
    else {
        return;
    };
    if lane == 0 {
        let product = activation_product(gate, up);
        // SAFETY: Lane 0 exclusively owns this in-range channel in every disjoint output.
        unsafe {
            gate_raw.add(channel).write(gate);
            gate_output.add(channel).write(bf16_rn(gate));
            up_raw.add(channel).write(up);
            up_output.add(channel).write(bf16_rn(up));
            activation_raw.add(channel).write(product);
            activation.add(channel).write(bf16_rn(product));
        }
    }
}

/// Activation-only stream entry using the same reductions and BF16 conversion as the legacy entry.
///
/// # Safety
/// Input, weights, divisors, and launch geometry follow `nvfp4_swiglu_a16`'s contract.
/// `activation` covers `channels` aligned BF16 elements, is disjoint from all inputs,
/// and remains live through launch completion. No intermediate output buffers are required.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_a16_act(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    activation: *mut u16,
    channels: u32,
    width: u32,
    gate_inverse_divisor: f32,
    up_inverse_divisor: f32,
) {
    let rows = [
        Row {
            codes: gate_codes,
            scale: gate_scales,
            inverse_divisor: gate_inverse_divisor,
        },
        Row {
            codes: up_codes,
            scale: up_scales,
            inverse_divisor: up_inverse_divisor,
        },
    ];
    // SAFETY: The entry contract supplies immutable, aligned input and weight spans.
    let Some((lane, channel, gate, up)) = (unsafe { paired_totals(input, rows, channels, width) })
    else {
        return;
    };
    if lane == 0 {
        let product = activation_product(gate, up);
        // SAFETY: Lane 0 exclusively owns this in-range channel in the disjoint output.
        unsafe { activation.add(channel).write(bf16_rn(product)) };
    }
}

/// `nvfp4_swiglu_a16_act` with Ninfer's FP32 SiLU (`x / (1 + expf(-x))`, from
/// `src/ops/common/math.cuh`) in place of the repository's FP64 stable SiLU.
/// Modified: only the epilogue activation differs; reductions and BF16 rounding match.
///
/// # Safety
/// Same contract as `nvfp4_swiglu_a16_act`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_a16_act_ninfer_silu(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    activation: *mut u16,
    channels: u32,
    width: u32,
    gate_inverse_divisor: f32,
    up_inverse_divisor: f32,
) {
    let rows = [
        Row {
            codes: gate_codes,
            scale: gate_scales,
            inverse_divisor: gate_inverse_divisor,
        },
        Row {
            codes: up_codes,
            scale: up_scales,
            inverse_divisor: up_inverse_divisor,
        },
    ];
    // SAFETY: The entry contract supplies immutable, aligned input and weight spans.
    let Some((lane, channel, gate, up)) = (unsafe { paired_totals(input, rows, channels, width) })
    else {
        return;
    };
    if lane == 0 {
        let product = mul_rn(super::silu::silu_ninfer(gate), up);
        // SAFETY: Lane 0 exclusively owns this in-range channel in the disjoint output.
        unsafe { activation.add(channel).write(bf16_rn(product)) };
    }
}

/// Loads of one phase for both rows, held in registers until the FMAs consume them.
struct PhaseLoads {
    scales: [u32; 2],
    codes: [[u32; 2]; 2],
    pairs: [u32; 8],
}

#[inline(always)]
unsafe fn load_codes_stream(pointer: *const u8) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: The caller supplies an 8-byte aligned, readable span of immutable codes.
    unsafe {
        asm!(
            "ld.global.nc.L1::no_allocate.v2.u32 {{{low}, {high}}}, [{pointer}];",
            low = out(reg32) low,
            high = out(reg32) high,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [low, high]
}

#[inline(always)]
unsafe fn load_scale_ordered(pointer: *const u8) -> u32 {
    let bits: u32;
    // SAFETY: The caller supplies one readable, immutable scale byte.
    unsafe {
        asm!(
            "ld.global.nc.u8 {bits}, [{pointer}];",
            bits = out(reg32) bits,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    bits
}

#[inline(always)]
unsafe fn load_activation_pairs_nc(pointer: *const u16) -> [u32; 8] {
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned, readable span of sixteen BF16 values.
    unsafe {
        asm!(
            "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{pointer}];",
            "ld.global.nc.v4.u32 {{{e}, {f}, {g}, {h}}}, [{pointer}+16];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            e = out(reg32) e,
            f = out(reg32) f,
            g = out(reg32) g,
            h = out(reg32) h,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [a, b, c, d, e, f, g, h]
}

/// Every load of phase `index`, in the order scale, code, activation per row.
#[inline(always)]
unsafe fn phase_loads(rows: [Row; 2], activations: *const u16, index: usize) -> PhaseLoads {
    let code_offset = index * (VALUES_PER_PHASE / 2);
    let scale_offset = index * SCALE_BYTES_PER_PHASE;
    // SAFETY: The caller keeps this lane's 16-value slice of phase `index` within K.
    unsafe {
        PhaseLoads {
            scales: [
                load_scale_ordered(rows[0].scale.wrapping_add(scale_offset)),
                load_scale_ordered(rows[1].scale.wrapping_add(scale_offset)),
            ],
            codes: [
                load_codes_stream(rows[0].codes.wrapping_add(code_offset)),
                load_codes_stream(rows[1].codes.wrapping_add(code_offset)),
            ],
            pairs: load_activation_pairs_nc(activations.wrapping_add(index * VALUES_PER_PHASE)),
        }
    }
}

/// The arithmetic of `phase` over preloaded operands.
#[inline(always)]
fn phase_compute(rows: [Row; 2], loads: &PhaseLoads, acc: Accumulators) -> Accumulators {
    let coefficients = [
        mul_rn(e4m3_to_f32(loads.scales[0]), rows[0].inverse_divisor),
        mul_rn(e4m3_to_f32(loads.scales[1]), rows[1].inverse_divisor),
    ];
    let values = [
        bf16x2_to_f32x2(loads.pairs[0]),
        bf16x2_to_f32x2(loads.pairs[1]),
        bf16x2_to_f32x2(loads.pairs[2]),
        bf16x2_to_f32x2(loads.pairs[3]),
        bf16x2_to_f32x2(loads.pairs[4]),
        bf16x2_to_f32x2(loads.pairs[5]),
        bf16x2_to_f32x2(loads.pairs[6]),
        bf16x2_to_f32x2(loads.pairs[7]),
    ];
    [
        accumulate_row(acc[0], loads.codes[0], coefficients[0], &values),
        accumulate_row(acc[1], loads.codes[1], coefficients[1], &values),
    ]
}

/// Two phases: all loads issue before either phase's arithmetic.
#[inline(always)]
pub(super) unsafe fn phase_pair_v2(
    rows: [Row; 2],
    activations: *const u16,
    first: usize,
    acc: Accumulators,
) -> Accumulators {
    // SAFETY: The caller keeps phases `first` and `first + 1` within K.
    let (a, b) = unsafe {
        (
            phase_loads(rows, activations, first),
            phase_loads(rows, activations, first + 1),
        )
    };
    let acc = phase_compute(rows, &a, acc);
    phase_compute(rows, &b, acc)
}

/// `paired_totals` with batched loads; phase order and chain arithmetic are unchanged.
#[inline(always)]
pub(super) unsafe fn paired_totals_v2(
    input: *const u16,
    matrices: [Row; 2],
    channels: u32,
    width: u32,
) -> Option<(usize, usize, f32, f32)> {
    let (thread, block) = coordinates();
    let lane = (thread % WARP_SIZE) as usize;
    let warp = (thread / WARP_SIZE) as usize;
    let channel = block as usize * CHANNELS_PER_CTA + warp;
    if channel >= channels as usize {
        return None;
    }
    let width = width as usize;
    let code_row = channel * (width / 2) + lane * CODE_BYTES_PER_LANE;
    let scale_row = swizzled_scale_offset(channel, lane, width);
    let rows = [
        Row {
            codes: matrices[0].codes.wrapping_add(code_row),
            scale: matrices[0].scale.wrapping_add(scale_row),
            inverse_divisor: matrices[0].inverse_divisor,
        },
        Row {
            codes: matrices[1].codes.wrapping_add(code_row),
            scale: matrices[1].scale.wrapping_add(scale_row),
            inverse_divisor: matrices[1].inverse_divisor,
        },
    ];
    let activations = input.wrapping_add(lane * VALUES_PER_LANE);
    let phases = width / VALUES_PER_PHASE;
    let mut acc: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; 2];
    if width == STATIC_WIDTH {
        // SAFETY: Ten full phases end at K = 5120.
        unsafe {
            acc = phase_pair_v2(rows, activations, 0, acc);
            acc = phase_pair_v2(rows, activations, 2, acc);
            acc = phase_pair_v2(rows, activations, 4, acc);
            acc = phase_pair_v2(rows, activations, 6, acc);
            acc = phase_pair_v2(rows, activations, 8, acc);
        }
    } else {
        let mut current = 0;
        while current + 2 <= phases {
            // SAFETY: Both full phases end at or below K.
            acc = unsafe { phase_pair_v2(rows, activations, current, acc) };
            current += 2;
        }
        if current < phases {
            // SAFETY: The final odd full phase ends at `phases * 512 <= K`.
            let loads = unsafe { phase_loads(rows, activations, current) };
            acc = phase_compute(rows, &loads, acc);
        }
        if lane * VALUES_PER_LANE < width - phases * VALUES_PER_PHASE {
            // SAFETY: This lane's slice of the partial phase ends at or below K.
            let loads = unsafe { phase_loads(rows, activations, phases) };
            acc = phase_compute(rows, &loads, acc);
        }
    }
    let (gate, up) = warp_reduce_pair(chain_sum(acc[0]), chain_sum(acc[1]));
    Some((lane, channel, gate, up))
}

/// `row_total` without the reduction: `sum = 0; sum += chain[c]` for c = 0..3.
#[inline(always)]
pub(super) fn chain_sum(chains: Chains) -> f32 {
    add_rn(
        add_rn(add_rn(add_rn(0.0, chains[0]), chains[1]), chains[2]),
        chains[3],
    )
}

/// `MESH_SPECIALIZE_DECODE_CODEGEN=v2` form of `nvfp4_swiglu_a16_act`.
///
/// Identical arithmetic and phase/chain/reduction order. Code generation only:
/// `ld.global.nc.L1::no_allocate` weight codes, `ld.global.nc` activations, ordered
/// (non-`pure`) loads issued two phases deep before their conversions and FMAs, and
/// gate and up shuffle reductions interleaved level by level.
///
/// # Safety
/// Same contract as `nvfp4_swiglu_a16_act`, and additionally `input` is not written
/// during the launch.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_a16_act_v2(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    activation: *mut u16,
    channels: u32,
    width: u32,
    gate_inverse_divisor: f32,
    up_inverse_divisor: f32,
) {
    let rows = [
        Row {
            codes: gate_codes,
            scale: gate_scales,
            inverse_divisor: gate_inverse_divisor,
        },
        Row {
            codes: up_codes,
            scale: up_scales,
            inverse_divisor: up_inverse_divisor,
        },
    ];
    // SAFETY: The entry contract supplies immutable, aligned input and weight spans.
    let Some((lane, channel, gate, up)) =
        (unsafe { paired_totals_v2(input, rows, channels, width) })
    else {
        return;
    };
    if lane == 0 {
        let product = activation_product(gate, up);
        // SAFETY: Lane 0 exclusively owns this in-range channel in the disjoint output.
        unsafe { activation.add(channel).write(bf16_rn(product)) };
    }
}

#[inline(always)]
fn activation_product(gate: f32, up: f32) -> f32 {
    // `Nvfp4SwiGluEpilogue::apply_pair` with the repository SiLU arithmetic.
    mul_rn(super::silu::silu(gate), up)
}

/// The model's hidden width, the K of Ninfer's static decode instance.
const STATIC_WIDTH: usize = 5120;

/// Ten full phases in order, written out so every load is a constant offset.
///
/// # Safety
/// `rows` and `activations` cover K = `STATIC_WIDTH` for this lane.
#[inline(always)]
unsafe fn static_phases(
    rows: [Row; 2],
    activations: *const u16,
    acc: Accumulators,
) -> Accumulators {
    // SAFETY: The caller guarantees K = 5120, so phases 0..10 are all in bounds.
    unsafe {
        let acc = phase(rows, activations, 0, acc);
        let acc = phase(rows, activations, 1, acc);
        let acc = phase(rows, activations, 2, acc);
        let acc = phase(rows, activations, 3, acc);
        let acc = phase(rows, activations, 4, acc);
        let acc = phase(rows, activations, 5, acc);
        let acc = phase(rows, activations, 6, acc);
        let acc = phase(rows, activations, 7, acc);
        let acc = phase(rows, activations, 8, acc);
        phase(rows, activations, 9, acc)
    }
}

/// Shared mainloop; constant-indexed chains and gate/up reduction order stay unchanged.
#[inline(always)]
unsafe fn paired_totals(
    input: *const u16,
    matrices: [Row; 2],
    channels: u32,
    width: u32,
) -> Option<(usize, usize, f32, f32)> {
    let (thread, block) = coordinates();
    let lane = (thread % WARP_SIZE) as usize;
    let warp = (thread / WARP_SIZE) as usize;
    let channel = block as usize * CHANNELS_PER_CTA + warp;
    if channel >= channels as usize {
        // Warp-uniform exit: the whole warp owns this one channel, and no barrier follows.
        return None;
    }
    let width = width as usize;
    let code_row = channel * (width / 2) + lane * CODE_BYTES_PER_LANE;
    // The lane is the K16 group within a phase: swizzled offset of group `lane`; each
    // further phase adds 32 groups, i.e. eight 512-byte tiles (`SCALE_BYTES_PER_PHASE`).
    let scale_row = swizzled_scale_offset(channel, lane, width);
    // Lane-relative bases may lie past the allocation for lanes with no slice when
    // K < 512; `wrapping_add` forms them without an in-bounds claim, and only slices
    // proven below K are dereferenced.
    let rows = [
        Row {
            codes: matrices[0].codes.wrapping_add(code_row),
            scale: matrices[0].scale.wrapping_add(scale_row),
            inverse_divisor: matrices[0].inverse_divisor,
        },
        Row {
            codes: matrices[1].codes.wrapping_add(code_row),
            scale: matrices[1].scale.wrapping_add(scale_row),
            inverse_divisor: matrices[1].inverse_divisor,
        },
    ];
    let activations = input.wrapping_add(lane * VALUES_PER_LANE);
    let phases = width / VALUES_PER_PHASE;
    let mut acc: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; 2];

    // Ninfer d44ab584 instantiates the decode schedule at static K = 5120 and fully
    // unrolls its ten phases; the order of phases is unchanged, so the result is too.
    if width == STATIC_WIDTH {
        // SAFETY: All ten full phases end at K = 5120.
        acc = unsafe { static_phases(rows, activations, acc) };
        return Some((lane, channel, row_total(acc[0]), row_total(acc[1])));
    }
    // Other K unroll by two.
    let mut current = 0;
    while current + 2 <= phases {
        // SAFETY: Both full phases end at or below K because `current + 2 <= K / 512`.
        unsafe {
            acc = phase(rows, activations, current, acc);
            acc = phase(rows, activations, current + 1, acc);
        }
        current += 2;
    }
    if current < phases {
        // SAFETY: The final odd full phase ends at `phases * 512 <= K`.
        acc = unsafe { phase(rows, activations, current, acc) };
    }
    // K % 16 == 0, so each lane's 16-value slice of a partial phase is wholly in or out.
    // Divergence here reconverges before the full-mask reductions below.
    if lane * VALUES_PER_LANE < width - phases * VALUES_PER_PHASE {
        // SAFETY: This lane's slice of the partial phase ends at or below K.
        acc = unsafe { phase(rows, activations, phases, acc) };
    }

    let gate = row_total(acc[0]);
    let up = row_total(acc[1]);
    Some((lane, channel, gate, up))
}
