// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear/nvfp4/{nvfp4_a16_gemv.cuh,nvfp4_codec.cuh} and
// src/ops/linear_swiglu/nvfp4/{nvfp4_linear_swiglu_decode.cu,
// nvfp4_linear_swiglu_epilogue.cuh}; FP32 SiLU from src/ops/common/math.cuh.
// Modification: Rust NVPTX K5120 ordinary gate/up decode shared across named
// independent token chains, following the local ordinary loads-first Rust port.
//! Inactive source candidate. No module registration or production selector.
//! Contract, local asm inventory, and unrun gates are in the scoped handoff.
use core::arch::asm;

use super::{
    nvfp4_linear::swizzled_scale_offset,
    nvfp4_swiglu_a16::{Accumulators, Row, coordinates},
};

const K: usize = 5120;
const PHASE_VALUES: usize = 512;
const PHASES: usize = K / PHASE_VALUES;
const SCALE_STEP: usize = PHASE_VALUES / 64 * 512;
const _: () = assert!(PHASES == 10 && PHASES % 2 == 0);

// Only literal field/index selection is used, including in the epilogue.
// No token-indexed array, iterator, shared memory, or inter-token sum exists.
struct Tokens<V> {
    t1: V,
    t2: V,
    t3: V,
    t4: V,
    t5: V,
}

impl<V: Copy> Tokens<V> {
    #[inline(always)]
    fn splat(value: V) -> Self {
        Self {
            t1: value,
            t2: value,
            t3: value,
            t4: value,
            t5: value,
        }
    }
}

type Pairs = [u32; 8];
type Decoded = [(f32, f32); 8];

#[derive(Clone, Copy)]
struct WeightLoads {
    scales: [u32; 2],
    codes: [[u32; 2]; 2],
}

impl WeightLoads {
    const ZERO: Self = Self {
        scales: [0; 2],
        codes: [[0; 2]; 2],
    };
}

#[inline(always)]
unsafe fn load_codes(pointer: *const u8) -> [u32; 2] {
    let (lo, hi): (u32, u32);
    // SAFETY: Caller supplies eight readable immutable device bytes, aligned
    // to eight bytes and live through completion, disjoint from every write.
    unsafe {
        asm!("ld.global.nc.v2.u32 {{{lo}, {hi}}}, [{p}];",
            lo = out(reg32) lo, hi = out(reg32) hi, p = in(reg64) pointer as u64,
            options(readonly, nostack));
    }
    [lo, hi]
}

#[inline(always)]
unsafe fn load_scale(pointer: *const u8) -> u32 {
    let bits: u32;
    // SAFETY: Caller supplies one readable immutable device scale byte, live
    // through completion and disjoint from every write. Byte alignment suffices.
    unsafe {
        asm!("ld.global.nc.u8 {bits}, [{p}];", bits = out(reg32) bits,
            p = in(reg64) pointer as u64, options(readonly, nostack));
    }
    bits
}

#[inline(always)]
unsafe fn load_pairs(pointer: *const u16) -> Pairs {
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: Caller supplies sixteen readable BF16s, 16-byte aligned and live
    // through completion, immutable and disjoint from every output write.
    unsafe {
        asm!(
            "ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
            "ld.global.v4.u32 {{{e}, {f}, {g}, {h}}}, [{p}+16];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c,
            d = out(reg32) d, e = out(reg32) e, f = out(reg32) f,
            g = out(reg32) g, h = out(reg32) h, p = in(reg64) pointer as u64,
            options(readonly, nostack));
    }
    [a, b, c, d, e, f, g, h]
}

#[inline(always)]
unsafe fn load_weights(rows: [Row; 2], phase: usize) -> WeightLoads {
    // SAFETY: phase<10; lane-relative code spans end within both live immutable
    // rows, and scale bytes within padded native planes. Offsets preserve
    // eight-byte code alignment; every source is disjoint from output.
    unsafe {
        WeightLoads {
            scales: [
                load_scale(rows[0].scale.wrapping_add(phase * SCALE_STEP)),
                load_scale(rows[1].scale.wrapping_add(phase * SCALE_STEP)),
            ],
            codes: [
                load_codes(rows[0].codes.wrapping_add(phase * 256)),
                load_codes(rows[1].codes.wrapping_add(phase * 256)),
            ],
        }
    }
}

#[inline(always)]
fn decode_scale(bits: u32) -> f32 {
    let value: f32;
    // SAFETY: Register-only ordinary E4M3 conversion, SM100a/SM120a.
    unsafe {
        asm!(
            "{{ .reg .b16 code, low, high; .reg .b32 halves;",
            "cvt.u16.u32 code, {bits};",
            "cvt.rn.f16x2.e4m3x2 halves, code;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 {value}, low; }}",
            bits = in(reg32) bits, value = out(reg32) value,
            options(nomem, nostack));
    }
    value
}

#[inline(always)]
fn decode_word(word: u32) -> [(f32, f32); 4] {
    let (x0, y0, x1, y1, x2, y2, x3, y3): (f32, f32, f32, f32, f32, f32, f32, f32);
    // SAFETY: Register-only ordinary E2M1 conversion, SM100a/SM120a.
    unsafe {
        asm!(
            "{{ .reg .b8 q0, q1, q2, q3; .reg .b32 h0, h1, h2, h3;",
            ".reg .b16 l0, u0, l1, u1, l2, u2, l3, u3;",
            "mov.b32 {{q0, q1, q2, q3}}, {word};",
            "cvt.rn.f16x2.e2m1x2 h0, q0;",
            "cvt.rn.f16x2.e2m1x2 h1, q1;",
            "cvt.rn.f16x2.e2m1x2 h2, q2;",
            "cvt.rn.f16x2.e2m1x2 h3, q3;",
            "mov.b32 {{l0, u0}}, h0; mov.b32 {{l1, u1}}, h1;",
            "mov.b32 {{l2, u2}}, h2; mov.b32 {{l3, u3}}, h3;",
            "cvt.f32.f16 {x0}, l0; cvt.f32.f16 {y0}, u0;",
            "cvt.f32.f16 {x1}, l1; cvt.f32.f16 {y1}, u1;",
            "cvt.f32.f16 {x2}, l2; cvt.f32.f16 {y2}, u2;",
            "cvt.f32.f16 {x3}, l3; cvt.f32.f16 {y3}, u3; }}",
            word = in(reg32) word,
            x0 = out(reg32) x0, y0 = out(reg32) y0,
            x1 = out(reg32) x1, y1 = out(reg32) y1,
            x2 = out(reg32) x2, y2 = out(reg32) y2,
            x3 = out(reg32) x3, y3 = out(reg32) y3,
            options(nomem, nostack));
    }
    [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]
}

#[inline(always)]
fn decode_row(codes: [u32; 2], coefficient: f32) -> Decoded {
    let lo = decode_word(codes[0]);
    let hi = decode_word(codes[1]);
    macro_rules! scaled {
        ($word:ident, $i:literal) => {
            (
                mul_rn($word[$i].0, coefficient),
                mul_rn($word[$i].1, coefficient),
            )
        };
    }
    [
        scaled!(lo, 0),
        scaled!(lo, 1),
        scaled!(lo, 2),
        scaled!(lo, 3),
        scaled!(hi, 0),
        scaled!(hi, 1),
        scaled!(hi, 2),
        scaled!(hi, 3),
    ]
}

#[inline(always)]
fn decode_phase(loads: WeightLoads, rows: [Row; 2]) -> [Decoded; 2] {
    // Keep the scale*inverse RN before code*coefficient RN, never reassociate.
    let c0 = mul_rn(decode_scale(loads.scales[0]), rows[0].inverse_divisor);
    let c1 = mul_rn(decode_scale(loads.scales[1]), rows[1].inverse_divisor);
    [
        decode_row(loads.codes[0], c0),
        decode_row(loads.codes[1], c1),
    ]
}

#[inline(always)]
fn fma_rn(weight: f32, activation: f32, acc: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only ordinary explicitly rounded fused operation.
    unsafe {
        asm!("fma.rn.f32 {r}, {w}, {x}, {a};", r = out(reg32) result,
            w = in(reg32) weight, x = in(reg32) activation, a = in(reg32) acc,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
fn accumulate_row(mut acc: [f32; 4], weights: &Decoded, pairs: &Pairs) -> [f32; 4] {
    macro_rules! pair {
        ($i:literal, $x:literal, $y:literal) => {
            acc[$x] = fma_rn(weights[$i].0, f32::from_bits(pairs[$i] << 16), acc[$x]);
            acc[$y] = fma_rn(
                weights[$i].1,
                f32::from_bits(pairs[$i] & 0xffff_0000),
                acc[$y],
            );
        };
    }
    pair!(0, 0, 1);
    pair!(1, 2, 3);
    pair!(2, 0, 1);
    pair!(3, 2, 3);
    pair!(4, 0, 1);
    pair!(5, 2, 3);
    pair!(6, 0, 1);
    pair!(7, 2, 3);
    acc
}

#[inline(always)]
fn accumulate(acc: Accumulators, weights: &[Decoded; 2], pairs: &Pairs) -> Accumulators {
    [
        accumulate_row(acc[0], &weights[0], pairs),
        accumulate_row(acc[1], &weights[1], pairs),
    ]
}

#[inline(always)]
unsafe fn phase_pair<const T: usize>(
    weights: (WeightLoads, WeightLoads),
    rows: [Row; 2],
    input: *const u16,
    offset: usize,
    first: usize,
    active: usize,
    acc: &mut Tokens<Accumulators>,
) {
    // SAFETY: first=0,2,..8, both lane-relative rows are complete.
    // Both phases' weights were issued one phase pair earlier by the caller.
    let (a, b) = weights;
    let mut loads = Tokens::splat(([0; 8], [0; 8]));
    macro_rules! load {
        ($i:literal, $field:ident) => {
            if T > $i && active > $i {
                // Guard precedes even formation of this token's input pointer.
                let p = input.wrapping_add($i * K + first * PHASE_VALUES + offset);
                // SAFETY: Active row, first phase's aligned 16 values.
                let lo = unsafe { load_pairs(p) };
                // SAFETY: Active row, next phase's aligned 16 values.
                let hi = unsafe { load_pairs(p.wrapping_add(PHASE_VALUES)) };
                loads.$field = (lo, hi);
            }
        };
    }
    load!(0, t1);
    load!(1, t2);
    load!(2, t3);
    load!(3, t4);
    load!(4, t5);
    // All packed weights/scales and active activations for BOTH phases loaded.
    // Decode each phase once, apply to every named independent chain, then retire.
    macro_rules! apply {
        ($weights:ident, $phase:tt, $i:literal, $field:ident) => {
            if T > $i && active > $i {
                acc.$field = accumulate(acc.$field, &$weights, &loads.$field.$phase);
            }
        };
    }
    let weights = decode_phase(a, rows);
    apply!(weights, 0, 0, t1);
    apply!(weights, 0, 1, t2);
    apply!(weights, 0, 2, t3);
    apply!(weights, 0, 3, t4);
    apply!(weights, 0, 4, t5);
    let weights = decode_phase(b, rows);
    apply!(weights, 1, 0, t1);
    apply!(weights, 1, 1, t2);
    apply!(weights, 1, 2, t3);
    apply!(weights, 1, 3, t4);
    apply!(weights, 1, 4, t5);
}

#[inline(always)]
fn mul_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only RN multiplication. Ordered to follow phase loads.
    unsafe {
        asm!("mul.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result, left = in(reg32) left, right = in(reg32) right,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
fn add(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only RN addition.
    unsafe {
        asm!("add.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result, left = in(reg32) left, right = in(reg32) right,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
fn total(chains: [f32; 4]) -> f32 {
    let mut sum = add(
        add(add(add(0.0, chains[0]), chains[1]), chains[2]),
        chains[3],
    );
    let mut offset = 16_u32;
    while offset > 0 {
        let partner: u32;
        // SAFETY: All 32 lanes reconverge and execute full-mask shuffles uniformly.
        unsafe {
            asm!("shfl.sync.down.b32 {partner}, {sum}, {offset}, 0x1f, 0xffffffff;",
                partner = out(reg32) partner, sum = in(reg32) sum.to_bits(),
                offset = in(reg32) offset, options(nomem, nostack));
        }
        sum = add(sum, f32::from_bits(partner));
        offset >>= 1;
    }
    sum
}

#[inline(always)]
fn silu_ninfer(value: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only current FP32 SiLU sequence, including approximate exp2.
    unsafe {
        asm!("mul.rn.f32 {temp}, {value}, 0fBFB8AA3B;",
            "ex2.approx.f32 {temp}, {temp};", "add.rn.f32 {temp}, {temp}, 0f3F800000;",
            "div.rn.f32 {result}, {value}, {temp};",
            temp = out(reg32) _, value = in(reg32) value, result = out(reg32) result,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
fn bf16_rn(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Register-only BF16 RNE conversion.
    unsafe {
        asm!("cvt.rn.bf16.f32 {bits}, {value};",
            bits = out(reg16) bits, value = in(reg32) value, options(nomem, nostack));
    }
    bits
}

#[inline(always)]
unsafe fn store(acc: Accumulators, lane: usize, channel: usize, out: *mut u16) {
    // All lanes reduce gate fully before up, as in ordinary schedule::totals.
    let gate = total(acc[0]);
    let up = total(acc[1]);
    if lane == 0 {
        let product = mul_rn(silu_ninfer(gate), up);
        // SAFETY: The guarded active token/channel owns this aligned output u16
        // exclusively. Output is live and disjoint from all immutable sources.
        unsafe { out.wrapping_add(channel).write(bf16_rn(product)) };
    }
}

#[inline(always)]
unsafe fn project<const T: usize, const PREFETCH: bool>(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    out: *mut u16,
    n: u32,
    tokens: u32,
    gate_inverse: f32,
    up_inverse: f32,
) {
    const { assert!(T >= 1 && T <= 5) };
    let (y, z): (u32, u32);
    // SAFETY: Register-only CTA coordinates, with no memory or pointer operand.
    unsafe {
        asm!("mov.u32 {y}, %ctaid.y;", "mov.u32 {z}, %ctaid.z;",
            y = out(reg32) y, z = out(reg32) z, options(pure, nomem, nostack));
    }
    if y != 0 || z != 0 || tokens == 0 || tokens as usize > T {
        return;
    }
    let (thread, block) = coordinates();
    // Compare before multiplication so extra X CTAs cannot wrap channel math.
    if block >= n / 8 {
        return;
    }
    // NVPTX64 usize widens these bounded u32 coordinates without truncation.
    let lane = (thread % 32) as usize;
    let channel = block as usize * 8 + (thread / 32) as usize;
    let code_offset = channel * (K / 2) + lane * 8;
    let scale_offset = swizzled_scale_offset(channel, lane, K);
    let rows = [
        Row {
            codes: gate_codes.wrapping_add(code_offset),
            scale: gate_scales.wrapping_add(scale_offset),
            inverse_divisor: gate_inverse,
        },
        Row {
            codes: up_codes.wrapping_add(code_offset),
            scale: up_scales.wrapping_add(scale_offset),
            inverse_divisor: up_inverse,
        },
    ];
    let mut acc = Tokens::splat([[0.0; 4]; 2]);
    // Weights for the next phase pair are issued before the current pair's
    // activation loads and decode, so two pairs of weight loads are in flight.
    // Arithmetic order and operands are unchanged.
    let mut next = if PREFETCH {
        // SAFETY: Phases 0 and 1 are complete lane-relative spans.
        unsafe { (load_weights(rows, 0), load_weights(rows, 1)) }
    } else {
        (WeightLoads::ZERO, WeightLoads::ZERO)
    };
    let mut first = 0;
    while first < PHASES {
        let current = if PREFETCH {
            next
        } else {
            // SAFETY: first+1 < PHASES, inside both live rows.
            unsafe { (load_weights(rows, first), load_weights(rows, first + 1)) }
        };
        if PREFETCH && first + 2 < PHASES {
            // SAFETY: first+3 < PHASES, inside both live rows.
            next = unsafe { (load_weights(rows, first + 2), load_weights(rows, first + 3)) };
        }
        // SAFETY: Active dense token rows and complete phase pairs.
        unsafe {
            phase_pair::<T>(
                current,
                rows,
                input,
                lane * 16,
                first,
                tokens as usize,
                &mut acc,
            )
        };
        first += 2;
    }
    macro_rules! finish {
        ($i:literal, $field:ident) => {
            if T > $i && tokens as usize > $i {
                // SAFETY: Guard precedes token pointer formation; a complete
                // warp reduces this valid channel, then lane zero alone writes.
                unsafe { store(acc.$field, lane, channel, out.wrapping_add($i * n as usize)) };
            }
        };
    }
    finish!(0, t1);
    finish!(1, t2);
    finish!(2, t3);
    finish!(3, t4);
    finish!(4, t5);
}

/// One launch's planes and scalars; token `i` reads input row `i`, writes output row `i`.
#[derive(Clone, Copy)]
struct Planes {
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    out: *mut u16,
    n: u32,
    gate_inverse: f32,
    up_inverse: f32,
}

impl Planes {
    /// Token row `first` becomes token 0; only formed after the caller's count guard.
    #[inline(always)]
    fn from_token(self, first: usize) -> Self {
        Self {
            input: self.input.wrapping_add(first * K),
            out: self.out.wrapping_add(first * self.n as usize),
            ..self
        }
    }
}

#[inline(always)]
fn launch_guard(tokens: u32, capacity: u32) -> bool {
    let (y, z): (u32, u32);
    // SAFETY: Register-only CTA coordinates, with no memory or pointer operand.
    unsafe {
        asm!("mov.u32 {y}, %ctaid.y;", "mov.u32 {z}, %ctaid.z;",
            y = out(reg32) y, z = out(reg32) z, options(pure, nomem, nostack));
    }
    y == 0 && z == 0 && tokens != 0 && tokens <= capacity
}

/// The complete ordinary per-token program of one warp for one channel and the
/// first `active` (<= T) token rows of `p`.
#[inline(always)]
unsafe fn channel_tokens<const T: usize, const PREFETCH: bool>(
    p: Planes,
    lane: usize,
    channel: usize,
    active: usize,
) {
    let code_offset = channel * (K / 2) + lane * 8;
    let scale_offset = swizzled_scale_offset(channel, lane, K);
    let rows = [
        Row {
            codes: p.gate_codes.wrapping_add(code_offset),
            scale: p.gate_scales.wrapping_add(scale_offset),
            inverse_divisor: p.gate_inverse,
        },
        Row {
            codes: p.up_codes.wrapping_add(code_offset),
            scale: p.up_scales.wrapping_add(scale_offset),
            inverse_divisor: p.up_inverse,
        },
    ];
    let mut acc = Tokens::splat([[0.0; 4]; 2]);
    // Weights for the next phase pair are issued before the current pair's
    // activation loads and decode, so two pairs of weight loads are in flight.
    // Arithmetic order and operands are unchanged.
    let mut next = if PREFETCH {
        // SAFETY: Phases 0 and 1 are complete lane-relative spans.
        unsafe { (load_weights(rows, 0), load_weights(rows, 1)) }
    } else {
        (WeightLoads::ZERO, WeightLoads::ZERO)
    };
    let mut first = 0;
    while first < PHASES {
        let current = if PREFETCH {
            next
        } else {
            // SAFETY: first+1 < PHASES, inside both live rows.
            unsafe { (load_weights(rows, first), load_weights(rows, first + 1)) }
        };
        if PREFETCH && first + 2 < PHASES {
            // SAFETY: first+3 < PHASES, inside both live rows.
            next = unsafe { (load_weights(rows, first + 2), load_weights(rows, first + 3)) };
        }
        // SAFETY: Active dense token rows and complete phase pairs.
        unsafe { phase_pair::<T>(current, rows, p.input, lane * 16, first, active, &mut acc) };
        first += 2;
    }
    macro_rules! finish {
        ($i:literal, $field:ident) => {
            if T > $i && active > $i {
                // SAFETY: Guard precedes token pointer formation; a complete
                // warp reduces this valid channel, then lane zero alone writes.
                unsafe {
                    store(
                        acc.$field,
                        lane,
                        channel,
                        p.out.wrapping_add($i * p.n as usize),
                    )
                };
            }
        };
    }
    finish!(0, t1);
    finish!(1, t2);
    finish!(2, t3);
    finish!(3, t4);
    finish!(4, t5);
}

macro_rules! entry {
    ($name:ident, $capacity:literal, $prefetch:literal) => {
        /// Inactive ordinary K5120 SwiGLU with shared phase weight decoding.
        ///
        /// # Safety
        /// Grid [n/8,1,1], block [256,1,1], zero shared bytes. Require n in
        /// 8..=32768 divisible by 8, including model n=17408, and
        /// 1<=tokens<=entry capacity<=5. Immutable dense input [tokens,5120]
        /// BF16 is 16-byte aligned. Each immutable low-nibble-first E2M1 code
        /// plane [n,2560] bytes is 8-byte aligned. Each immutable finite E4M3
        /// native M128x4 scale plane covers ceil(n/128)*128*320 bytes.
        /// Output is aligned dense BF16 [tokens,n]. All six buffer planes are
        /// pairwise disjoint and live through completion; no concurrent mutation
        /// or external output access. Inverses are positive finite FP32;
        /// operands, intermediates, and results are finite. Extra X/Y/Z CTAs
        /// exit before memory. Inactive token slots form no token pointers.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const u16,
            gate_codes: *const u8,
            gate_scales: *const u8,
            up_codes: *const u8,
            up_scales: *const u8,
            out: *mut u16,
            n: u32,
            tokens: u32,
            gate_inverse: f32,
            up_inverse: f32,
        ) {
            // SAFETY: Caller supplies the complete geometry, extent, alignment,
            // disjointness, lifetime, and finite-value contract documented above.
            unsafe {
                project::<$capacity, $prefetch>(
                    input,
                    gate_codes,
                    gate_scales,
                    up_codes,
                    up_scales,
                    out,
                    n,
                    tokens,
                    gate_inverse,
                    up_inverse,
                )
            };
        }
    };
}

entry!(nvfp4_swiglu_shared_t1, 1, false);
entry!(nvfp4_swiglu_shared_t2, 2, true);
entry!(nvfp4_swiglu_shared_t3, 3, false);
entry!(nvfp4_swiglu_shared_t4, 4, true);
entry!(nvfp4_swiglu_shared_t5, 5, true);

/// Default-off token-split form of `nvfp4_swiglu_shared_t5`: two warps share each
/// channel. The even warp runs tokens 1..=3 and the odd warp tokens 4..=5, each
/// with the unchanged `channel_tokens` program (T3 without and T2 with prefetch),
/// so every token's operations and operands equal the ordinary per-token kernel.
/// The odd warp re-reads the same weight bytes, mostly from L1.
///
/// # Safety
/// The `nvfp4_swiglu_shared_t5` contract, except the grid is [n/4,1,1] (four
/// channels of two warps per 256-thread CTA). Extra X/Y/Z CTAs exit before memory.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_shared_split_t5(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u8,
    up_codes: *const u8,
    up_scales: *const u8,
    out: *mut u16,
    n: u32,
    tokens: u32,
    gate_inverse: f32,
    up_inverse: f32,
) {
    if !launch_guard(tokens, 5) {
        return;
    }
    let (thread, block) = coordinates();
    if block >= n / 4 {
        return;
    }
    let warp = thread / 32;
    let lane = (thread % 32) as usize;
    let channel = block as usize * 4 + (warp / 2) as usize;
    let p = Planes {
        input,
        gate_codes,
        gate_scales,
        up_codes,
        up_scales,
        out,
        n,
        gate_inverse,
        up_inverse,
    };
    let tokens = tokens as usize;
    // Warp-uniform split; the caller's contract covers both token subsets.
    if warp % 2 == 0 {
        // SAFETY: Tokens 0..min(3,T) are active dense rows of a valid channel.
        unsafe { channel_tokens::<3, false>(p, lane, channel, tokens.min(3)) };
    } else if tokens > 3 {
        // SAFETY: Tokens 3..T exist (guard above) and are rebased to rows 0..T-3.
        unsafe { channel_tokens::<2, true>(p.from_token(3), lane, channel, tokens - 3) };
    }
}
