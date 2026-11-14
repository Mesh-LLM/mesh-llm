// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear/nvfp4/{nvfp4_a16_gemv.cuh,nvfp4_codec.cuh}; residual
// epilogue from d44ab584: src/ops/linear/common/{epilogue.cuh,output.cuh}.
// Modification: Rust NVPTX static-K17408 down with phase weight decode shared
// across independent named token chains. Ordinary FP32 operation order retained.
//! Inactive source candidate; no registration or production selector.
//! The launch contract and pending hardware proof are in
//! KNOWLEDGE/evidence/parity4-20261025/nvfp4-down-shared.md.
use core::arch::asm;

use super::{
    fp8_a16_decode::{add_rn, lane0_load_u16, warp_reduce_pair},
    nvfp4_linear::swizzled_scale_offset,
    nvfp4_swiglu_a16::{Accumulators, Row, bf16_rn, chain_sum, coordinates, mul_rn},
};

const K: usize = 17408;
const PHASE_VALUES: usize = 512;
const PHASES: usize = K / PHASE_VALUES;
const SCALE_STEP: usize = PHASE_VALUES / 64 * 512;
const _: () = assert!(PHASES == 34 && PHASES % 2 == 0);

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
    // SAFETY: [6,10,11,13] Caller supplies eight aligned immutable device bytes.
    unsafe {
        asm!("ld.global.nc.L1::no_allocate.v2.u32 {{{lo}, {hi}}}, [{p}];",
            lo = out(reg32) lo, hi = out(reg32) hi, p = in(reg64) pointer as u64,
            options(readonly, nostack));
    }
    [lo, hi]
}

#[inline(always)]
unsafe fn load_scale(pointer: *const u8) -> u32 {
    let bits: u32;
    // SAFETY: [10,11,13] Caller supplies one immutable device scale byte.
    unsafe {
        asm!("ld.global.nc.u8 {bits}, [{p}];", bits = out(reg32) bits,
            p = in(reg64) pointer as u64, options(readonly, nostack));
    }
    bits
}

#[inline(always)]
unsafe fn load_pairs(pointer: *const u16) -> Pairs {
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: [6,10,11,13] Caller supplies sixteen BF16s, 16-byte aligned.
    unsafe {
        asm!(
            "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
            "ld.global.nc.v4.u32 {{{e}, {f}, {g}, {h}}}, [{p}+16];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c,
            d = out(reg32) d, e = out(reg32) e, f = out(reg32) f,
            g = out(reg32) g, h = out(reg32) h, p = in(reg64) pointer as u64,
            options(readonly, nostack));
    }
    [a, b, c, d, e, f, g, h]
}

#[inline(always)]
unsafe fn load_weights(rows: [Row; 2], phase: usize) -> WeightLoads {
    // SAFETY: [6,10,11,13] phase<34; lane-relative spans end within both rows.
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
    // SAFETY: [8,13] Register-only ordinary E4M3 conversion, SM100a/SM120a.
    unsafe {
        asm!(
            "{{ .reg .b16 code, low, high; .reg .b32 halves;",
            "cvt.u16.u32 code, {bits};",
            "cvt.rn.f16x2.e4m3x2 halves, code;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 {value}, low; }}",
            bits = in(reg32) bits, value = out(reg32) value,
            options(pure, nomem, nostack));
    }
    value
}

#[inline(always)]
fn decode_word(word: u32) -> [(f32, f32); 4] {
    let (x0, y0, x1, y1, x2, y2, x3, y3): (f32, f32, f32, f32, f32, f32, f32, f32);
    // SAFETY: [8,13] Register-only ordinary E2M1 conversion, SM100a/SM120a.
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
            options(pure, nomem, nostack));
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
fn decode_phase(loads: WeightLoads, inverse: f32) -> [Decoded; 2] {
    // Keep the scale*inverse RN before code*coefficient RN, never reassociate.
    let c0 = mul_rn(decode_scale(loads.scales[0]), inverse);
    let c1 = mul_rn(decode_scale(loads.scales[1]), inverse);
    [
        decode_row(loads.codes[0], c0),
        decode_row(loads.codes[1], c1),
    ]
}

#[inline(always)]
fn fma_rn(weight: f32, activation: f32, acc: f32) -> f32 {
    let result: f32;
    // SAFETY: [13] Register-only ordinary explicitly rounded fused operation.
    unsafe {
        asm!("fma.rn.f32 {r}, {w}, {x}, {a};", r = out(reg32) result,
            w = in(reg32) weight, x = in(reg32) activation, a = in(reg32) acc,
            options(pure, nomem, nostack));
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
    // SAFETY: [6,10,11,13] first=0,2,..32, both lane-relative rows are complete.
    // Both phases' weights were issued one phase pair earlier by the caller.
    let (a, b) = weights;
    let mut loads = Tokens::splat(([0; 8], [0; 8]));
    macro_rules! load {
        ($i:literal, $field:ident) => {
            if T > $i && active > $i {
                // Guard precedes even formation of this token's input pointer.
                let p = input.wrapping_add($i * K + first * PHASE_VALUES + offset);
                // SAFETY: [6,10,11,13] Active row, first phase's aligned 16 values.
                let lo = unsafe { load_pairs(p) };
                // SAFETY: [6,10,11,13] Active row, next phase's aligned 16 values.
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
    let weights = decode_phase(a, rows[0].inverse_divisor);
    apply!(weights, 0, 0, t1);
    apply!(weights, 0, 1, t2);
    apply!(weights, 0, 2, t3);
    apply!(weights, 0, 3, t4);
    apply!(weights, 0, 4, t5);
    let weights = decode_phase(b, rows[0].inverse_divisor);
    apply!(weights, 1, 0, t1);
    apply!(weights, 1, 1, t2);
    apply!(weights, 1, 2, t3);
    apply!(weights, 1, 3, t4);
    apply!(weights, 1, 4, t5);
}

#[inline(always)]
unsafe fn store(acc: Accumulators, lane: usize, row: usize, residual: *const u16, out: *mut u16) {
    // Plain (not nc) residual loads permit exact residual/output aliasing.
    // SAFETY: [1,2,6,10,13] Both channels are valid; only lane zero reads.
    let old0 = unsafe { lane0_load_u16(lane, residual.wrapping_add(row)) };
    // SAFETY: [1,2,6,10,13] Read before this channel's unique owning write.
    let old1 = unsafe { lane0_load_u16(lane, residual.wrapping_add(row + 1)) };
    let (a, b) = warp_reduce_pair(chain_sum(acc[0]), chain_sum(acc[1]));
    if lane == 0 {
        let a = bf16_rn(add_rn(a, f32::from_bits(old0 << 16)));
        let b = bf16_rn(add_rn(b, f32::from_bits(old1 << 16)));
        // SAFETY: [1,2,6,10,11] Unique token/channel owner; both old values read.
        unsafe { out.wrapping_add(row).write(a) };
        // SAFETY: [1,2,6,10,11] Constant second channel; no iterator depot.
        unsafe { out.wrapping_add(row + 1).write(b) };
    }
}

#[inline(always)]
unsafe fn project<const T: usize, const PREFETCH: bool>(
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    tokens: u32,
    inverse: f32,
) {
    const { assert!(T >= 1 && T <= 5) };
    let (y, z): (u32, u32);
    // SAFETY: [8,13] Register-only CTA coordinates, not pointer reconstruction.
    unsafe {
        asm!("mov.u32 {y}, %ctaid.y;", "mov.u32 {z}, %ctaid.z;",
            y = out(reg32) y, z = out(reg32) z, options(pure, nomem, nostack));
    }
    if y != 0 || z != 0 || tokens == 0 || tokens as usize > T {
        return;
    }
    // Compare CTA index BEFORE multiplying it: very large extra CTAs cannot wrap.
    let (thread, block) = coordinates();
    if block >= n / 16 {
        return;
    }
    // All integer casts below widen bounded u32 values to NVPTX64 usize.
    let lane = (thread % 32) as usize;
    let row = block as usize * 16 + (thread / 32) as usize * 2;
    let rows = [
        Row {
            codes: codes.wrapping_add(row * (K / 2) + lane * 8),
            scale: scales.wrapping_add(swizzled_scale_offset(row, lane, K)),
            inverse_divisor: inverse,
        },
        Row {
            codes: codes.wrapping_add((row + 1) * (K / 2) + lane * 8),
            scale: scales.wrapping_add(swizzled_scale_offset(row + 1, lane, K)),
            inverse_divisor: inverse,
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
            // SAFETY: [6,10,11,13] first+3 < PHASES, inside both live rows.
            next = unsafe { (load_weights(rows, first + 2), load_weights(rows, first + 3)) };
        }
        // SAFETY: [6,10,11,13] Active dense token rows and complete phase pairs.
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
                // SAFETY: [1,2,3,6,10,11,13] Guarded token pointers; full warp
                // participates uniformly in the two ordinary channel reductions.
                unsafe {
                    store(
                        acc.$field,
                        lane,
                        row,
                        residual.wrapping_add($i * n as usize),
                        out.wrapping_add($i * n as usize),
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

/// One launch's planes and scalars; token `i` reads input row `i` and residual/out row `i`.
#[derive(Clone, Copy)]
struct Planes {
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    inverse: f32,
}

impl Planes {
    /// Token row `first` becomes token 0; only formed after the caller's count guard.
    #[inline(always)]
    fn from_token(self, first: usize) -> Self {
        let rows = first * self.n as usize;
        Self {
            input: self.input.wrapping_add(first * K),
            residual: self.residual.wrapping_add(rows),
            out: self.out.wrapping_add(rows),
            ..self
        }
    }
}

#[inline(always)]
fn launch_guard(tokens: u32, capacity: u32) -> bool {
    let (y, z): (u32, u32);
    // SAFETY: [8,13] Register-only CTA coordinates, not pointer reconstruction.
    unsafe {
        asm!("mov.u32 {y}, %ctaid.y;", "mov.u32 {z}, %ctaid.z;",
            y = out(reg32) y, z = out(reg32) z, options(pure, nomem, nostack));
    }
    y == 0 && z == 0 && tokens != 0 && tokens <= capacity
}

/// The complete ordinary per-token program of one warp for channels `row` and
/// `row + 1` and the first `active` (<= T) token rows of `p`.
#[inline(always)]
unsafe fn pair_tokens<const T: usize, const PREFETCH: bool>(
    p: Planes,
    lane: usize,
    row: usize,
    active: usize,
) {
    let rows = [
        Row {
            codes: p.codes.wrapping_add(row * (K / 2) + lane * 8),
            scale: p.scales.wrapping_add(swizzled_scale_offset(row, lane, K)),
            inverse_divisor: p.inverse,
        },
        Row {
            codes: p.codes.wrapping_add((row + 1) * (K / 2) + lane * 8),
            scale: p
                .scales
                .wrapping_add(swizzled_scale_offset(row + 1, lane, K)),
            inverse_divisor: p.inverse,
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
            // SAFETY: [6,10,11,13] first+3 < PHASES, inside both live rows.
            next = unsafe { (load_weights(rows, first + 2), load_weights(rows, first + 3)) };
        }
        // SAFETY: [6,10,11,13] Active dense token rows and complete phase pairs.
        unsafe { phase_pair::<T>(current, rows, p.input, lane * 16, first, active, &mut acc) };
        first += 2;
    }
    macro_rules! finish {
        ($i:literal, $field:ident) => {
            if T > $i && active > $i {
                // SAFETY: [1,2,3,6,10,11,13] Guarded token pointers; full warp
                // participates uniformly in the two ordinary channel reductions.
                unsafe {
                    store(
                        acc.$field,
                        lane,
                        row,
                        p.residual.wrapping_add($i * p.n as usize),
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
        /// Inactive exact ordinary-down projection sharing phase weight decode.
        ///
        /// # Safety
        /// Grid [n/16,1,1], block [256,1,1], zero shared bytes. K=17408;
        /// n in 16..=32768 divisible by 16 (including n=5120).
        /// 1<=tokens<=entry capacity<=5. Dense immutable BF16 input [tokens,K]
        /// is 16-byte aligned; low-nibble-first E2M1 codes [n,K/2] are immutable
        /// and 8-byte aligned. Immutable finite E4M3 native M128x4 scales cover
        /// ceil(n/128)*128*1088 bytes. Residual/out are aligned dense BF16
        /// [tokens,n]. Out may equal residual EXACTLY; otherwise every plane is
        /// disjoint. Partial overlap and input/output alias are forbidden.
        /// All buffers remain live through completion; no concurrent mutation.
        /// Inverse is positive finite; operands/intermediates/results finite.
        /// Extra X/Y/Z CTAs exit without memory access. Inactive token slots
        /// form no input/residual/output pointer. No allocation or panic path.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const u16,
            codes: *const u8,
            scales: *const u8,
            residual: *const u16,
            out: *mut u16,
            n: u32,
            tokens: u32,
            inverse_divisor: f32,
        ) {
            // SAFETY: [1..14] Caller upholds the complete launch contract above;
            // taxonomy disposition and instruction inventory are in the evidence.
            unsafe {
                project::<$capacity, $prefetch>(
                    input,
                    codes,
                    scales,
                    residual,
                    out,
                    n,
                    tokens,
                    inverse_divisor,
                )
            };
        }
    };
}

entry!(nvfp4_down_shared_t1, 1, false);
entry!(nvfp4_down_shared_t2, 2, true);
entry!(nvfp4_down_shared_t3, 3, false);
entry!(nvfp4_down_shared_t4, 4, false);
entry!(nvfp4_down_shared_t5, 5, true);

/// Default-off token-split form of `nvfp4_down_shared_t5`: two warps share each
/// channel pair. The even warp runs tokens 1..=3 (T3 program, no prefetch) and the
/// odd warp tokens 4..=5 (T2 program, prefetch), both the unchanged `pair_tokens`,
/// so each token's operations, operands and residual read-before-write are the
/// ordinary per-token ones. The odd warp re-reads the same weights, mostly from L1.
///
/// # Safety
/// The `nvfp4_down_shared_t5` contract (including exact residual/out alias), except
/// the grid is [n/8,1,1] (four channel pairs of two warps per 256-thread CTA).
/// Each token/channel element still has exactly one reading and writing lane.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_down_shared_split_t5(
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    tokens: u32,
    inverse_divisor: f32,
) {
    if !launch_guard(tokens, 5) {
        return;
    }
    let (thread, block) = coordinates();
    if block >= n / 8 {
        return;
    }
    let warp = thread / 32;
    let lane = (thread % 32) as usize;
    let row = block as usize * 8 + (warp / 2) as usize * 2;
    let p = Planes {
        input,
        codes,
        scales,
        residual,
        out,
        n,
        inverse: inverse_divisor,
    };
    let tokens = tokens as usize;
    // Warp-uniform split over disjoint token subsets of the same channel pair.
    if warp % 2 == 0 {
        // SAFETY: Tokens 0..min(3,T) are active rows of a valid channel pair.
        unsafe { pair_tokens::<3, false>(p, lane, row, tokens.min(3)) };
    } else if tokens > 3 {
        // SAFETY: Tokens 3..T exist (guard above) and are rebased to rows 0..T-3.
        unsafe { pair_tokens::<2, true>(p.from_token(3), lane, row, tokens - 3) };
    }
}
