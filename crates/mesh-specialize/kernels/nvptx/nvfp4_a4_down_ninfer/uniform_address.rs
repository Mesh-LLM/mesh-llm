// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer 2c94555b, src/ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh (lane terms
// `a_row_offset`, `a_column_byte`, `b_row_offset`, `b_column_byte`, `sfa_row`, `sfb_row` formed
// once before the K loop; per K64 step all A/B fragments and scales loaded before its MMAs) for
// `Nvfp4ScheduleInstance<Nvfp4A4MmaSchedule<32,128,256,2,4,2,1>, 17408>`, `__launch_bounds__(256, 1)`.
// Modification notice: `nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408` with every shared operand
// address a per-thread base register plus a compile-time immediate, and a two-set in-tile operand
// pipeline: the operands of K64 step `k + 1` are loaded before the MMAs of step `k`, never across
// the stage barrier. Staging (`staging::issue_r128`), shared bytes, operand words, MMA, K64 order,
// wait/barrier/commit sequence and epilogue are unchanged, hence bit-identical output.
//
// Address algebra (stage `s = shared + slot * STAGE`, lane `l`, `r = l & 7`, warp token base `rb`,
// column group `wc`):
// - A codes: `s + src * 128 + (((2 * k64 + (l >> 4)) ^ r) * 16)`, `src = rb + r + ((l >> 3) & 1) * 8`.
//   The XOR is not additive in k64: `(2k + h) ^ r = 2 * (k ^ (r >> 1)) + (h ^ (r & 1))`, and
//   `k ^ q = k + q - 2 * (k & q)` carries a per-lane sign, so four per-k64 registers hold it.
// - W codes, group g: row `wc * 32 + 8g + r` keeps `row & 7 == r`, so the group adds `1024 * g`
//   after the A-style per-k64 XOR term with `h = (l >> 3) & 1`: four registers, `+ 4096 + 1024g`.
// - A scales: `s + 20480 + (rb + l / 4 + (l & 1) * 8) * 16 + 4 * k64`: one register.
// - W scales (M128x4 quartiles): `s + 20992 + 512 * k64 + 128 * g + (l / 4) * 16 + 4 * wc`: one
//   register.
use super::{TILES, TOKENS, linear_add_epilogue, position};
use crate::nvfp4_a4_prefill::{Acc, ZERO, staging};
use crate::nvfp4_linear::mma_nvfp4;
use core::arch::asm;

const STAGE: u32 = staging::r128_stage_bytes(TOKENS);
const W_CODES: u32 = staging::r128_weight_code_offset(TOKENS);
const A_SCALES: u32 = staging::r128_activation_scale_offset(TOKENS);
const W_SCALES: u32 = staging::r128_weight_scale_offset(TOKENS);
const _: () =
    assert!(STAGE == 23_040 && W_CODES == 4096 && A_SCALES == 20_480 && W_SCALES == 20_992);

/// Per-thread shared bases of every operand read, formed once before the K loop.
#[derive(Clone, Copy)]
struct Readers {
    /// A code row address per K64 (chunk XOR included), slot 0.
    a: [u32; 4],
    /// W code row address of group 0 per K64 relative to the weight-code region, slot 0.
    w: [u32; 4],
    a_scale: u32,
    w_scale: u32,
}

impl Readers {
    fn new(thread: u32, shared: u32) -> Self {
        let lane = thread & 31;
        let [rm, wc] = position(thread);
        let rb = rm - lane / 4;
        let r = lane & 7;
        let a_row = rb + r + ((lane >> 3) & 1) * 8;
        let a_half = lane >> 4;
        let w_row = wc * 32 + r;
        let w_half = (lane >> 3) & 1;
        Self {
            a: core::array::from_fn(|k| {
                shared + a_row * 128 + (((2 * k as u32 + a_half) ^ r) * 16)
            }),
            w: core::array::from_fn(|k| {
                shared + w_row * 128 + (((2 * k as u32 + w_half) ^ r) * 16)
            }),
            a_scale: shared + (rb + lane / 4 + ((lane & 1) << 3)) * 16,
            w_scale: shared + (lane / 4) * 16 + wc * 4,
        }
    }
}

/// A fragment (`ldmatrix.x4`, `activation_ldm_r128_for`'s rows) at `base + SLOT * STAGE`.
#[inline(always)]
fn a_codes<const SLOT: u32>(base: u32) -> [u32; 4] {
    let (d0, d1, d2, d3): (u32, u32, u32, u32);
    // SAFETY: `Readers` reproduces the default's aligned in-stage rows; the warp is converged
    // inside the waited stage.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{d0}, {d1}, {d2}, {d3}}}, [{base}+{off}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            base = in(reg32) base, off = const SLOT * STAGE, options(nostack));
    }
    [d0, d1, d2, d3]
}

/// W group `G` fragment (`ldmatrix.x2`, `weight_ldm_r128_for`'s rows) at
/// `base + SLOT * STAGE + W_CODES + 1024 * G`.
#[inline(always)]
fn w_codes<const SLOT: u32, const G: u32>(base: u32) -> [u32; 2] {
    let (d0, d1): (u32, u32);
    // SAFETY: As `a_codes`.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{d0}, {d1}}}, [{base}+{off}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1, base = in(reg32) base,
            off = const SLOT * STAGE + W_CODES + G * 1024, options(nostack));
    }
    [d0, d1]
}

/// A-scale word of K64 `K64` at `base + SLOT * STAGE + A_SCALES + 4 * K64`.
#[inline(always)]
fn a_scale<const SLOT: u32, const K64: u32>(base: u32) -> u32 {
    let value: u32;
    // SAFETY: Aligned word in the waited, CTA-published stage (the default's scale word).
    unsafe {
        asm!("ld.shared.b32 {value}, [{base}+{off}];", value = out(reg32) value,
            base = in(reg32) base, off = const SLOT * STAGE + A_SCALES + K64 * 4,
            options(nostack));
    }
    value
}

/// W-scale word of K64 `K64`, group `G`: `base + SLOT * STAGE + W_SCALES + 512 * K64 + 128 * G`
/// (`weight_scale_quartile_offset`).
#[inline(always)]
fn w_scale<const SLOT: u32, const K64: u32, const G: u32>(base: u32) -> u32 {
    let value: u32;
    // SAFETY: As `a_scale`.
    unsafe {
        asm!("ld.shared.b32 {value}, [{base}+{off}];", value = out(reg32) value,
            base = in(reg32) base, off = const SLOT * STAGE + W_SCALES + K64 * 512 + G * 128,
            options(nostack));
    }
    value
}

/// Every operand of one K64 step: the A fragment and its scale, and four W groups with theirs.
#[derive(Clone, Copy)]
struct Operands {
    a: [u32; 4],
    sa: u32,
    w: [[u32; 2]; 4],
    sw: [u32; 4],
}

/// Load K64 step `K64` of the stage in `SLOT`: A, then W groups 0..4 with their scales.
#[inline(always)]
fn load<const SLOT: u32, const K64: u32>(b: &Readers) -> Operands {
    let a = a_codes::<SLOT>(b.a[K64 as usize]);
    let sa = a_scale::<SLOT, K64>(b.a_scale);
    let w_base = b.w[K64 as usize];
    let w0 = w_codes::<SLOT, 0>(w_base);
    let s0 = w_scale::<SLOT, K64, 0>(b.w_scale);
    let w1 = w_codes::<SLOT, 1>(w_base);
    let s1 = w_scale::<SLOT, K64, 1>(b.w_scale);
    let w2 = w_codes::<SLOT, 2>(w_base);
    let s2 = w_scale::<SLOT, K64, 2>(b.w_scale);
    let w3 = w_codes::<SLOT, 3>(w_base);
    let s3 = w_scale::<SLOT, K64, 3>(b.w_scale);
    Operands {
        a,
        sa,
        w: [w0, w1, w2, w3],
        sw: [s0, s1, s2, s3],
    }
}

/// The step's four MMAs in group order 0..4 (`group_r128!` order).
#[inline(always)]
fn mma(o: Operands, [g0, g1, g2, g3]: [Acc; 4]) -> [Acc; 4] {
    let [a0, a1, a2, a3] = o.a;
    let group = |g: usize, acc| mma_nvfp4(a0, a1, a2, a3, o.w[g][0], o.w[g][1], o.sa, o.sw[g], acc);
    let g0 = group(0, g0);
    let g1 = group(1, g1);
    let g2 = group(2, g2);
    [g0, g1, g2, group(3, g3)]
}

/// The four K64 steps of the waited stage in `SLOT`, each step's successor loaded before its MMAs.
#[inline(always)]
fn consume<const SLOT: u32, const FOLD: bool>(acc: [Acc; 4], b: &Readers) -> [Acc; 4] {
    if FOLD {
        let acc = folded_step::<SLOT, 0>(acc, b);
        let acc = folded_step::<SLOT, 1>(acc, b);
        let acc = folded_step::<SLOT, 2>(acc, b);
        return folded_step::<SLOT, 3>(acc, b);
    }
    let step0 = load::<SLOT, 0>(b);
    let step1 = load::<SLOT, 1>(b);
    let acc = mma(step0, acc);
    let step2 = load::<SLOT, 2>(b);
    let acc = mma(step1, acc);
    let step3 = load::<SLOT, 3>(b);
    let acc = mma(step2, acc);
    mma(step3, acc)
}

/// Address-only variant: keep the static-K entry's A, then (W, MMA) group order.
#[inline(always)]
fn folded_step<const SLOT: u32, const K64: u32>(
    [g0, g1, g2, g3]: [Acc; 4],
    b: &Readers,
) -> [Acc; 4] {
    let a = a_codes::<SLOT>(b.a[K64 as usize]);
    let sa = a_scale::<SLOT, K64>(b.a_scale);
    let g0 = folded_group::<SLOT, K64, 0>(a, sa, b, g0);
    let g1 = folded_group::<SLOT, K64, 1>(a, sa, b, g1);
    let g2 = folded_group::<SLOT, K64, 2>(a, sa, b, g2);
    [g0, g1, g2, folded_group::<SLOT, K64, 3>(a, sa, b, g3)]
}

#[inline(always)]
fn folded_group<const SLOT: u32, const K64: u32, const G: u32>(
    [a0, a1, a2, a3]: [u32; 4],
    sa: u32,
    b: &Readers,
    acc: Acc,
) -> Acc {
    let [w0, w1] = w_codes::<SLOT, G>(b.w[K64 as usize]);
    let sw = w_scale::<SLOT, K64, G>(b.w_scale);
    mma_nvfp4(a0, a1, a2, a3, w0, w1, sa, sw, acc)
}

/// One tile of the default r128 loop at slot `SLOT`: wait, consume, retire readers, refill the
/// slot with `tile + 2` or commit an empty tail group.
///
/// # Safety
/// As `mainloop`; `SLOT` holds K256 tile `tile`.
#[inline(always)]
unsafe fn step<const SLOT: u32, const FOLD: bool>(
    issue: &impl Fn([u32; 3]),
    b: &Readers,
    acc: [Acc; 4],
    [tile, thread, shared]: [u32; 3],
) -> [Acc; 4] {
    staging::wait_by::<1>();
    let acc = consume::<SLOT, FOLD>(acc, b);
    staging::barrier();
    if tile + 2 < TILES {
        // All readers retired; refill only the just-consumed slot.
        issue([tile + 2, thread, shared + SLOT * STAGE]);
    } else {
        staging::commit();
    }
    acc
}

/// `super::mainloop` with precomputed operand bases and the in-tile operand pipeline: same
/// issue/commit/wait/barrier sequence and per-accumulator K64 order (`4 * tile + k64`, groups 0..4).
///
/// # Safety
/// As `super::mainloop`.
#[inline(always)]
pub(super) unsafe fn mainloop<const FOLD: bool>(
    issue: impl Fn([u32; 3]),
    [thread, shared]: [u32; 2],
) -> [Acc; 4] {
    let readers = Readers::new(thread, shared);
    let mut acc = [ZERO; 4];
    issue([0, thread, shared]);
    issue([1, thread, shared + STAGE]);
    let mut tile = 0;
    while tile < TILES {
        // SAFETY: Forwarded contract; even tiles use slot 0, odd tiles slot 1.
        unsafe {
            acc = step::<0, FOLD>(&issue, &readers, acc, [tile, thread, shared]);
            acc = step::<1, FOLD>(&issue, &readers, acc, [tile + 1, thread, shared]);
        }
        tile += 2;
    }
    staging::drain();
    acc
}

/// `nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408` with NInfer's operand addressing and in-tile
/// operand pipeline. Identical arguments, grid, block, shared window and output bits; the host
/// adds `.maxntid 256, 1, 1` and `.minnctapersm 1` (`__launch_bounds__(256, 1)`).
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408` (dynamic shared `super::SHARED_BYTES`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_ua(
    a: *const u8,
    w: *const u8,
    sa: *const u8,
    sw: *const u8,
    residual: *const u16,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = staging::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 128 != 0 || k != super::K || tile_n * 128 >= n || tile_m * TOKENS >= m {
        return;
    }
    let inputs = staging::Inputs {
        a,
        w,
        sa,
        sw,
        m,
        k: super::K,
        row: tile_m * TOKENS,
        column: tile_n * 128,
    };
    let epilogue = linear_add_epilogue::Epilogue {
        shared,
        factor: global_factor,
        residual,
        out,
        shape: [m, n],
        origin: [inputs.row, inputs.column],
    };
    let issue = |slot: [u32; 3]| {
        // SAFETY: `mainloop` calls this only for tile < TILES into slots without readers;
        // admitted full N/K tiles and the M guard bound every copy.
        unsafe { staging::issue_r128(inputs, TOKENS, slot) }
    };
    // SAFETY: The guards above and the entry contract cover every `mainloop` requirement.
    let [g0, g1, g2, g3] = unsafe { mainloop::<false>(issue, [thread, shared]) };
    let [token, wc] = position(thread);
    let column = wc * 32 + (thread & 3) * 2;
    // SAFETY: The MMA loop ended with a barrier; each group and lane owns four distinct
    // elements, and rows past m are guarded inside `stage`.
    unsafe {
        epilogue.stage([token, column], g0);
        epilogue.stage([token, column + 8], g1);
        epilogue.stage([token, column + 16], g2);
        epilogue.stage([token, column + 24], g3);
    }
    staging::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<TOKENS>(thread) };
}
