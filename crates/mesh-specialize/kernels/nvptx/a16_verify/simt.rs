// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' FP8 A16 CUDA-core small-token mainloop at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d: src/ops/linear/fp8/fp8_a16_simt.cuh
// (`fp8_a16_simt_kernel`, unpaired `LinearIdentityEpilogue` finish),
// src/ops/linear/fp8/fp8_schedule.cuh (`Fp8A16SimtSchedule`),
// src/ops/linear/fp8/fp8_a16_gemv.cuh (`load_fp8_codes<Default>`, `decode_fp8_e4m3x2`),
// src/ops/common/warp.cuh (`warp_reduce_sum`), and the exact-token instances chosen by
// src/ops/gdn_input_proj/fp8/fp8_gdn_input_matrix.cu:17-28,
// src/ops/attn_input_proj/fp8/fp8_attn_input_small_t.cu:21-37,
// src/ops/linear_swiglu/fp8/fp8_linear_swiglu_a16.cu:23-37 and
// src/ops/linear_add/fp8/fp8_linear_add_a16.cu:20-29.
// Modification notice: Rust NVPTX port with runtime N and K, a single row-major matrix
// per launch (no joined parent, no paired SwiGLU rows, no fused residual add, no GDN conv
// output), token-major `[token][n]` BF16 output plus an FP32 pre-rounding plane, explicit
// PTX conversion and arithmetic, and one exactly sized static shared tile per
// shared-phase entry. Accumulators are fixed-size arrays indexed only by unrolled
// constant-trip loops.
//
// Schedule (every instance): 8 warps, one accumulator chain, phase unroll 1, rows
// contiguous, exact token count `T` (one token tile). For each 32 * V-value K phase a lane
// loads V E4M3 codes per owned row and V BF16 activations per token, then for each value
// pair, for each token, for each row: `acc = fma(w.x, a.x, acc); acc = fma(w.y, a.y, acc)`.
// The finish adds the chain to 0, reduces the warp with down shuffles 16..1, multiplies by
// the BF16 row scale and stores token-major.
use core::arch::asm;

use super::ptx;
use crate::fp8_a16_decode::{add_rn, fma_rn, warp_reduce_sum};

/// `Fp8A16SimtSchedule::kWarpsPerCta` of every small-T instance.
const WARPS: u32 = 8;
const LANES: u32 = 32;
const THREADS: u32 = WARPS * LANES;
/// Accumulator rows held per thread; every schedule has `ROWS <= MAX_ROWS`.
const MAX_ROWS: usize = 2;

/// Compile-time `Fp8A16SimtSchedule` parameters that vary between the ported instances.
trait Schedule {
    /// `kRowsPerWarp`.
    const ROWS: usize;
    const ROWS_U32: u32;
    /// `kValuesPerLane`: 8 or 16.
    const VALUES: u32;
    /// `kValuesPerLane / 2`.
    const PAIRS: usize;
    /// `Fp8SimtActivationAccess::SharedPhase` (otherwise `TokenPacked`).
    const SHARED: bool;
}

macro_rules! schedule {
    ($name:ident, $rows:literal, $values:literal, $pairs:literal, $shared:literal) => {
        struct $name;
        impl Schedule for $name {
            const ROWS: usize = $rows;
            const ROWS_U32: u32 = $rows;
            const VALUES: u32 = $values;
            const PAIRS: usize = $pairs;
            const SHARED: bool = $shared;
        }
    };
}

// `Fp8A16SimtSchedule<8, 2, 16, T, 1, SharedPhase, ...>`: GDN input T=2..4, attention
// input T=3..4, FP8 SwiGLU T=2..3.
schedule!(R2V16Shared, 2, 16, 8, true);
// `<8, 2, 16, T, 1, TokenPacked, ...>`: attention input T=2.
schedule!(R2V16Packed, 2, 16, 8, false);
// `<8, 2, 8, T, 1, TokenPacked, ...>`: FP8 SwiGLU T=4.
schedule!(R2V8Packed, 2, 8, 4, false);
// `<8, 1, 16, T, 1, TokenPacked, ...>`: linear-add (K=6144 / K=17408) T=2..4.
schedule!(R1V16Packed, 1, 16, 8, false);

/// One CTA-local static shared allocation per shared-phase entry:
/// `Fp8SimtSharedStorage::activation[kBlockTokens * 32 * 16]` BF16.
macro_rules! shared_tile {
    ($name:ident, $symbol:literal, $bytes:literal) => {
        #[inline(always)]
        fn $name() -> u32 {
            let base: u32;
            // SAFETY: One aligned CTA-local allocation of the stated size; each entry
            // calls its function exactly once.
            unsafe {
                asm!(
                    concat!("{{ .shared .align 16 .b8 ", $symbol, "[", $bytes, "];"),
                    concat!("mov.u32 {base}, ", $symbol, "; }}"),
                    base = out(reg32) base,
                    options(nostack),
                )
            };
            base
        }
    };
}

shared_tile!(t2_tile, "a16_verify_simt_t2_tile", "2048");
shared_tile!(t3_tile, "a16_verify_simt_t3_tile", "3072");
shared_tile!(t4_tile, "a16_verify_simt_t4_tile", "4096");

/// `load_ldg<uint4>`: sixteen read-only bytes at a generic global address.
#[inline(always)]
unsafe fn load_nc4(address: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned readable span that stays unmodified.
    unsafe {
        asm!(
            "{{ .reg .b64 global; cvta.to.global.u64 global, {address};",
            "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [global]; }}",
            address = in(reg64) address,
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            options(pure, readonly, nostack),
        )
    };
    [a, b, c, d]
}

/// `load_ldg<uint2>`: eight read-only bytes at a generic global address.
#[inline(always)]
unsafe fn load_nc2(address: u64) -> [u32; 2] {
    let (a, b): (u32, u32);
    // SAFETY: The caller supplies an 8-byte aligned readable span that stays unmodified.
    unsafe {
        asm!(
            "{{ .reg .b64 global; cvta.to.global.u64 global, {address};",
            "ld.global.nc.v2.u32 {{{a}, {b}}}, [global]; }}",
            address = in(reg64) address,
            a = out(reg32) a,
            b = out(reg32) b,
            options(pure, readonly, nostack),
        )
    };
    [a, b]
}

/// `load_vec<uint4>` from global memory (shared-phase staging source).
#[inline(always)]
unsafe fn load_global4(address: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned readable span.
    unsafe {
        asm!(
            "{{ .reg .b64 global; cvta.to.global.u64 global, {address};",
            "ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [global]; }}",
            address = in(reg64) address,
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            options(readonly, nostack),
        )
    };
    [a, b, c, d]
}

#[inline(always)]
fn store_shared4(address: u32, [a, b, c, d]: [u32; 4]) {
    // SAFETY: A 16-byte aligned slot inside this CTA's activation tile.
    unsafe {
        asm!(
            "st.shared.v4.u32 [{address}], {{{a}, {b}, {c}, {d}}};",
            address = in(reg32) address,
            a = in(reg32) a,
            b = in(reg32) b,
            c = in(reg32) c,
            d = in(reg32) d,
            options(nostack),
        )
    };
}

#[inline(always)]
fn load_shared4(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: A 16-byte aligned slot staged before the preceding CTA barrier.
    unsafe {
        asm!(
            "ld.shared.v4.u32 {{{a}, {b}, {c}, {d}}}, [{address}];",
            address = in(reg32) address,
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            options(readonly, nostack),
        )
    };
    [a, b, c, d]
}

/// `decode_fp8_e4m3x2`: the low byte of `bits` is `.x`, the next byte is `.y`. Every
/// finite E4M3 value is exact in FP16 and therefore in FP32.
#[inline(always)]
fn e4m3x2(bits: u32) -> (f32, f32) {
    let x: f32;
    let y: f32;
    // SAFETY: Register-only conversions; SM89+ provides the FP8x2 to FP16x2 form.
    unsafe {
        asm!(
            "{{ .reg .b16 codes, low, high; .reg .b32 halves;",
            "cvt.u16.u32 codes, {bits};",
            "cvt.rn.f16x2.e4m3x2 halves, codes;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 {x}, low;",
            "cvt.f32.f16 {y}, high; }}",
            bits = in(reg32) bits,
            x = out(reg32) x,
            y = out(reg32) y,
            options(pure, nomem, nostack),
        )
    };
    (x, y)
}

/// `bf16x2_bits_to_float2`: low half is `.x`, high half is `.y`.
#[inline(always)]
fn bf16x2(bits: u32) -> (f32, f32) {
    (
        f32::from_bits(bits << 16),
        f32::from_bits(bits & 0xffff_0000),
    )
}

#[inline(always)]
fn join([a, b, c, d]: [u32; 4], [e, f, g, h]: [u32; 4]) -> [u32; 8] {
    [a, b, c, d, e, f, g, h]
}

/// `Fp8CodePack<V>` for one row; words past `V / 4` are zero and unused.
#[inline(always)]
unsafe fn load_codes<S: Schedule>(address: u64) -> [u32; 4] {
    // SAFETY: Forwarded: `V` readable, `V`-byte aligned codes.
    unsafe {
        if S::VALUES == 16 {
            load_nc4(address)
        } else {
            let [a, b] = load_nc2(address);
            [a, b, 0, 0]
        }
    }
}

/// `Fp8ActivationPack<V>` words for one token; words past `V / 2` are zero and unused.
#[inline(always)]
unsafe fn load_global_activation<S: Schedule>(address: u64) -> [u32; 8] {
    // SAFETY: Forwarded: `V` readable, 16-byte aligned BF16 values.
    unsafe {
        let low = load_nc4(address);
        let high = if S::VALUES == 16 {
            load_nc4(address + 16)
        } else {
            [0; 4]
        };
        join(low, high)
    }
}

#[inline(always)]
fn load_shared_activation<S: Schedule>(address: u32) -> [u32; 8] {
    let low = load_shared4(address);
    let high = if S::VALUES == 16 {
        load_shared4(address + 16)
    } else {
        [0; 4]
    };
    join(low, high)
}

struct Operands {
    input: u64,
    weight: u64,
    scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    k: u32,
}

struct Cta {
    thread: u32,
    lane: u32,
    /// `row_block * kStoredRowsPerCta + warp * kRowsPerWarp`.
    row_begin: u32,
    /// Shared activation tile (shared-phase schedules only).
    tile: u32,
}

/// Shared-phase staging: `kBlockTokens * 32 * V / 8` 16-byte packs strided over the CTA.
///
/// # Safety
/// `tokens * k` input values are readable and the phase lies inside K.
#[inline(always)]
unsafe fn stage<S: Schedule>(o: &Operands, c: &Cta, tokens: u32, phase_begin: u64) {
    let packs_per_token = LANES * S::VALUES / 8;
    let packs = tokens * packs_per_token;
    let mut task = c.thread;
    while task < packs {
        let token = task / packs_per_token;
        let pack = task - token * packs_per_token;
        let element = u64::from(token) * u64::from(o.k) + phase_begin + u64::from(pack) * 8;
        // SAFETY: Forwarded range contract; packs are 16-byte aligned.
        let words = unsafe { load_global4(o.input + element * 2) };
        store_shared4(c.tile + task * 16, words);
        task += THREADS;
    }
}

/// Pair loop of one phase: per pair, decode every row's weights, then for each token and
/// row two FMAs into the single chain.
#[inline(always)]
fn accumulate<S: Schedule, const T: usize>(
    acc: &mut [[f32; T]; MAX_ROWS],
    codes: &[[u32; 4]; MAX_ROWS],
    activation: &[[u32; 8]; T],
) {
    // Pairs are stepped with constant indices so the accumulators stay in registers;
    // a runtime pair loop over this body exceeds LLVM's unroll budget and spills.
    pair_step::<S, T, 0>(acc, codes, activation);
    pair_step::<S, T, 1>(acc, codes, activation);
    pair_step::<S, T, 2>(acc, codes, activation);
    pair_step::<S, T, 3>(acc, codes, activation);
    pair_step::<S, T, 4>(acc, codes, activation);
    pair_step::<S, T, 5>(acc, codes, activation);
    pair_step::<S, T, 6>(acc, codes, activation);
    pair_step::<S, T, 7>(acc, codes, activation);
}

#[inline(always)]
fn pair_step<S: Schedule, const T: usize, const PAIR: usize>(
    acc: &mut [[f32; T]; MAX_ROWS],
    codes: &[[u32; 4]; MAX_ROWS],
    activation: &[[u32; 8]; T],
) {
    if PAIR >= S::PAIRS {
        return;
    }
    let weights = codes.map(|row| {
        let word = row[PAIR >> 1];
        e4m3x2(if PAIR & 1 == 0 { word } else { word >> 16 })
    });
    token_step::<S, T, PAIR, 0>(acc, &weights, activation);
    token_step::<S, T, PAIR, 1>(acc, &weights, activation);
    token_step::<S, T, PAIR, 2>(acc, &weights, activation);
    token_step::<S, T, PAIR, 3>(acc, &weights, activation);
}

#[inline(always)]
fn token_step<S: Schedule, const T: usize, const PAIR: usize, const TOKEN: usize>(
    acc: &mut [[f32; T]; MAX_ROWS],
    weights: &[(f32, f32); MAX_ROWS],
    activation: &[[u32; 8]; T],
) {
    if TOKEN >= T {
        return;
    }
    let (x, y) = bf16x2(activation[TOKEN][PAIR]);
    acc[0][TOKEN] = fma_rn(weights[0].0, x, acc[0][TOKEN]);
    acc[0][TOKEN] = fma_rn(weights[0].1, y, acc[0][TOKEN]);
    if S::ROWS > 1 {
        acc[1][TOKEN] = fma_rn(weights[1].0, x, acc[1][TOKEN]);
        acc[1][TOKEN] = fma_rn(weights[1].1, y, acc[1][TOKEN]);
    }
}

/// # Safety
/// The entry contract.
#[inline(always)]
unsafe fn mainloop<S: Schedule, const T: usize>(
    o: &Operands,
    c: &Cta,
    tokens: u32,
) -> [[f32; T]; MAX_ROWS] {
    let phase_values = LANES * S::VALUES;
    let phases = o.k / phase_values;
    let k = u64::from(o.k);
    let mut acc = [[0.0_f32; T]; MAX_ROWS];
    let mut phase = 0;
    while phase < phases {
        let phase_begin = u64::from(phase * phase_values);
        if S::SHARED {
            // SAFETY: phase < K / (32 * V).
            unsafe { stage::<S>(o, c, tokens, phase_begin) };
        }
        let value_begin = phase_begin + u64::from(c.lane * S::VALUES);
        let mut codes = [[0_u32; 4]; MAX_ROWS];
        for (offset, slot) in (0_u64..2).zip(codes.iter_mut()) {
            if offset < u64::from(S::ROWS_U32) {
                let row = u64::from(c.row_begin) + offset;
                // SAFETY: row < N and this lane's V codes end at or below K.
                *slot = unsafe { load_codes::<S>(o.weight + row * k + value_begin) };
            }
        }
        let mut activation = [[0_u32; 8]; T];
        if S::SHARED {
            ptx::barrier();
            for (token, slot) in (0_u32..).zip(activation.iter_mut()) {
                let element = token * phase_values + c.lane * S::VALUES;
                *slot = load_shared_activation::<S>(c.tile + element * 2);
            }
        } else {
            for (token, slot) in (0_u64..).zip(activation.iter_mut()) {
                // SAFETY: token < T == tokens and this lane's values end at or below K.
                *slot =
                    unsafe { load_global_activation::<S>(o.input + (token * k + value_begin) * 2) };
            }
        }
        accumulate::<S, T>(&mut acc, &codes, &activation);
        if S::SHARED {
            // Every reader finished before the next phase overwrites the tile.
            ptx::barrier();
        }
        phase += 1;
    }
    acc
}

/// Unpaired finish: `total = 0 + chain`, warp reduction, `total * scale`, token-major
/// BF16 and FP32 stores by lane zero.
///
/// # Safety
/// The entry contract.
#[inline(always)]
unsafe fn finish<S: Schedule, const T: usize>(o: &Operands, c: &Cta, acc: &[[f32; T]; MAX_ROWS]) {
    // Constant row and token indices keep `acc` in registers (see `accumulate`).
    // SAFETY: Forward the entry contract.
    unsafe {
        finish_row::<S, T, 0>(o, c, acc);
        if S::ROWS > 1 {
            finish_row::<S, T, 1>(o, c, acc);
        }
    }
}

/// # Safety
/// The entry contract.
#[inline(always)]
unsafe fn finish_row<S: Schedule, const T: usize, const ROW: usize>(
    o: &Operands,
    c: &Cta,
    acc: &[[f32; T]; MAX_ROWS],
) {
    let row = c.row_begin + u32::from(ROW == 1);
    // SAFETY: row < N; one aligned BF16 scale per output row.
    let scale = f32::from_bits(unsafe { ptx::scale_bits(o.scale, u64::from(row) * 2) } << 16);
    // SAFETY: Forward the entry contract.
    unsafe {
        finish_token::<T, ROW, 0>(o, c, acc, (row, scale));
        finish_token::<T, ROW, 1>(o, c, acc, (row, scale));
        finish_token::<T, ROW, 2>(o, c, acc, (row, scale));
        finish_token::<T, ROW, 3>(o, c, acc, (row, scale));
    }
}

/// # Safety
/// The entry contract.
#[inline(always)]
unsafe fn finish_token<const T: usize, const ROW: usize, const TOKEN: usize>(
    o: &Operands,
    c: &Cta,
    acc: &[[f32; T]; MAX_ROWS],
    (row, scale): (u32, f32),
) {
    if TOKEN >= T {
        return;
    }
    let total = warp_reduce_sum(add_rn(0.0, acc[ROW][TOKEN]));
    if c.lane == 0 {
        let token = u64::from(u8::try_from(TOKEN).unwrap_or(0));
        let index = token * u64::from(o.n) + u64::from(row);
        let value = ptx::mul(total, scale);
        // SAFETY: Lane zero of the owning warp exclusively writes this element.
        unsafe {
            ptx::store_bf16(o.out, index * 2, value);
            ptx::store_f32(o.unrounded, index * 4, value);
        }
    }
}

/// # Safety
/// The entry contract; `tile` is the entry's shared tile (shared-phase only).
#[inline(always)]
unsafe fn run<S: Schedule, const T: usize>(o: &Operands, tokens: u32, tile: u32) {
    // Exact-token instance: a mismatched launch writes nothing. CTA-uniform, before any
    // barrier.
    if usize::try_from(tokens) != Ok(T) {
        return;
    }
    let (thread, block) = ptx::coordinates();
    let warp = thread / LANES;
    let cta = Cta {
        thread,
        lane: thread % LANES,
        row_begin: (block * WARPS + warp) * S::ROWS_U32,
        tile,
    };
    // SAFETY: Forward the entry contract.
    unsafe {
        let acc = mainloop::<S, T>(o, &cta, tokens);
        finish::<S, T>(o, &cta, &acc);
    }
}

macro_rules! entry {
    ($(#[$doc:meta])* $name:ident, $schedule:ty, $tokens:literal, $tile:expr) => {
        $(#[$doc])*
        ///
        /// For token rows `t < tokens`: `out[t * n + r] = bf16_rn(dot(input[t], W[r]) *
        /// scale[r])`, with the same FP32 product in `unrounded`.
        ///
        /// # Safety
        /// Launch `grid = [n / (8 * rows_per_warp), 1, 1]`, `block = [256, 1, 1]`, zero
        /// dynamic shared bytes, on an SM89+ device, with `tokens` equal to this entry's
        /// token count, `n % (8 * rows_per_warp) == 0` and `k % (32 * values_per_lane) ==
        /// 0`. `input` covers `tokens * k` readable BF16 values and is 16-byte aligned.
        /// `weight` covers `n * k` readable finite E4M3FN codes and is 16-byte aligned.
        /// `weight_scale` covers `n` readable BF16 values. `out` and `unrounded` cover
        /// `tokens * n` writable BF16 and FP32 values. Outputs are disjoint from every input
        /// and each other, inputs stay unmodified, and all allocations live until completion.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const u16,
            weight: *const u8,
            weight_scale: *const u16,
            out: *mut u16,
            unrounded: *mut f32,
            n: u32,
            k: u32,
            tokens: u32,
        ) {
            let operands = Operands {
                input: input as u64,
                weight: weight as u64,
                scale: weight_scale,
                out,
                unrounded,
                n,
                k,
            };
            crate::grid_dependency::wait();
            // SAFETY: Forward the entry contract.
            unsafe { run::<$schedule, $tokens>(&operands, tokens, $tile) };
            crate::grid_dependency::launch_dependents();
        }
    };
}

entry!(
    /// `Fp8A16SimtSchedule<8, 2, 16, 2, 1, SharedPhase>`, exact T=2 (rows per warp 2,
    /// 16 values per lane, 2,048 static shared bytes).
    fp8_a16_simt_r2v16s_t2, R2V16Shared, 2, t2_tile()
);
entry!(
    /// `Fp8A16SimtSchedule<8, 2, 16, 3, 1, SharedPhase>`, exact T=3 (3,072 shared bytes).
    fp8_a16_simt_r2v16s_t3, R2V16Shared, 3, t3_tile()
);
entry!(
    /// `Fp8A16SimtSchedule<8, 2, 16, 4, 1, SharedPhase>`, exact T=4 (4,096 shared bytes).
    fp8_a16_simt_r2v16s_t4, R2V16Shared, 4, t4_tile()
);
entry!(
    /// `Fp8A16SimtSchedule<8, 2, 16, 2, 1, TokenPacked>`, exact T=2 (attention input).
    fp8_a16_simt_r2v16p_t2, R2V16Packed, 2, 0
);
entry!(
    /// `Fp8A16SimtSchedule<8, 2, 8, 4, 1, TokenPacked>`, exact T=4 (FP8 SwiGLU input,
    /// 8 values per lane: `k % 256 == 0`).
    fp8_a16_simt_r2v8p_t4, R2V8Packed, 4, 0
);
entry!(
    /// `Fp8A16SimtSchedule<8, 1, 16, 2, 1, TokenPacked>`, exact T=2 (linear-add shapes;
    /// rows per warp 1, grid `n / 8`).
    fp8_a16_simt_r1v16p_t2, R1V16Packed, 2, 0
);
entry!(
    /// `Fp8A16SimtSchedule<8, 1, 16, 3, 1, TokenPacked>`, exact T=3.
    fp8_a16_simt_r1v16p_t3, R1V16Packed, 3, 0
);
entry!(
    /// `Fp8A16SimtSchedule<8, 1, 16, 4, 1, TokenPacked>`, exact T=4.
    fp8_a16_simt_r1v16p_t4, R1V16Packed, 4, 0
);
