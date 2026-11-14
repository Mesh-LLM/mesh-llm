// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' FP8 A16 GEMV at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d, src/ops/linear/fp8/fp8_a16_gemv.cuh.
// Modification notice: Rust NVPTX port of Fp8A16GemvSchedule<8, 2, 8, 4, Default, 2, 2>
// with dynamic K (K % 256 == 0), guarded tail rows, explicit PTX conversion and
// reduction, and an extra FP32 pre-rounding output. The mainloop is shared with the
// residual-add epilogue in `fp8_a16_linear_add.rs`, which also uses the compile-time-K
// `mainloop_static` (rolled two-phase loop, all loads issued before the FMAs).
use core::arch::asm;

const WARP_SIZE: u32 = 32;
pub(super) const ROWS_PER_WARP: usize = 2;
const ROWS_PER_CTA: usize = 8 * ROWS_PER_WARP;
pub(super) const VALUES_PER_LANE: usize = 8;
pub(super) const VALUES_PER_PHASE: usize = WARP_SIZE as usize * VALUES_PER_LANE;
pub(super) const ACCUMULATOR_CHAINS: usize = 4;

pub(super) type Accumulators = [[f32; ACCUMULATOR_CHAINS]; ROWS_PER_WARP];

#[inline(always)]
fn coordinates() -> (u32, u32) {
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

/// One naturally aligned 8-byte E4M3 code pack (`Fp8CodePack<8>`).
#[inline(always)]
pub(super) unsafe fn load_codes(pointer: *const u8) -> [u32; 2] {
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

/// Eight BF16 activations as four BF16x2 words (`activation_pairs[0..4]`).
#[inline(always)]
pub(super) unsafe fn load_activation_pairs(pointer: *const u16) -> [u32; 4] {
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

#[inline(always)]
pub(super) unsafe fn load_scale(pointer: *const u16) -> f32 {
    let bits: u32;
    // SAFETY: The caller supplies one aligned, readable BF16 row scale.
    unsafe {
        asm!(
            "ld.global.nc.u16 {bits}, [{pointer}];",
            bits = out(reg32) bits,
            pointer = in(reg64) pointer as u64,
            options(pure, readonly, nostack),
        )
    };
    f32::from_bits(bits << 16)
}

/// `bf16x2_bits_to_float2`: low half is `.x`, high half is `.y`.
#[inline(always)]
fn bf16x2_to_f32x2(bits: u32) -> (f32, f32) {
    (
        f32::from_bits(bits << 16),
        f32::from_bits(bits & 0xffff_0000),
    )
}

/// `decode_fp8_e4m3x2`: the low byte of `bits` is `.x`, the next byte is `.y`.
/// Every finite E4M3 value is exact in FP16 and therefore in FP32.
#[inline(always)]
fn e4m3x2_to_f32x2(bits: u32) -> (f32, f32) {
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

#[inline(always)]
pub(super) fn fma_rn(left: f32, right: f32, accumulator: f32) -> f32 {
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
pub(super) fn add_rn(left: f32, right: f32) -> f32 {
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
pub(super) fn warp_reduce_sum(value: f32) -> f32 {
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

#[inline(always)]
fn accumulate_pair(chains: (f32, f32), word: u32, values: (f32, f32)) -> (f32, f32) {
    let (weight_x, weight_y) = e4m3x2_to_f32x2(word);
    (
        fma_rn(weight_x, values.0, chains.0),
        fma_rn(weight_y, values.1, chains.1),
    )
}

/// `accumulate_rows` for one row: pair `p` feeds chains `(2p) & 3` and `(2p + 1) & 3`.
/// Written with constant indices only so the chains stay in registers.
#[inline(always)]
fn accumulate_row(
    acc: [f32; ACCUMULATOR_CHAINS],
    codes: [u32; 2],
    values: &[(f32, f32); 4],
) -> [f32; ACCUMULATOR_CHAINS] {
    let (c0, c1) = accumulate_pair((acc[0], acc[1]), codes[0], values[0]);
    let (c2, c3) = accumulate_pair((acc[2], acc[3]), codes[0] >> 16, values[1]);
    let (c0, c1) = accumulate_pair((c0, c1), codes[1], values[2]);
    let (c2, c3) = accumulate_pair((c2, c3), codes[1] >> 16, values[3]);
    [c0, c1, c2, c3]
}

#[inline(always)]
pub(super) fn accumulate_rows(
    codes: [[u32; 2]; ROWS_PER_WARP],
    pairs: [u32; 4],
    acc: Accumulators,
) -> Accumulators {
    let values = [
        bf16x2_to_f32x2(pairs[0]),
        bf16x2_to_f32x2(pairs[1]),
        bf16x2_to_f32x2(pairs[2]),
        bf16x2_to_f32x2(pairs[3]),
    ];
    [
        accumulate_row(acc[0], codes[0], &values),
        accumulate_row(acc[1], codes[1], &values),
    ]
}

/// One K phase of 256 values: both row code packs, then the shared activation pairs.
#[inline(always)]
unsafe fn phase(
    sources: [*const u8; ROWS_PER_WARP],
    activations: *const u16,
    offset: usize,
    acc: Accumulators,
) -> Accumulators {
    // SAFETY: The caller keeps `offset + 8` within K for every lane-relative pointer.
    let (codes, pairs) = unsafe {
        let codes = [
            load_codes(sources[0].add(offset)),
            load_codes(sources[1].add(offset)),
        ];
        (codes, load_activation_pairs(activations.add(offset)))
    };
    accumulate_rows(codes, pairs, acc)
}

/// The two output rows one warp owns, and its lane.
pub(super) struct WarpRows {
    pub(super) lane: usize,
    pub(super) rows: [usize; ROWS_PER_WARP],
    pub(super) n: usize,
}

/// `row_begin = blockIdx.x * 16 + warp * 2`; `None` when the whole warp is past N.
#[inline(always)]
pub(super) fn warp_rows(n: u32) -> Option<WarpRows> {
    let (_, block) = coordinates();
    warp_rows_at(n, block)
}

/// `warp_rows` for an explicit block index (paired launches rebase blocks).
#[inline(always)]
pub(super) fn warp_rows_at(n: u32, block: u32) -> Option<WarpRows> {
    let (thread, _) = coordinates();
    let lane = (thread % WARP_SIZE) as usize;
    let warp = (thread / WARP_SIZE) as usize;
    let n = n as usize;
    let row_begin = block as usize * ROWS_PER_CTA + warp * ROWS_PER_WARP;
    (row_begin < n).then_some(WarpRows {
        lane,
        rows: [row_begin, row_begin + 1],
        n,
    })
}

/// Ninfer's T=1 mainloop for one warp: eight values per lane per 256-value K phase,
/// four FP32 FMA chains per row, phases unrolled by two.
///
/// # Safety
/// `k` is nonzero with `k % 256 == 0`; `input` covers `k` readable 16-byte aligned
/// BF16 values; `weight` covers `warp.n * k` readable 8-byte aligned E4M3 codes.
#[inline(always)]
pub(super) unsafe fn mainloop(
    input: *const u16,
    weight: *const u8,
    warp: &WarpRows,
    k: u32,
) -> Accumulators {
    let k = k as usize;
    // Tail rows reuse the last valid row so every load stays in bounds; stores are guarded.
    let last = warp.n - 1;
    let lane_value = warp.lane * VALUES_PER_LANE;
    // SAFETY: Clamped rows are below N, and lane offsets are below one 256-value phase.
    let (sources, activations) = unsafe {
        (
            warp.rows
                .map(|row| weight.add(row.min(last) * k + lane_value)),
            input.add(lane_value),
        )
    };
    let phases = k / VALUES_PER_PHASE;
    let mut acc: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; ROWS_PER_WARP];

    // `#pragma unroll 2` over phases.
    let mut current = 0;
    while current + 2 <= phases {
        // SAFETY: Both phases end at or below K because `current + 2 <= K / 256`.
        unsafe {
            acc = phase(sources, activations, current * VALUES_PER_PHASE, acc);
            acc = phase(sources, activations, (current + 1) * VALUES_PER_PHASE, acc);
        }
        current += 2;
    }
    if current < phases {
        // SAFETY: The final odd phase ends at K.
        acc = unsafe { phase(sources, activations, current * VALUES_PER_PHASE, acc) };
    }
    acc
}

/// `float total = 0; total += chain[0..4]` in order.
#[inline(always)]
pub(super) fn chain_total(chains: [f32; ACCUMULATOR_CHAINS]) -> f32 {
    add_rn(
        add_rn(add_rn(add_rn(0.0, chains[0]), chains[1]), chains[2]),
        chains[3],
    )
}

/// One-row A16 GEMV over row-major E4M3 weights with BF16 per-output-row scales.
///
/// Ninfer's T=1 decode schedule: eight warps per CTA, two contiguous output rows per
/// warp, eight values per lane per 256-value K phase, four FP32 FMA chains per row,
/// phases unrolled by two. Chains are summed 0..3, warp-reduced with down shuffles,
/// multiplied by the BF16 row scale, stored as FP32 (`unrounded`) and BF16 RN (`out`).
///
/// # Safety
/// Launch `grid = [ceil(n / 16), 1, 1]`, `block = [256, 1, 1]`, with nonzero `n`,
/// nonzero `k`, and `k % 256 == 0`. `input` must cover `k` readable BF16 values and
/// be 16-byte aligned. `weight` must cover `n * k` readable finite E4M3FN bytes in
/// row-major order, be 8-byte aligned, and stay unmodified during the launch.
/// `weight_scale` must cover `n` readable finite BF16 values. `out` and `unrounded`
/// must each cover `n` writable BF16 and FP32 values. All pointers must be aligned
/// for their element types, pairwise disjoint, and live until kernel completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_decode(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    k: u32,
) {
    let Some(warp) = warp_rows(n) else {
        // Warp-uniform exit: no later instruction needs this warp's lanes.
        return;
    };
    // SAFETY: The launch contract covers the mainloop's input, weight, and K bounds.
    let acc = unsafe { mainloop(input, weight, &warp, k) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane 0 of this warp exclusively owns in-range row `row`.
            unsafe {
                let scaled = mul_rn(total, load_scale(weight_scale.add(row)));
                unrounded.add(row).write(scaled);
                out.add(row).write(bf16_rn(scaled));
            }
        }
    }
}

/// Ordinary projection epilogue, shared only to lift independent token addressing.
///
/// # Safety
/// Scales and both disjoint output planes cover `warp.n` aligned elements and
/// remain live through completion; each warp exclusively owns its output rows.
#[inline(always)]
pub(super) unsafe fn store_projection(
    warp: &WarpRows,
    acc: Accumulators,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
) {
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane 0 of this warp exclusively owns in-range row `row`.
            unsafe {
                let scaled = mul_rn(total, load_scale(weight_scale.add(row)));
                unrounded.add(row).write(scaled);
                out.add(row).write(bf16_rn(scaled));
            }
        }
    }
}

/// Two shared-input FP8 decode projections in one launch (attention k+v).
///
/// # Safety
/// Each matrix meets `fp8_a16_decode`'s contract for its own `n`; the grid is
/// `[ceil(n0/16) + ceil(n1/16), 1, 1]` with 256 threads; outputs are disjoint.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn fp8_a16_decode_pair(
    input: *const u16,
    weight0: *const u8,
    scale0: *const u16,
    out0: *mut u16,
    unrounded0: *mut f32,
    n0: u32,
    weight1: *const u8,
    scale1: *const u16,
    out1: *mut u16,
    unrounded1: *mut f32,
    n1: u32,
    k: u32,
) {
    let (_, block) = coordinates();
    let split = n0.div_ceil(ROWS_PER_CTA as u32);
    let (weight, weight_scale, out, unrounded, n, local) = if block < split {
        (weight0, scale0, out0, unrounded0, n0, block)
    } else {
        (weight1, scale1, out1, unrounded1, n1, block - split)
    };
    let Some(warp) = warp_rows_at(n, local) else {
        // Warp-uniform exit: no later instruction needs this warp's lanes.
        return;
    };
    // SAFETY: The launch contract covers the selected matrix's input, weight, and K bounds.
    let acc = unsafe { mainloop(input, weight, &warp, k) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane 0 of this warp exclusively owns in-range row `row`.
            unsafe {
                let scaled = mul_rn(total, load_scale(weight_scale.add(row)));
                if !unrounded.is_null() {
                    unrounded.add(row).write(scaled);
                }
                out.add(row).write(bf16_rn(scaled));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MESH_SPECIALIZE_DECODE_CODEGEN=v2 helpers (codegen-only variants; see
// KNOWLEDGE/findings/decode-codegen-20261011.md). Every FMA, add, shuffle level
// and phase keeps the v1 order, so outputs are bit-identical. Only load
// instruction forms, load issue order, and independent-reduction interleave change.
// ---------------------------------------------------------------------------

/// Weight code pack read once per launch: `ld.global.nc.L1::no_allocate.v2.u32`.
/// Not `pure`, so LLVM keeps these loads in source order and cannot sink them to
/// their first use; a batch of loads therefore issues back to back.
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

/// Eight BF16 activations through the read-only path (`LDG.E.128.CONSTANT`). The
/// activation is written by an earlier launch and is not written by this one.
#[inline(always)]
unsafe fn load_activation_pairs_nc(pointer: *const u16) -> [u32; 4] {
    let (x, y, z, w): (u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned, readable span of eight BF16 values.
    unsafe {
        asm!(
            "ld.global.nc.v4.u32 {{{x}, {y}, {z}, {w}}}, [{pointer}];",
            x = out(reg32) x,
            y = out(reg32) y,
            z = out(reg32) z,
            w = out(reg32) w,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [x, y, z, w]
}

/// One 16-bit value loaded by lane 0 only (other lanes read zero), via a predicated
/// load so no branch is introduced. Issued eagerly (not `pure`) ahead of the mainloop
/// so the epilogue operands are already in registers when the reduction finishes.
/// Returns the zero-extended BF16 bits.
///
/// # Safety
/// `pointer` is readable and immutable for the whole launch when evaluated by lane 0.
#[inline(always)]
pub(super) unsafe fn lane0_load_nc_u16(lane: usize, pointer: *const u16) -> u32 {
    let bits: u32;
    // SAFETY: Per the function contract; non-lane-0 lanes do not touch memory.
    unsafe {
        asm!(
            "{{ .reg .pred p;",
            "setp.eq.u32 p, {lane}, 0;",
            "mov.u32 {bits}, 0;",
            "@p ld.global.nc.u16 {bits}, [{pointer}]; }}",
            lane = in(reg32) lane as u32,
            bits = out(reg32) bits,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    bits
}

/// `lane0_load_nc_u16` with a coherent load, for values this launch may also write
/// (residual that may alias the output, convolution history).
///
/// # Safety
/// `pointer` is readable when evaluated by lane 0 and no other thread writes it
/// during the launch.
#[inline(always)]
pub(super) unsafe fn lane0_load_u16(lane: usize, pointer: *const u16) -> u32 {
    let bits: u32;
    // SAFETY: Per the function contract; non-lane-0 lanes do not touch memory.
    unsafe {
        asm!(
            "{{ .reg .pred p;",
            "setp.eq.u32 p, {lane}, 0;",
            "mov.u32 {bits}, 0;",
            "@p ld.global.u16 {bits}, [{pointer}]; }}",
            lane = in(reg32) lane as u32,
            bits = out(reg32) bits,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    bits
}

/// Two independent `warp_reduce_sum`s with their shuffles interleaved per level.
/// Each value sees exactly the v1 sequence `x += shfl_down(x, 16, 8, 4, 2, 1)`.
#[inline(always)]
pub(super) fn warp_reduce_pair(first: f32, second: f32) -> (f32, f32) {
    let mut a = first;
    let mut b = second;
    let mut offset = WARP_SIZE / 2;
    while offset > 0 {
        let partner_a: u32;
        let partner_b: u32;
        // SAFETY: All 32 lanes of the warp execute every full-mask shuffle uniformly.
        unsafe {
            asm!(
                "shfl.sync.down.b32 {partner_a}, {a}, {offset}, 0x1f, 0xffffffff;",
                "shfl.sync.down.b32 {partner_b}, {b}, {offset}, 0x1f, 0xffffffff;",
                partner_a = out(reg32) partner_a,
                partner_b = out(reg32) partner_b,
                a = in(reg32) a.to_bits(),
                b = in(reg32) b.to_bits(),
                offset = in(reg32) offset,
                options(nomem, nostack),
            )
        };
        a = add_rn(a, f32::from_bits(partner_a));
        b = add_rn(b, f32::from_bits(partner_b));
        offset >>= 1;
    }
    (a, b)
}

type PhaseLoads = ([[u32; 2]; ROWS_PER_WARP], [u32; 4]);

/// All loads of one phase, in the v1 order (row 0 codes, row 1 codes, activations).
#[inline(always)]
unsafe fn phase_loads(
    sources: [*const u8; ROWS_PER_WARP],
    activations: *const u16,
    offset: usize,
) -> PhaseLoads {
    // SAFETY: The caller keeps `offset + 8` within K for every lane-relative pointer.
    unsafe {
        (
            [
                load_codes_stream(sources[0].add(offset)),
                load_codes_stream(sources[1].add(offset)),
            ],
            load_activation_pairs_nc(activations.add(offset)),
        )
    }
}

/// `mainloop` with the same phase order and arithmetic. Pointers advance by constants
/// per batch (no 64-bit multiply per phase), and each batch of four phases issues all
/// of its loads before any of its FMAs; the remainder runs in batches of two and one.
///
/// # Safety
/// Same contract as `mainloop`; `input` loads use the read-only path, so `input` is
/// not written during the launch.
#[inline(always)]
pub(super) unsafe fn mainloop_v2(
    input: *const u16,
    weight: *const u8,
    warp: &WarpRows,
    k: u32,
) -> Accumulators {
    let k = k as usize;
    let last = warp.n - 1;
    let lane_value = warp.lane * VALUES_PER_LANE;
    // SAFETY: Clamped rows are below N, and lane offsets are below one 256-value phase.
    let (mut sources, mut activations) = unsafe {
        (
            warp.rows
                .map(|row| weight.add(row.min(last) * k + lane_value)),
            input.add(lane_value),
        )
    };
    let mut remaining = k / VALUES_PER_PHASE;
    let mut acc: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; ROWS_PER_WARP];
    const PHASE: usize = VALUES_PER_PHASE;
    while remaining >= 4 {
        // SAFETY: Four whole phases remain below K.
        unsafe {
            let p0 = phase_loads(sources, activations, 0);
            let p1 = phase_loads(sources, activations, PHASE);
            let p2 = phase_loads(sources, activations, 2 * PHASE);
            let p3 = phase_loads(sources, activations, 3 * PHASE);
            acc = accumulate_rows(p0.0, p0.1, acc);
            acc = accumulate_rows(p1.0, p1.1, acc);
            acc = accumulate_rows(p2.0, p2.1, acc);
            acc = accumulate_rows(p3.0, p3.1, acc);
            sources = sources.map(|pointer| pointer.add(4 * PHASE));
            activations = activations.add(4 * PHASE);
        }
        remaining -= 4;
    }
    if remaining >= 2 {
        // SAFETY: Two whole phases remain below K.
        unsafe {
            let p0 = phase_loads(sources, activations, 0);
            let p1 = phase_loads(sources, activations, PHASE);
            acc = accumulate_rows(p0.0, p0.1, acc);
            acc = accumulate_rows(p1.0, p1.1, acc);
            sources = sources.map(|pointer| pointer.add(2 * PHASE));
            activations = activations.add(2 * PHASE);
        }
        remaining -= 2;
    }
    if remaining == 1 {
        // SAFETY: The final phase ends at K.
        unsafe {
            let p0 = phase_loads(sources, activations, 0);
            acc = accumulate_rows(p0.0, p0.1, acc);
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// MESH_SPECIALIZE_FP8_ADD_DECODE=static helpers (compile-time K, loads first). Every
// FMA, chain and phase keeps the `mainloop` order, so outputs are bit-identical when
// every row of the warp is below N. Only the load issue order, the address form and
// the loop counter change.
// ---------------------------------------------------------------------------

/// Phases per rolled `mainloop_static` iteration (`#pragma unroll 2`).
const STATIC_PHASES_PER_ITERATION: usize = 2;
/// K values one `mainloop_static` iteration consumes; every static K is a multiple.
pub(super) const STATIC_VALUES_PER_ITERATION: usize =
    STATIC_PHASES_PER_ITERATION * VALUES_PER_PHASE;

/// `load_codes` (`ld.global.nc.v2.u32`, default L1 policy) without `pure`: LLVM keeps
/// these loads in source order and cannot sink them to their first use.
#[inline(always)]
pub(super) unsafe fn load_codes_ordered(pointer: *const u8) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: The caller supplies an 8-byte aligned, readable span of immutable codes.
    unsafe {
        asm!(
            "ld.global.nc.v2.u32 {{{low}, {high}}}, [{pointer}];",
            low = out(reg32) low,
            high = out(reg32) high,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [low, high]
}

/// `load_activation_pairs` (coherent `ld.global.v4.u32`) without `pure`, for the same
/// source-order reason as `load_codes_ordered`.
#[inline(always)]
pub(super) unsafe fn load_activation_pairs_ordered(pointer: *const u16) -> [u32; 4] {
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
            options(readonly, nostack),
        )
    };
    [x, y, z, w]
}

/// `value` through a register move LLVM cannot fold. The static trip count stays a
/// runtime value for LLVM, so it keeps the loop rolled (a full static-K unroll of FP8
/// decode measured slower); ptxas still sees the `mov.u32` immediate.
#[inline(always)]
pub(super) fn opaque_u32(value: u32) -> u32 {
    let result: u32;
    // SAFETY: Register-only move.
    unsafe {
        asm!(
            "mov.u32 {result}, {value};",
            result = out(reg32) result,
            value = in(reg32) value,
            options(pure, nomem, nostack),
        )
    };
    result
}

/// `mainloop` for a compile-time `K` and a warp whose two rows are both below N, so no
/// row is clamped and row 1 starts exactly `K` codes after row 0. One code pointer and
/// one activation pointer advance by 512 values per rolled iteration (`K / 512`
/// iterations, a 32-bit counter). Each iteration issues all of its loads before its
/// first FMA: row 0 and row 1 codes of phase 0, row 0 and row 1 codes of phase 1, the
/// phase 0 activations, the phase 1 activations. It then accumulates phase 0 and phase
/// 1 with `accumulate_rows`, exactly the per-phase order of `mainloop`.
///
/// # Safety
/// Both `warp.rows` are below `warp.n` (the launch has `n % 16 == 0`); `input` covers
/// `K` readable 16-byte aligned BF16 values; `weight` covers `warp.n * K` readable
/// 8-byte aligned E4M3 codes that stay unmodified during the launch.
#[inline(always)]
pub(super) unsafe fn mainloop_static<const K: usize>(
    input: *const u16,
    weight: *const u8,
    warp: &WarpRows,
) -> Accumulators {
    const {
        assert!(K > 0 && K.is_multiple_of(STATIC_VALUES_PER_ITERATION));
        assert!(K / STATIC_VALUES_PER_ITERATION <= u32::MAX as usize);
    };
    let lane_value = warp.lane * VALUES_PER_LANE;
    // SAFETY: Row 0 is below N, and lane offsets are below one 256-value phase.
    let (mut codes, mut activations) = unsafe {
        (
            weight.add(warp.rows[0] * K + lane_value),
            input.add(lane_value),
        )
    };
    let mut remaining = opaque_u32((K / STATIC_VALUES_PER_ITERATION) as u32);
    let mut acc: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; ROWS_PER_WARP];
    const PHASE: usize = VALUES_PER_PHASE;
    loop {
        // SAFETY: At least one whole iteration (two phases) remains below K, and row 1
        // (`codes + K`) is below N, so every load stays inside its row and `input`.
        unsafe {
            let row0_phase0 = load_codes_ordered(codes);
            let row1_phase0 = load_codes_ordered(codes.add(K));
            let row0_phase1 = load_codes_ordered(codes.add(PHASE));
            let row1_phase1 = load_codes_ordered(codes.add(K + PHASE));
            let pairs0 = load_activation_pairs_ordered(activations);
            let pairs1 = load_activation_pairs_ordered(activations.add(PHASE));
            acc = accumulate_rows([row0_phase0, row1_phase0], pairs0, acc);
            acc = accumulate_rows([row0_phase1, row1_phase1], pairs1, acc);
        }
        // After the last iteration the activation pointer is up to 248 values past
        // `input + K`; it is never dereferenced, so the advance does not claim bounds.
        codes = codes.wrapping_add(STATIC_VALUES_PER_ITERATION);
        activations = activations.wrapping_add(STATIC_VALUES_PER_ITERATION);
        remaining -= 1;
        if remaining == 0 {
            break;
        }
    }
    acc
}
