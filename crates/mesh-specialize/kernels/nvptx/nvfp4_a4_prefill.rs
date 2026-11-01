// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear/nvfp4/{nvfp4_a4_mma.cuh,nvfp4_a4_tma.cuh,nvfp4_schedule.cuh}.
// Modification notice: Rust NVPTX 256x128x128, three-stage port, plus a 128-token
// (T128R128, 128x128x128) variant that shares one mainloop generic over the token
// tile. Cooperative cp.async replaces tensor maps and warp specialization; row-major
// activation scales replace M128/tiled scales, while weight scales are read in
// NInfer's native M128x4 swizzled layout. Preserve the runtime quantizer and raw FP32
// output. Constant-index accumulator expansion deliberately avoids runtime array indexing.
use super::nvfp4_linear::{mma_nvfp4, store_scaled_output};
use crate::nvfp4_a4_swiglu_tma::ptx::{ldmatrix_x2, ldmatrix_x4};
use core::arch::asm;
#[path = "nvfp4_a4_prefill/staging.rs"]
pub(crate) mod staging;

pub(crate) type Acc = (f32, f32, f32, f32);
pub(crate) const ZERO: Acc = (0.0, 0.0, 0.0, 0.0);

/// Dynamic shared bytes of the 128-token variant: three 18,432-byte stages.
pub const SHARED_BYTES_T128: u32 = 3 * staging::stage_bytes(128);
const _: () = assert!(SHARED_BYTES_T128 == 55_296 && SHARED_BYTES_T128 <= 99 * 1024);

#[inline(always)]
fn word(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Aligned word in the waited, CTA-published current stage.
    unsafe {
        asm!("ld.shared.b32 {value}, [{address}];",
            value = out(reg32) value, address = in(reg32) address, options(nostack));
    }
    value
}

/// XOR each row's four 16-byte segments, as in NInfer's cp.async MMA schedule.
#[inline(always)]
pub(crate) fn code_address(base: u32, row: u32, byte: u32) -> u32 {
    base + row * 64 + (((byte / 16) ^ (row & 3)) * 16) + byte % 16
}

/// `code_address` for code rows staged with `(row >> 1) & 3` (SwiGLU `issue_by::<_, true>`):
/// the eight consecutive rows of one `ldmatrix` matrix land in distinct bank slots.
#[inline(always)]
pub(crate) fn code_address_sw64(base: u32, row: u32, byte: u32) -> u32 {
    base + row * 64 + (((byte / 16) ^ ((row >> 1) & 3)) * 16) + byte % 16
}

/// Lane-only part of an r128 `ldmatrix` address. r128 stages hold 128-byte code rows with 16-byte
/// chunk `c` of row `r` at chunk `c ^ (r & 7)` (NInfer `nvfp4_a4_swizzled_byte`, nvfp4_a4_mma.cuh), so
/// the eight rows of one `ldmatrix` matrix land in eight distinct bank slots. For source row
/// `r0 + (lane & 7) + extra` with `r0 % 8 == 0` and `extra % 8 == 0`, `r & 7 == lane & 7`, and chunk
/// `chunk` of that row is at `base + r0 * 128 + r128_lane_term(lane, extra, chunk)`.
#[inline(always)]
fn r128_lane_term(lane: u32, extra: u32, chunk: u32) -> u32 {
    ((lane & 7) + extra) * 128 + ((chunk ^ (lane & 7)) * 16)
}

#[derive(Clone, Copy)]
pub(crate) struct Fragment {
    codes: [u32; 4],
    scale: u32,
}

/// Load one warp-row activation fragment from a stage of a `TOKENS`-row tile.
#[inline(always)]
pub(crate) fn activation_for<const TOKENS: u32>(base: u32, [row, lane, half]: [u32; 3]) -> Fragment {
    let byte = half * 32 + (lane & 3) * 4;
    let scales = base + staging::activation_scale_offset(TOKENS);
    let scale = match lane & 3 {
        0 => word(scales + row * 8 + half * 4),
        1 => word(scales + (row + 8) * 8 + half * 4),
        _ => 0,
    };
    Fragment {
        codes: [word(code_address(base, row, byte)),
            word(code_address(base, row + 8, byte)),
            word(code_address(base, row, byte + 16)),
            word(code_address(base, row + 8, byte + 16))],
        scale,
    }
}

/// Block-scaled MMA of one activation fragment against one 8-column weight group.
#[inline(always)]
pub(crate) fn accumulate_for<const TOKENS: u32>(
    a: Fragment, [address, column, lane, half]: [u32; 4], acc: Acc,
) -> Acc {
    let byte = half * 32 + (lane & 3) * 4;
    let weights = address + staging::weight_code_offset(TOKENS);
    let scale = if lane & 3 == 0 {
        word(address + staging::weight_scale_offset(TOKENS) + column * 8 + half * 4)
    } else { 0 };
    mma_nvfp4(a.codes[0], a.codes[1], a.codes[2], a.codes[3],
        word(code_address(weights, column, byte)),
        word(code_address(weights, column, byte + 16)), a.scale, scale, acc)
}

/// `activation_for` through one `ldmatrix.x4`. `row_base` is the fragment's first tile
/// row without the `lane / 4` term (a multiple of 8). Matrix `i = lane >> 3` supplies
/// rows `row_base + (lane & 7) + 8 * (i & 1)` at byte `half * 32 + 16 * (i >> 1)`, so
/// lane `l` receives word `l & 3` of row `row_base + l / 4` (+8) at those bytes:
/// exactly `codes[i]` of `activation_for` for `row = row_base + lane / 4`, read from the
/// 64B-swizzled staging (`code_address_sw64`); every chunk stays contiguous and aligned.
/// Both scale words are loaded by every lane (in-tile addresses) and selected without
/// a branch; lanes 2 and 3 pass 0 as in `activation_for`. Call with the warp converged.
#[inline(always)]
pub(crate) fn activation_ldm_for<const TOKENS: u32>(
    base: u32, [row_base, lane, half]: [u32; 3],
) -> Fragment {
    let matrix = lane >> 3;
    let source = row_base + (lane & 7) + ((matrix & 1) << 3);
    let codes = ldmatrix_x4(code_address_sw64(base, source, half * 32 + (matrix >> 1) * 16));
    // One unconditional scale word per lane, NInfer's `sfa_row = ((lane & 1) << 3) | (lane >> 2)`
    // (nvfp4_a4_mma.cuh): quad 0 gets row `lane / 4`, quad 1 row `lane / 4 + 8`, as before;
    // the block-scaled MMA reads no scale from quads 2 and 3, so their value is unused.
    let row = row_base + lane / 4 + ((lane & 1) << 3);
    let scale = word(base + staging::activation_scale_offset(TOKENS) + row * 8 + half * 4);
    Fragment { codes, scale }
}

/// Weight words and block scale of one 8-row W group for K64 `half`.
#[derive(Clone, Copy)]
pub(crate) struct WeightFragment {
    codes: [u32; 2],
    scale: u32,
}

/// `accumulate_for`'s weight operands through one `ldmatrix.x2`: matrix
/// `i = (lane >> 3) & 1` holds rows `column_base + (lane & 7)` at byte
/// `half * 32 + 16 * i`, so lane `l` receives the two words `accumulate_for` reads for
/// `column = column_base + l / 4`. Lanes 16..32 pass valid ignored addresses. The scale
/// word is loaded by every lane and kept only on lanes with `lane & 3 == 0`, as in
/// `accumulate_for`. Call with the warp converged.
#[inline(always)]
pub(crate) fn weight_ldm_for<const TOKENS: u32>(
    address: u32, args: [u32; 3],
) -> WeightFragment {
    weight_ldm_layout_for::<TOKENS, false>(address, args)
}

/// `weight_ldm_for` with the scale word read from the layout staged for this tile: row-major
/// (`QUARTILES == false`) or NInfer's M128x4 quartile order (`staging::issue_sw64_tiles`).
#[inline(always)]
pub(crate) fn weight_ldm_layout_for<const TOKENS: u32, const QUARTILES: bool>(
    address: u32, [column_base, lane, half]: [u32; 3],
) -> WeightFragment {
    let weights = address + staging::weight_code_offset(TOKENS);
    let matrix = (lane >> 3) & 1;
    let codes = ldmatrix_x2(code_address_sw64(weights, column_base + (lane & 7),
        half * 32 + matrix * 16));
    // Unconditional load (NInfer `sfb_row = lane >> 2`); only quad 0's value is read by the MMA.
    let column = column_base + lane / 4;
    let slot = if QUARTILES {
        staging::weight_scale_quartile_offset(column, half)
    } else {
        column * 8 + half * 4
    };
    let scale = word(address + staging::weight_scale_offset(TOKENS) + slot);
    WeightFragment { codes, scale }
}

/// `activation_ldm_for` for an r128 stage and K64 index `k64` (0..4): NInfer's `a_row_offset`,
/// `a_column_byte` and `sfa_row` lane mapping; same words as the K128 forms for the same K64 block.
#[inline(always)]
pub(crate) fn activation_ldm_r128_for<const TOKENS: u32>(
    base: u32, [row_base, lane, k64]: [u32; 3],
) -> Fragment {
    let matrix = lane >> 3;
    // Row `row_base + (lane & 7) + 8 * (matrix & 1)`, chunk `2 * k64 + (matrix >> 1)`, written as stage
    // base + warp row offset + a lane-only term (`row_base % 8 == 0`) so the lane term is shared
    // across fragments and the offsets fold into `ldmatrix` immediates, as in NInfer.
    let codes = ldmatrix_x4(base + row_base * 128 + r128_lane_term(lane, (matrix & 1) << 3, k64 * 2 + (matrix >> 1)));
    let scale_row = row_base + lane / 4 + ((lane & 1) << 3);
    let scale = word(base + staging::r128_activation_scale_offset(TOKENS) + scale_row * 16 + k64 * 4);
    Fragment { codes, scale }
}

/// `weight_ldm_layout_for::<_, true>` for an r128 stage and K64 index `k64` (0..4): NInfer's
/// `b_row_offset`, `b_column_byte` and `sfb_row` lane mapping.
#[inline(always)]
pub(crate) fn weight_ldm_r128_for<const TOKENS: u32>(
    address: u32, args: [u32; 3],
) -> WeightFragment {
    weight_ldm_r128_layout_for::<TOKENS, true>(address, args)
}

/// `weight_ldm_r128_for` with the scale word read from the staged layout: NInfer's M128x4
/// quartile order (`QUARTILES`, contiguous rows) or row-major `[row][k64]` words (paired
/// gate/up rows, NInfer's non-contiguous `RowPolicy` branch).
#[inline(always)]
pub(crate) fn weight_ldm_r128_layout_for<const TOKENS: u32, const QUARTILES: bool>(
    address: u32, [column_base, lane, k64]: [u32; 3],
) -> WeightFragment {
    let weights = address + staging::r128_weight_code_offset(TOKENS);
    let matrix = (lane >> 3) & 1;
    // As `activation_ldm_r128_for`: `column_base % 8 == 0`.
    let codes = ldmatrix_x2(weights + column_base * 128 + r128_lane_term(lane, 0, k64 * 2 + matrix));
    let column = column_base + lane / 4;
    let slot = if QUARTILES {
        staging::weight_scale_quartile_offset(column, k64)
    } else {
        column * 16 + k64 * 4
    };
    let scale = word(address + staging::r128_weight_scale_offset(TOKENS) + slot);
    WeightFragment { codes, scale }
}

/// The block-scaled MMA `accumulate_for` issues, with both operands already loaded.
#[inline(always)]
pub(crate) fn accumulate_loaded_for(a: Fragment, w: WeightFragment, acc: Acc) -> Acc {
    mma_nvfp4(a.codes[0], a.codes[1], a.codes[2], a.codes[3], w.codes[0], w.codes[1],
        a.scale, w.scale, acc)
}

/// CTA-local token row of this lane's first fragment row (four warps along tokens).
#[inline(always)]
pub(crate) fn token_row<const TOKENS: u32>(thread: u32) -> u32 {
    ((thread / 32) / 2) * (TOKENS / 4) + (thread & 31) / 4
}

#[derive(Clone, Copy)]
struct Output {
    bf16: *mut u16,
    raw: *mut f32,
    shape: [u32; 2],
    factor: f32,
}

#[inline(always)]
unsafe fn store(output: Output, coordinates: [u32; 2], acc: Acc) {
    let [row, column] = coordinates;
    let [m, n] = output.shape;
    // SAFETY: The entry contract supplies disjoint full outputs; the reused
    // helper guards M tails and preserves mul.rn.f32 and BF16 nearest-even.
    unsafe {
        store_scaled_output(output.bf16, output.raw, row as usize, column as usize,
            m as usize, n as usize, acc.0, output.factor);
        store_scaled_output(output.bf16, output.raw, row as usize, (column + 1) as usize,
            m as usize, n as usize, acc.1, output.factor);
        store_scaled_output(output.bf16, output.raw, (row + 8) as usize, column as usize,
            m as usize, n as usize, acc.2, output.factor);
        store_scaled_output(output.bf16, output.raw, (row + 8) as usize, (column + 1) as usize,
            m as usize, n as usize, acc.3, output.factor);
    }
}

// Each expansion names literal indices, so LLVM need not materialize a local
// accumulator array. JIT register/spill qualification remains the parent's gate.
macro_rules! columns {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
        $action!($($args),*, 4);
        $action!($($args),*, 5);
        $action!($($args),*, 6);
        $action!($($args),*, 7);
    };
}
macro_rules! update {
    ($acc:ident, $a:ident, $base:ident, $col:ident, $lane:ident, $half:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate_for::<TOKENS>($a, [$base, $col + $c * 8, $lane, $half], $acc[$r][$c]);
    };
}
macro_rules! row {
    ($acc:ident, $base:ident, $rm:ident, $cn:ident, $lane:ident, $half:ident, $r:literal) => {
        let a = activation_for::<TOKENS>($base, [$rm + $r * 16, $lane, $half]);
        columns!(update, $acc, a, $base, $cn, $lane, $half, $r);
    };
}
macro_rules! write {
    ($acc:ident, $output:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: Each literal tile and lane owns four distinct guarded outputs.
        unsafe { store($output, [$rm + $r * 16, $cn + $c * 8], $acc[$r][$c]) };
    };
}

/// Three-stage K128 mainloop of a `TOKENS` x 128 CTA tile: four warps along tokens
/// times two along columns, each owning `TOKENS / 4` tokens x 64 columns as `ROWS`
/// (= `TOKENS / 64`) fragment rows. Per-element K order is tile, half, independent of
/// `TOKENS`. Ends after `staging::drain`; returns this thread's accumulators.
///
/// # Safety
/// Every thread of the 256-thread CTA calls this uniformly; K is a multiple of 256
/// and at least 384; `shared` is a dynamic window of three `stage_bytes(TOKENS)`
/// stages; `inputs` satisfies the staging contract with `inputs.row` tile-aligned.
#[inline(always)]
pub(crate) unsafe fn mainloop<const TOKENS: u32, const ROWS: usize>(
    inputs: staging::Inputs, thread: u32, shared: u32,
) -> [[Acc; 8]; ROWS] {
    const { assert!(ROWS as u32 * 64 == TOKENS) };
    let stage = staging::stage_bytes(TOKENS);
    let lane = thread & 31;
    let rm = token_row::<TOKENS>(thread);
    let cn = ((thread / 32) % 2) * 64 + lane / 4;
    let mut acc = [[ZERO; 8]; ROWS];
    // SAFETY: Admitted K contains at least three K128 tiles; slots have no readers.
    unsafe {
        staging::issue(inputs, TOKENS, [0, thread, shared]);
        staging::issue(inputs, TOKENS, [1, thread, shared + stage]);
        staging::issue(inputs, TOKENS, [2, thread, shared + 2 * stage]);
    }
    for tile in 0..inputs.k / 128 {
        staging::wait();
        let base = shared + (tile % 3) * stage;
        for half in 0..2 {
            row!(acc, base, rm, cn, lane, half, 0);
            row!(acc, base, rm, cn, lane, half, 1);
            if ROWS > 2 {
                row!(acc, base, rm, cn, lane, half, 2);
                row!(acc, base, rm, cn, lane, half, 3);
            }
        }
        staging::barrier();
        if tile + 3 < inputs.k / 128 {
            // SAFETY: All readers retired; refill only the just-consumed slot.
            unsafe { staging::issue(inputs, TOKENS, [tile + 3, thread, base]) };
        } else {
            // Keep three groups in flight, including empty tail groups, so wait2
            // always completes the oldest real stage, even during pipeline drain.
            staging::commit();
        }
    }
    staging::drain();
    acc
}

/// Mainloop plus the guarded scaled-output epilogue for one CTA tile.
///
/// # Safety
/// The entry contracts of `nvfp4_a4_prefill` and `nvfp4_a4_prefill_t128` hold.
#[inline(always)]
unsafe fn run<const TOKENS: u32, const ROWS: usize>(
    inputs: staging::Inputs, output: Output, [thread, shared]: [u32; 2],
) {
    // SAFETY: Forward the entry's uniform-call, K and shared-window contracts.
    let acc = unsafe { mainloop::<TOKENS, ROWS>(inputs, thread, shared) };
    let rm = inputs.row + token_row::<TOKENS>(thread);
    let cn = inputs.column + ((thread / 32) % 2) * 64 + ((thread & 31) & 3) * 2;
    columns!(write, acc, output, rm, cn, 0);
    columns!(write, acc, output, rm, cn, 1);
    if ROWS > 2 {
        columns!(write, acc, output, rm, cn, 2);
        columns!(write, acc, output, rm, cn, 3);
    }
}

/// Cooperative-load adaptation of NInfer's 256x128x128 three-stage A4 GEMM.
///
/// # Safety
/// SM120a. Grid `[N/128, ceil(M/256), 1]`, block `[256,1,1]`, dynamic shared
/// 82,944 bytes with the function's dynamic shared limit raised before launch.
/// M in 9..=2048; (N,K) is (17408,5120) or (5120,17408). A/W contain M*K/2
/// and N*K/2 bytes of low-first E2M1 codes; SA/SW contain M*K/16 and N*K/16
/// unsigned finite E4M3 bytes (SA row-major, SW NInfer's M128x4 swizzle, N a
/// multiple of 128). Codes are 16-byte aligned, scales 8-byte aligned. Outputs cover M*N u16/f32 items. All allocations are
/// aligned, disjoint, and live until completion. Factor is positive finite.
/// Numeric casts below widen u32 to NVPTX usize under these bounded extents.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_prefill(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    out: *mut u16, raw: *mut f32, m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = staging::coordinates();
    let inputs = staging::Inputs { a, w, sa, sw, m, k,
        row: tile_m * 256, column: tile_n * 128 };
    let output = Output { bf16: out, raw, shape: [m, n], factor: global_factor };
    // SAFETY: The contract above covers every `run` requirement.
    unsafe { run::<256, 4>(inputs, output, [thread, shared]) };
}

/// 128-token-tile form of `nvfp4_a4_prefill` (NInfer T128R128): identical arguments,
/// arithmetic and per-element results; only the CTA/warp partition differs (four warps
/// along tokens x two along columns, each 32 tokens x 64 columns).
///
/// # Safety
/// SM120a. Grid `[n/128, ceil(m/128), 1]`, block `[256,1,1]`, dynamic shared
/// 55,296 bytes (`SHARED_BYTES_T128`) with the function's dynamic shared limit raised
/// before launch. Returns without work (CTA-uniform) when `m == 0`, `n % 128 != 0`,
/// `k % 256 != 0` or `k < 384`. Otherwise operand layouts, alignments, disjointness
/// and numeric-cast bounds are those of `nvfp4_a4_prefill`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_prefill_t128(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    out: *mut u16, raw: *mut f32, m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = staging::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 384
        || tile_n * 128 >= n || tile_m * 128 >= m {
        return;
    }
    let inputs = staging::Inputs { a, w, sa, sw, m, k,
        row: tile_m * 128, column: tile_n * 128 };
    let output = Output { bf16: out, raw, shape: [m, n], factor: global_factor };
    // SAFETY: The contract above covers every `run` requirement.
    unsafe { run::<128, 2>(inputs, output, [thread, shared]) };
}
