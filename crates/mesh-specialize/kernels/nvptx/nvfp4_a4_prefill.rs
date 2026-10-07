// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear/nvfp4/{nvfp4_a4_mma.cuh,nvfp4_a4_tma.cuh,nvfp4_schedule.cuh}.
// Modification notice: Rust NVPTX 256x128x128, three-stage port. Cooperative
// cp.async replaces tensor maps and warp specialization; row-major global scales
// replace M128/tiled scales. Preserve the runtime quantizer and raw FP32 output.
// Constant-index accumulator expansion deliberately avoids runtime array indexing.
use super::nvfp4_linear::{mma_nvfp4, store_scaled_output};
use core::arch::asm;
#[path = "nvfp4_a4_prefill/staging.rs"]
pub(crate) mod staging;

pub(crate) type Acc = (f32, f32, f32, f32);
pub(crate) const ZERO: Acc = (0.0, 0.0, 0.0, 0.0);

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

#[derive(Clone, Copy)]
pub(crate) struct Fragment {
    codes: [u32; 4],
    scale: u32,
}

#[inline(always)]
pub(crate) fn activation(base: u32, [row, lane, half]: [u32; 3]) -> Fragment {
    let byte = half * 32 + (lane & 3) * 4;
    let scale = match lane & 3 {
        0 => word(base + 24576 + row * 8 + half * 4),
        1 => word(base + 24576 + (row + 8) * 8 + half * 4),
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

#[inline(always)]
pub(crate) fn accumulate(a: Fragment, [address, column, lane, half]: [u32; 4], acc: Acc) -> Acc {
    let byte = half * 32 + (lane & 3) * 4;
    let scale = if lane & 3 == 0 {
        word(address + 26624 + column * 8 + half * 4)
    } else { 0 };
    mma_nvfp4(a.codes[0], a.codes[1], a.codes[2], a.codes[3],
        word(code_address(address + 16384, column, byte)),
        word(code_address(address + 16384, column, byte + 16)), a.scale, scale, acc)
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
        $acc[$r][$c] = accumulate($a, [$base, $col + $c * 8, $lane, $half], $acc[$r][$c]);
    };
}
macro_rules! row {
    ($acc:ident, $base:ident, $rm:ident, $cn:ident, $lane:ident, $half:ident, $r:literal) => {
        let a = activation($base, [$rm + $r * 16, $lane, $half]);
        columns!(update, $acc, a, $base, $cn, $lane, $half, $r);
    };
}
macro_rules! write {
    ($acc:ident, $output:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: Each literal tile and lane owns four distinct guarded outputs.
        unsafe { store($output, [$rm + $r * 16, $cn + $c * 8], $acc[$r][$c]) };
    };
}

/// Cooperative-load adaptation of NInfer's 256x128x128 three-stage A4 GEMM.
///
/// # Safety
/// SM120a. Grid `[N/128, ceil(M/256), 1]`, block `[256,1,1]`, dynamic shared
/// 82,944 bytes with the function's dynamic shared limit raised before launch.
/// M in 9..=2048; (N,K) is (17408,5120) or (5120,17408). A/W contain M*K/2
/// and N*K/2 bytes of low-first E2M1 codes; SA/SW contain M*K/16 and N*K/16
/// row-major unsigned finite E4M3 bytes. Codes are 16-byte aligned, scales
/// 8-byte aligned. Outputs cover M*N u16/f32 items. All allocations are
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
    let lane = thread & 31;
    let warp = thread / 32;
    let rm = (warp / 2) * 64 + lane / 4;
    let cn = (warp % 2) * 64 + lane / 4;
    let mut acc = [[ZERO; 8]; 4];
    // SAFETY: Admitted K contains at least three K128 tiles; slots have no readers.
    unsafe {
        staging::issue(inputs, [0, thread, shared]);
        staging::issue(inputs, [1, thread, shared + staging::STAGE_BYTES]);
        staging::issue(inputs, [2, thread, shared + 2 * staging::STAGE_BYTES]);
    }
    for tile in 0..k / 128 {
        staging::wait();
        let base = shared + (tile % 3) * staging::STAGE_BYTES;
        for half in 0..2 {
            row!(acc, base, rm, cn, lane, half, 0);
            row!(acc, base, rm, cn, lane, half, 1);
            row!(acc, base, rm, cn, lane, half, 2);
            row!(acc, base, rm, cn, lane, half, 3);
        }
        staging::barrier();
        if tile + 3 < k / 128 {
            // SAFETY: All readers retired; refill only the just-consumed slot.
            unsafe { staging::issue(inputs, [tile + 3, thread, base]) };
        } else {
            // Keep three groups in flight, including empty tail groups, so wait2
            // always completes the oldest real stage, even during pipeline drain.
            staging::commit();
        }
    }
    staging::drain();
    let output = Output { bf16: out, raw, shape: [m, n], factor: global_factor };
    let rm = inputs.row + rm;
    let cn = inputs.column + (warp % 2) * 64 + (lane & 3) * 2;
    columns!(write, acc, output, rm, cn, 0);
    columns!(write, acc, output, rm, cn, 1);
    columns!(write, acc, output, rm, cn, 2);
    columns!(write, acc, output, rm, cn, 3);
}
