// SPDX-License-Identifier: Apache-2.0
// Independent Rust expression of NInfer d44ab584 FP8 linear_swiglu matrix T<=8:
// sliced-K <8,4,1>, eight gate channels paired with eight up channels per CTA.
// Keeps projections in FP32 through SiLU/product. Arithmetic class: CHANGED.
use super::{
    common::{self, Warp},
    ptx,
};
use core::arch::asm;

#[inline(always)]
fn shared() -> u32 {
    let base: u32;
    // SAFETY: One 8192-byte aligned CTA-local staging union per entry invocation.
    unsafe {
        asm!("{{ .shared .align 16 .b8 verify_fp8_swiglu_tile[8192];",
        "mov.u32 {b}, verify_fp8_swiglu_tile; }}", b=out(reg32) base, options(nostack));
    }
    base
}

struct Tile {
    warp: Warp,
    input: *const u16,
    weights: [*const u8; 2],
    scales: [*const u16; 2],
    row0: u32,
}

#[inline(always)]
unsafe fn stage(t: &Tile, group: u32) {
    let w = &t.warp;
    for item in 0..4 {
        let row = w.warp * 4 + item;
        let source = u64::from(t.row0 + (row & 7)) * 5120 + u64::from(group * 256);
        if w.lane < 16 {
            // SAFETY: One aligned 16-byte pack in this row's current K256 group.
            unsafe {
                ptx::copy_cg(
                    w.shared + row * 256 + (w.lane ^ (row & 7)) * 16,
                    if row < 8 { t.weights[0] } else { t.weights[1] },
                    source + u64::from(w.lane * 16),
                );
            }
        }
    }
    // SAFETY: K=5120, group<20, every live token row is aligned and complete.
    unsafe {
        common::stage_activation(
            w,
            t.input,
            5120,
            w.shared + 4096 + w.warp * 1024,
            group * 256,
        );
    }
    ptx::commit();
}

#[inline(always)]
fn consume(t: &Tile, mut acc: [f32; 4]) -> [f32; 4] {
    let w = &t.warp;
    let gid = w.lane >> 2;
    let lid = w.lane & 3;
    let operand = |row: u32, col: u32| {
        let byte = w.warp * 64 + col;
        ptx::widen_pair(ptx::code_pair(
            w.shared + row * 256 + ((byte / 16) ^ (row & 7)) * 16 + (byte & 15),
        ))
    };
    for step in 0..4 {
        let col = step * 16 + lid * 2;
        acc = ptx::mma(
            [
                operand(gid, col),
                operand(gid + 8, col),
                operand(gid, col + 8),
                operand(gid + 8, col + 8),
            ],
            common::b_operand(w, w.shared + 4096 + w.warp * 1024, step),
            acc,
        );
    }
    acc
}

/// FP8 gate/up plus FP32 NInfer SiLU/product, BF16 output.
///
/// # Safety
/// SM120a, grid channels/8, block 128, zero dynamic shared memory; K=5120,
/// channels positive and divisible by 8; 2<=tokens<=5. Input spans tokens*5120
/// BF16, each weight spans channels*5120 finite E4M3 bytes, each scale channels
/// BF16 values. Input/weights 16-byte aligned. Output spans tokens*channels BF16.
/// All pointers disjoint and live through completion. Inputs/results finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_verify_swiglu_w4s1(
    input: *const u16,
    gate: *const u8,
    gate_scale: *const u16,
    up: *const u8,
    up_scale: *const u16,
    out: *mut u16,
    channels: u32,
    tokens: u32,
) {
    crate::grid_dependency::wait();
    let (thread, block) = ptx::coordinates();
    let t = Tile {
        warp: Warp::new(thread, shared(), tokens),
        input,
        weights: [gate, up],
        scales: [gate_scale, up_scale],
        row0: block * 8,
    };
    let mut acc = [0.0; 4];
    for group in 0..20 {
        // SAFETY: Every group is a complete K256 tile within K=5120.
        unsafe {
            stage(&t, group);
        }
        ptx::wait_all();
        ptx::barrier();
        acc = consume(&t, acc);
        ptx::barrier();
    }
    let Some(sum) = common::reduce::<4>(&t.warp, acc) else {
        return;
    };
    let row = t.row0 + (t.warp.lane >> 2);
    // SAFETY: The paired gate/up rows are in range and naturally aligned.
    let factors = unsafe {
        [
            f32::from_bits(u32::from(*t.scales[0].add(row as usize)) << 16),
            f32::from_bits(u32::from(*t.scales[1].add(row as usize)) << 16),
        ]
    };
    for (token, g, u) in [
        (2 * (t.warp.lane & 3), sum[0], sum[2]),
        (2 * (t.warp.lane & 3) + 1, sum[1], sum[3]),
    ] {
        if token < tokens {
            let value = ptx::mul(
                crate::silu::silu_ninfer(ptx::mul(g, factors[0])),
                ptx::mul(u, factors[1]),
            );
            // SAFETY: This warp-zero lane exclusively owns the in-range coordinate.
            unsafe {
                ptx::store_bf16(out, u64::from(token * channels + row) * 2, value);
            }
        }
    }
    crate::grid_dependency::launch_dependents();
}
