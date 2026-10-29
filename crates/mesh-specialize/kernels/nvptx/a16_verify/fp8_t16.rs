// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at 2c94555b8a74c3feff25df8a50b767c22961e559:
// src/ops/linear/kernels/fp8/fp8_a16_sliced_k_mma.cuh and
// src/ops/linear_attention/gated_delta_net/input_conv/fp8/projection_a16.cu.
// Modification notice: independent Rust NVPTX port of launch_sliced16, with separate
// matrix ranges, runtime live tokens 1..=16, BF16 RNE output and a raw FP32 plane.
use super::{
    common::{self, Planes, Warp},
    ptx,
};
use core::arch::{asm, global_asm};

const K: u32 = 5120;
const W: u32 = 4;
const STAGES: u32 = 7;
const CODE_BYTES: u32 = 16 * 256;
const ACTIVATION_BYTES: u32 = 16 * 64 * 2;
global_asm!(".extern .shared .align 16 .b8 gdn_fp8_t16_shared[];");

#[inline(always)]
fn shared_base() -> u32 {
    let base;
    // SAFETY: The host supplies the 86016-byte dynamic shared window.
    unsafe {
        asm!("mov.u32 {base}, gdn_fp8_t16_shared;", base=out(reg32) base, options(nomem, nostack))
    };
    base
}

struct Tile {
    warp: Warp,
    input: *const u16,
    weight: *const u8,
    row0: u32,
}

#[inline(always)]
fn activation_slot(t: &Tile, stage: u32) -> u32 {
    t.warp.shared + STAGES * CODE_BYTES + (stage * W + t.warp.warp) * ACTIVATION_BYTES
}

#[inline(always)]
unsafe fn stage_group(t: &Tile, stage: u32, group: u32) {
    let w = &t.warp;
    let group_k0 = group * 256;
    for item in 0..4 {
        let row = w.warp * 4 + item;
        if w.lane < 16 {
            let dest = w.shared + stage * CODE_BYTES + row * 256 + (w.lane ^ (row & 7)) * 16;
            let source = u64::from(t.row0 + row) * u64::from(K) + u64::from(group_k0 + w.lane * 16);
            // SAFETY: Whole 16-row CTAs, K=5120; each group covers 256 aligned bytes.
            unsafe { ptx::copy_cg(dest, t.weight, source) };
        }
    }
    for pass in 0..4 {
        let item = w.lane + pass * 32;
        let token = item / 8;
        let k8 = item % 8;
        let live = token < w.live;
        let source_token = if live { token } else { 0 };
        let dest = activation_slot(t, stage) + (token * 64 + common::shared_col(token, k8 * 8)) * 2;
        let source =
            u64::from(source_token) * u64::from(K) + u64::from(group_k0 + w.warp * 64 + k8 * 8);
        // SAFETY: Inactive tokens use a valid token-zero source with zero copy bytes.
        unsafe { ptx::copy_ca_fill(dest, t.input, source * 2, if live { 16 } else { 0 }) };
    }
    ptx::commit();
}

#[inline(always)]
fn consume(t: &Tile, stage: u32, mut acc: [[f32; 4]; 2]) -> [[f32; 4]; 2] {
    let w = &t.warp;
    let gid = w.lane >> 2;
    let lid = w.lane & 3;
    let codes = w.shared + stage * CODE_BYTES;
    let operand = |row: u32, col: u32| {
        let chunk = (w.warp * 64 + col) >> 4;
        let offset = (chunk ^ (row & 7)) * 16 + (col & 15);
        ptx::widen_pair(ptx::code_pair(codes + row * 256 + offset))
    };
    for step in 0..4 {
        let col = step * 16 + lid * 2;
        let a = [
            operand(gid, col),
            operand(gid + 8, col),
            operand(gid, col + 8),
            operand(gid + 8, col + 8),
        ];
        for fragment in 0..2 {
            let row = fragment * 8 + (w.lane & 7);
            let column = common::shared_col(row, step * 16 + (((w.lane >> 3) & 1) << 3));
            let b = ptx::matrix(activation_slot(t, stage) + (row * 64 + column) * 2);
            acc[fragment as usize] = ptx::mma(a, b, acc[fragment as usize]);
        }
    }
    acc
}

#[inline(always)]
unsafe fn mainloop(t: &Tile) -> [[f32; 4]; 2] {
    let mut acc = [[0.0; 4]; 2];
    for stage in 0..STAGES {
        // SAFETY: Seven initial groups are within the twenty K groups.
        unsafe { stage_group(t, stage, stage) };
    }
    for group in 0..20 {
        let stage = group % STAGES;
        if group + STAGES - 1 < 20 {
            // SAFETY: Seven committed groups; wait for all except the newest six.
            unsafe { asm!("cp.async.wait_group 6;", options(nostack)) };
        } else {
            ptx::wait_all();
        }
        ptx::barrier();
        acc = consume(t, stage, acc);
        ptx::barrier();
        if group + STAGES < 20 {
            // SAFETY: Every consumer has left this slot before its refill.
            unsafe { stage_group(t, stage, group + STAGES) };
        }
    }
    acc
}

/// Two-fragment pair reduction: odd -> even, then warp zero adds warp two.
#[inline(always)]
fn reduce(w: &Warp, mut acc: [[f32; 4]; 2]) -> Option<[[f32; 4]; 2]> {
    let slot = |warp: u32, fragment: u32| w.shared + ((warp * 2 + fragment) * 32 + w.lane) * 16;
    ptx::barrier();
    if w.warp & 1 != 0 {
        for fragment in 0..2 {
            ptx::store_partial(slot(w.warp, fragment), acc[fragment as usize]);
        }
    }
    ptx::barrier();
    if w.warp & 1 == 0 {
        for fragment in 0..2 {
            let sum = ptx::add4(
                acc[fragment as usize],
                ptx::partial(slot(w.warp + 1, fragment)),
            );
            acc[fragment as usize] = sum;
            if w.warp != 0 {
                ptx::store_partial(slot(w.warp, fragment), sum);
            }
        }
    }
    ptx::barrier();
    if w.warp != 0 {
        return None;
    }
    for fragment in 0..2 {
        acc[fragment as usize] = ptx::add4(acc[fragment as usize], ptx::partial(slot(2, fragment)));
    }
    Some(acc)
}

#[inline(always)]
unsafe fn store(t: &Tile, scales: *const u16, planes: Planes, sum: [[f32; 4]; 2]) {
    let w = &t.warp;
    let gid = w.lane >> 2;
    let lid = w.lane & 3;
    let mut scale = 0;
    if lid < 2 {
        // SAFETY: This CTA owns sixteen scale rows.
        scale = unsafe { ptx::scale_bits(scales, u64::from(t.row0 + gid + lid * 8) * 2) };
    }
    let top = f32::from_bits(ptx::shuffle(scale, w.lane & !3) << 16);
    let bottom = f32::from_bits(ptx::shuffle(scale, (w.lane & !3) + 1) << 16);
    for fragment in 0..2 {
        let token = fragment * 8 + 2 * lid;
        let a = sum[fragment as usize];
        // SAFETY: Warp zero exclusively owns each (token,row), with live-token masks.
        unsafe {
            if token < w.live {
                planes.store(t.row0 + gid, token, ptx::mul(a[0], top));
                planes.store(t.row0 + gid + 8, token, ptx::mul(a[2], bottom));
            }
            if token + 1 < w.live {
                planes.store(t.row0 + gid, token + 1, ptx::mul(a[1], top));
                planes.store(t.row0 + gid + 8, token + 1, ptx::mul(a[3], bottom));
            }
        }
    }
}

/// Pinned `<4,16,7,ca,cg,PaddedZero,1>` FP8 projection, static K5120.
///
/// # Safety
/// Launch grid `[n/16,1,1]`, block `[128,1,1]`, dynamic shared 86016 bytes, after
/// setting this actual function's max-dynamic-shared attribute to 86016. SM89+.
/// `n>0`, `n%16==0`, `k==5120`, `1<=tokens<=16`. Input and codes are 16-byte
/// aligned readable `[tokens,5120]` BF16 / `[n,5120]` finite E4M3. Scales are
/// readable `[n]` BF16. Disjoint outputs cover `[tokens,n]` BF16 / FP32; all
/// allocations remain live and inputs immutable through stream completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_gdn_t16_w4s7(
    input: *const u16,
    weight: *const u8,
    scales: *const u16,
    out: *mut u16,
    raw: *mut f32,
    n: u32,
    k: u32,
    tokens: u32,
) {
    if k != K || tokens == 0 || tokens > 16 || n == 0 || n % 16 != 0 {
        return;
    }
    let (thread, block) = ptx::coordinates();
    let tile = Tile {
        warp: Warp::new(thread, shared_base(), tokens),
        input,
        weight,
        row0: block * 16,
    };
    // SAFETY: Entry contract supplies all staged ranges and launch resources.
    let acc = unsafe { mainloop(&tile) };
    if let Some(sum) = reduce(&tile.warp, acc) {
        // SAFETY: Only warp zero writes its disjoint live elements.
        unsafe {
            store(
                &tile,
                scales,
                Planes {
                    out,
                    unrounded: raw,
                    n,
                },
                sum,
            )
        };
    }
}
