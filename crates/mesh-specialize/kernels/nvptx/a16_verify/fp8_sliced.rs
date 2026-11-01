// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at 2c94555b8a74c3feff25df8a50b767c22961e559:
// src/ops/linear/kernels/fp8/fp8_a16_sliced_k_mma.cuh and the Fp8SlicedInstance<T,W,S>
// schedules chosen by src/ops/linear/projection/fp8/shapes/*.cu `launch_a16`.
// Modification notice: generic Rust NVPTX port over warps `W`, stages `S` (1 or 2) and token
// fragments `F` (kBlockTokens = 8F, kTokenMmas = F) with runtime N, K and live tokens, one
// dynamic shared window, BF16 RNE output and a raw FP32 plane. `fp8.rs` (F = 1) and
// `fp8_t16.rs` (W = 4, S = 7, F = 2, static K) remain the verify-path ports.
use super::{
    common::{self, Planes, Warp},
    extra_ptx, ptx,
};
use core::arch::{asm, global_asm};

global_asm!(".extern .shared .align 16 .b8 fp8_sliced_shared[];");

#[inline(always)]
fn shared_base() -> u32 {
    let base;
    // SAFETY: The host supplies `shared_bytes::<W, S, F>()` of dynamic shared memory.
    unsafe {
        asm!("mov.u32 {base}, fp8_sliced_shared;", base = out(reg32) base, options(nomem, nostack))
    };
    base
}

/// Code bytes of one stage: 16 weight rows x `W * 64` K bytes.
const fn code_bytes(w: u32) -> u32 {
    16 * w * 64
}

/// Activation bytes of one warp slot: `8 * F` tokens x 64 K BF16 values.
const fn activation_bytes(f: u32) -> u32 {
    8 * f * 64 * 2
}

/// Dynamic shared bytes of the `<8F, W, S>` instance (NInfer `kStagingBytes`); the split-K
/// partial plane (`W * F * 512`) aliases its start after the mainloop.
pub(super) const fn shared_bytes(w: u32, s: u32, f: u32) -> u32 {
    s * (code_bytes(w) + w * activation_bytes(f))
}

struct Tile {
    warp: Warp,
    input: *const u16,
    weight: *const u8,
    k: u32,
    row0: u32,
}

#[inline(always)]
fn activation_slot<const W: u32, const S: u32, const F: usize>(t: &Tile, stage: u32) -> u32 {
    t.warp.shared + S * code_bytes(W) + (stage * W + t.warp.warp) * activation_bytes(F as u32)
}

/// Publish K group `group` (`W * 64` K bytes) into `stage`, then commit one group.
///
/// # Safety
/// `group < k / (W * 64)`; the entry contract covers the code and input ranges.
#[inline(always)]
unsafe fn stage_group<const W: u32, const S: u32, const F: usize>(t: &Tile, stage: u32, group: u32) {
    let w = &t.warp;
    let row_chunks = W * 4;
    let group_k0 = group * W * 64;
    let mut task = w.warp * 32 + w.lane;
    while task < 16 * row_chunks {
        let row = task / row_chunks;
        let chunk = task % row_chunks;
        let dest = w.shared + stage * code_bytes(W) + row * W * 64 + (chunk ^ (row & 7)) * 16;
        let source = u64::from(t.row0 + row) * u64::from(t.k) + u64::from(group_k0 + chunk * 16);
        // SAFETY: Whole 16-row CTAs; each group covers `W * 64` aligned code bytes per row.
        unsafe { ptx::copy_cg(dest, t.weight, source) };
        task += W * 32;
    }
    for pass in 0..2 * F as u32 {
        let item = w.lane + pass * 32;
        let token = item / 8;
        let k8 = item % 8;
        let live = token < w.live;
        let source_token = if live { token } else { 0 };
        let dest = activation_slot::<W, S, F>(t, stage)
            + (token * 64 + common::shared_col(token, k8 * 8)) * 2;
        let source =
            u64::from(source_token) * u64::from(t.k) + u64::from(group_k0 + w.warp * 64 + k8 * 8);
        // SAFETY: Inactive tokens use a valid token-zero source with zero copy bytes.
        unsafe { ptx::copy_ca_fill(dest, t.input, source * 2, if live { 16 } else { 0 }) };
    }
    ptx::commit();
}

/// One staged K group: this warp's 64-K slice, four k16 steps, `F` token MMAs each.
#[inline(always)]
fn consume<const W: u32, const S: u32, const F: usize>(
    t: &Tile,
    stage: u32,
    mut acc: [[f32; 4]; F],
) -> [[f32; 4]; F] {
    let w = &t.warp;
    let gid = w.lane >> 2;
    let lid = w.lane & 3;
    let codes = w.shared + stage * code_bytes(W);
    let operand = |row: u32, col: u32| {
        let chunk = (w.warp * 64 + col) >> 4;
        let offset = (chunk ^ (row & 7)) * 16 + (col & 15);
        ptx::widen_pair(ptx::code_pair(codes + row * W * 64 + offset))
    };
    for step in 0..4 {
        let col = step * 16 + lid * 2;
        let a = [
            operand(gid, col),
            operand(gid + 8, col),
            operand(gid, col + 8),
            operand(gid + 8, col + 8),
        ];
        for fragment in 0..F as u32 {
            let row = fragment * 8 + (w.lane & 7);
            let column = common::shared_col(row, step * 16 + (((w.lane >> 3) & 1) << 3));
            let b = ptx::matrix(activation_slot::<W, S, F>(t, stage) + (row * 64 + column) * 2);
            acc[fragment as usize] = ptx::mma(a, b, acc[fragment as usize]);
        }
    }
    acc
}

/// `S`-stage cp.async pipeline over `k / (W * 64)` groups (NInfer `cp_wait<S - 1>`).
///
/// # Safety
/// As `stage_group`, called uniformly by all `W * 32` threads.
#[inline(always)]
unsafe fn mainloop<const W: u32, const S: u32, const F: usize>(t: &Tile) -> [[f32; 4]; F] {
    const { assert!(S == 1 || S == 2) };
    let groups = t.k / (W * 64);
    let mut acc = [[0.0; 4]; F];
    for stage in 0..S.min(groups) {
        // SAFETY: Fresh stages have no readers; `stage < groups`.
        unsafe { stage_group::<W, S, F>(t, stage, stage) };
    }
    for group in 0..groups {
        let stage = group % S;
        if S == 2 && group + 1 < groups {
            extra_ptx::wait_one();
        } else {
            ptx::wait_all();
        }
        ptx::barrier();
        acc = consume::<W, S, F>(t, stage, acc);
        ptx::barrier();
        if group + S < groups {
            // SAFETY: Every consumer has left this slot before its refill.
            unsafe { stage_group::<W, S, F>(t, stage, group + S) };
        }
    }
    acc
}

/// CTA barrier that stays correct when the compiler duplicates it into divergent branches.
/// `ptx::barrier` is `bar.sync 0` (= `barrier.sync.aligned`), which requires every thread to
/// execute the same instruction; LLVM tail-duplicated the barrier after `reduce`'s odd/even
/// branch, giving two `BAR.SYNC` PCs (compute-sanitizer synccheck: "Divergent thread(s) in
/// block"). The non-aligned `barrier.sync 0` permits different PCs for the same barrier.
#[inline(always)]
fn barrier_any_pc() {
    // SAFETY: Every thread of the CTA reaches each call (see `reduce`); no memory effects
    // beyond the barrier's own ordering.
    unsafe { asm!("barrier.sync 0;", options(nostack)) };
}

/// Pairwise split-K reduction of `F` fragments: odd warp -> even warp, then warp zero adds
/// the even slots 2, 4, ... in order. The partial plane aliases the staging window.
#[inline(always)]
fn reduce<const W: u32, const F: usize>(
    w: &Warp,
    mut acc: [[f32; 4]; F],
) -> Option<[[f32; 4]; F]> {
    let slot = |warp: u32, fragment: u32| w.shared + ((warp * F as u32 + fragment) * 32 + w.lane) * 16;
    barrier_any_pc();
    if w.warp & 1 != 0 {
        for fragment in 0..F as u32 {
            ptx::store_partial(slot(w.warp, fragment), acc[fragment as usize]);
        }
    }
    barrier_any_pc();
    if w.warp & 1 == 0 {
        for fragment in 0..F as u32 {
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
    barrier_any_pc();
    if w.warp != 0 {
        // Warp-uniform exit after the final CTA barrier.
        return None;
    }
    let mut split = 2;
    while split < W {
        for fragment in 0..F as u32 {
            acc[fragment as usize] =
                ptx::add4(acc[fragment as usize], ptx::partial(slot(split, fragment)));
        }
        split += 2;
    }
    Some(acc)
}

/// Warp zero: row scales once, then `F` fragments of two token columns each.
///
/// # Safety
/// The entry contract covers `scales` and the output planes; live-token masks guard stores.
#[inline(always)]
unsafe fn store<const F: usize>(
    t: &Tile,
    scales: *const u16,
    planes: Planes,
    sum: [[f32; 4]; F],
) {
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
    for fragment in 0..F as u32 {
        let token = fragment * 8 + 2 * lid;
        let a = sum[fragment as usize];
        // SAFETY: Warp zero exclusively owns each (token, row), with live-token masks.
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

/// Shared entry body.
///
/// # Safety
/// The calling entry's contract.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run<const W: u32, const S: u32, const F: usize>(
    input: *const u16,
    weight: *const u8,
    scales: *const u16,
    out: *mut u16,
    raw: *mut f32,
    n: u32,
    k: u32,
    tokens: u32,
) {
    if tokens == 0 || tokens > 8 * F as u32 || n == 0 || n % 16 != 0 || k == 0 || k % (W * 64) != 0 {
        return;
    }
    let (thread, block) = ptx::coordinates();
    let tile = Tile {
        warp: Warp::new(thread, shared_base(), tokens),
        input,
        weight,
        k,
        row0: block * 16,
    };
    // SAFETY: Entry contract supplies all staged ranges and launch resources.
    let acc = unsafe { mainloop::<W, S, F>(&tile) };
    if let Some(sum) = reduce::<W, F>(&tile.warp, acc) {
        // SAFETY: Only warp zero writes its disjoint live elements.
        unsafe {
            store::<F>(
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

macro_rules! sliced_entry {
    ($name:ident, $tokens:literal, $w:literal, $s:literal, $f:literal) => {
        #[doc = concat!("NInfer `Fp8SlicedInstance<", stringify!($tokens), ", ", stringify!($w), ", ",
            stringify!($s), ">` FP8 A16 sliced-K projection.")]
        ///
        /// # Safety
        #[doc = concat!("Grid `[n/16,1,1]`, block `[", stringify!($w), " * 32,1,1]`, dynamic shared ",
            "`shared_bytes(W, S, F)` bytes. SM89+. `n>0`, `n%16==0`, `k>0`, `k%(W*64)==0`, ",
            "`1<=tokens<=", stringify!($tokens), "`.")]
        /// Input and codes are 16-byte aligned readable `[tokens,k]` BF16 / `[n,k]` finite E4M3.
        /// Scales are readable `[n]` BF16. Disjoint outputs cover `[tokens,n]` BF16 / FP32; all
        /// allocations remain live and inputs immutable through stream completion.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const u16,
            weight: *const u8,
            scales: *const u16,
            out: *mut u16,
            raw: *mut f32,
            n: u32,
            k: u32,
            tokens: u32,
        ) {
            // SAFETY: The entry contract above.
            unsafe { run::<$w, $s, $f>(input, weight, scales, out, raw, n, k, tokens) };
        }
    };
}

sliced_entry!(fp8_a16_sliced_t8_w4s1, 8, 4, 1, 1);
sliced_entry!(fp8_a16_sliced_t16_w4s1, 16, 4, 1, 2);
sliced_entry!(fp8_a16_sliced_t16_w8s2, 16, 8, 2, 2);
sliced_entry!(fp8_a16_sliced_t16_w4s2, 16, 4, 2, 2);
sliced_entry!(fp8_a16_sliced_t32_w8s1, 32, 8, 1, 4);

const _: () = assert!(
    shared_bytes(4, 1, 1) == 8_192
        && shared_bytes(4, 1, 2) == 12_288
        && shared_bytes(8, 2, 2) == 49_152
        && shared_bytes(4, 2, 2) == 24_576
        && shared_bytes(8, 1, 4) == 40_960
);
