// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' leaf helpers at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d: src/ops/common/{mma,memory,math,warp}.cuh
// and src/ops/softmax_attention/dense/causal_cache/prompt_common.cuh.
// Modification notice: Rust NVPTX inline-assembly re-expression of `ldmatrix_x4`,
// `ldmatrix_x4_t`, `mma_bf16`, `mma_f16`, `cp_async<16, cg>`, `cp_commit`,
// `cp_wait<0>`, `exp2_approx`, `pack_f16x2`, `pack_bf16x2`, width-4 `warp_max` /
// `warp_sum`, and `causal_prompt_swz{,_addr}`; adds an in-place BF16x2-to-FP16x2
// shared-memory conversion used because this crate's V cache is BF16.
use core::arch::{asm, global_asm};

// One dynamic shared allocation for the prompt kernel: Q [64,256] BF16, K [64,256]
// BF16, V [64,256] FP16, each 32 KiB and XOR-swizzled in 16-byte chunks.
global_asm!(".extern .shared .align 16 .b8 attention_prompt_shared[];");

/// Byte stride of one swizzled 256-element, two-byte row.
pub(super) const ROW_BYTES: u32 = 512;

#[inline(always)]
pub(super) fn coordinates() -> (u32, u32, u32) {
    let (block, head, thread): (u32, u32, u32);
    // SAFETY: Special-register reads have no memory effects.
    unsafe {
        asm!(
            "mov.u32 {b}, %ctaid.x;",
            "mov.u32 {h}, %ctaid.y;",
            "mov.u32 {t}, %tid.x;",
            b = out(reg32) block,
            h = out(reg32) head,
            t = out(reg32) thread,
            options(nomem, nostack),
        )
    };
    (block, head, thread)
}

#[inline(always)]
pub(super) fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Reads the shared-window address of the launch-sized dynamic allocation.
    unsafe {
        asm!(
            "mov.u32 {base}, attention_prompt_shared;",
            base = out(reg32) base,
            options(nomem, nostack),
        )
    };
    base
}

#[inline(always)]
pub(super) fn barrier() {
    // SAFETY: All 128 threads of the CTA reach every call in the same order.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

/// `causal_prompt_swz`: byte offset of the 16-byte chunk holding element `d` of `row`.
#[inline(always)]
pub(super) fn swizzle(row: u32, d: u32) -> u32 {
    row * ROW_BYTES + (((d >> 3) ^ (row & 7)) << 4)
}

/// `causal_prompt_swz_addr`.
#[inline(always)]
pub(super) fn swizzle_address(lane_base: u32, ck: u32, chunk: u32, row: u32) -> u32 {
    lane_base + ((ck | chunk) ^ row)
}

/// `cp_async<16, Cache::cg>`.
///
/// # Safety
/// `destination` is a 16-byte-aligned shared address inside the dynamic allocation;
/// `source` addresses 16 readable, 16-byte-aligned global bytes.
#[inline(always)]
pub(super) unsafe fn copy_16(destination: u32, source: *const u16) {
    // SAFETY: The caller proves both extents and alignments.
    unsafe {
        asm!(
            "cvta.to.global.u64 {global}, {source};",
            "cp.async.cg.shared.global [{destination}], [{global}], 16;",
            global = out(reg64) _,
            source = in(reg64) source as u64,
            destination = in(reg32) destination,
            options(nostack),
        )
    };
}

#[inline(always)]
pub(super) fn commit() {
    // SAFETY: Closes this thread's outstanding cp.async group.
    unsafe { asm!("cp.async.commit_group;", options(nostack)) };
}

#[inline(always)]
pub(super) fn wait_all() {
    // SAFETY: Waits for and publishes this thread's committed cp.async groups.
    unsafe { asm!("cp.async.wait_group 0;", options(nostack)) };
}

/// Zero one aligned 16-byte shared chunk (`store_vec(p, make_int4(0, 0, 0, 0))`).
#[inline(always)]
pub(super) fn store_zero_16(destination: u32) {
    // SAFETY: Callers pass a 16-byte-aligned chunk inside the dynamic allocation.
    unsafe {
        asm!(
            "st.shared.v4.b32 [{d}], {{{z}, {z}, {z}, {z}}};",
            d = in(reg32) destination,
            z = in(reg32) 0_u32,
            options(nostack),
        )
    };
}

/// Convert one 16-byte shared chunk from eight BF16 values to eight FP16 values in place.
/// NInfer performs the same `bf16x8_bits_to_f16x8_bits` rounding at cache append.
#[inline(always)]
pub(super) fn convert_chunk_bf16_to_f16(address: u32) {
    let (w0, w1, w2, w3): (u32, u32, u32, u32);
    // SAFETY: This thread wrote this aligned chunk and observed it via cp.async.wait_group.
    unsafe {
        asm!(
            "ld.shared.v4.b32 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a = out(reg32) w0,
            b = out(reg32) w1,
            c = out(reg32) w2,
            d = out(reg32) w3,
            address = in(reg32) address,
            options(nostack),
        )
    };
    let (h0, h1, h2, h3) = (
        bf16x2_to_f16x2(w0),
        bf16x2_to_f16x2(w1),
        bf16x2_to_f16x2(w2),
        bf16x2_to_f16x2(w3),
    );
    // SAFETY: Same thread-owned aligned chunk; the following CTA barrier publishes it.
    unsafe {
        asm!(
            "st.shared.v4.b32 [{address}], {{{a}, {b}, {c}, {d}}};",
            a = in(reg32) h0,
            b = in(reg32) h1,
            c = in(reg32) h2,
            d = in(reg32) h3,
            address = in(reg32) address,
            options(nostack),
        )
    };
}

#[inline(always)]
fn bf16x2_to_f16x2(word: u32) -> u32 {
    pack_f16x2(f32::from_bits(word << 16), f32::from_bits(word & 0xffff_0000))
}

/// `ldmatrix_x4`.
#[inline(always)]
pub(super) fn load_matrix_x4(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: All 32 lanes pass aligned row addresses inside a published shared tile.
    unsafe {
        asm!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            address = in(reg32) address,
            options(nostack),
        )
    };
    [a, b, c, d]
}

/// `ldmatrix_x4_t`.
#[inline(always)]
pub(super) fn load_matrix_x4_trans(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: All 32 lanes pass aligned row addresses inside a published shared tile.
    unsafe {
        asm!(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            address = in(reg32) address,
            options(nostack),
        )
    };
    [a, b, c, d]
}

/// `mma_bf16`: m16n8k16 BF16 inputs, FP32 accumulation in place.
#[inline(always)]
pub(super) fn mma_bf16(c: &mut [f32; 4], a: [u32; 4], b0: u32, b1: u32) {
    // SAFETY: Every lane executes the same warp MMA with complete fragments.
    unsafe {
        asm!(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ",
            "{{{c0}, {c1}, {c2}, {c3}}}, {{{a0}, {a1}, {a2}, {a3}}}, ",
            "{{{b0}, {b1}}}, {{{c0}, {c1}, {c2}, {c3}}};",
            c0 = inout(reg32) c[0],
            c1 = inout(reg32) c[1],
            c2 = inout(reg32) c[2],
            c3 = inout(reg32) c[3],
            a0 = in(reg32) a[0],
            a1 = in(reg32) a[1],
            a2 = in(reg32) a[2],
            a3 = in(reg32) a[3],
            b0 = in(reg32) b0,
            b1 = in(reg32) b1,
            options(nomem, nostack),
        )
    };
}

/// `mma_f16`: m16n8k16 FP16 inputs, FP32 accumulation in place.
#[inline(always)]
pub(super) fn mma_f16(c: &mut [f32; 4], a: [u32; 4], b0: u32, b1: u32) {
    // SAFETY: Every lane executes the same warp MMA with complete fragments.
    unsafe {
        asm!(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 ",
            "{{{c0}, {c1}, {c2}, {c3}}}, {{{a0}, {a1}, {a2}, {a3}}}, ",
            "{{{b0}, {b1}}}, {{{c0}, {c1}, {c2}, {c3}}};",
            c0 = inout(reg32) c[0],
            c1 = inout(reg32) c[1],
            c2 = inout(reg32) c[2],
            c3 = inout(reg32) c[3],
            a0 = in(reg32) a[0],
            a1 = in(reg32) a[1],
            a2 = in(reg32) a[2],
            a3 = in(reg32) a[3],
            b0 = in(reg32) b0,
            b1 = in(reg32) b1,
            options(nomem, nostack),
        )
    };
}

/// `exp2_approx`: `ex2.approx.f32` without flush-to-zero.
#[inline(always)]
pub(super) fn exp2(x: f32) -> f32 {
    let y: f32;
    // SAFETY: Scalar arithmetic without memory effects.
    unsafe { asm!("ex2.approx.f32 {y}, {x};", y = out(reg32) y, x = in(reg32) x, options(nomem, nostack)) };
    y
}

/// `__fmaf_rn`.
#[inline(always)]
pub(super) fn fma(a: f32, b: f32, c: f32) -> f32 {
    let d: f32;
    // SAFETY: Scalar arithmetic without memory effects.
    unsafe {
        asm!("fma.rn.f32 {d}, {a}, {b}, {c};", d = out(reg32) d, a = in(reg32) a,
            b = in(reg32) b, c = in(reg32) c, options(nomem, nostack))
    };
    d
}

/// `fmaxf`.
#[inline(always)]
pub(super) fn max(a: f32, b: f32) -> f32 {
    let d: f32;
    // SAFETY: Scalar arithmetic without memory effects.
    unsafe {
        asm!("max.f32 {d}, {a}, {b};", d = out(reg32) d, a = in(reg32) a, b = in(reg32) b,
            options(nomem, nostack))
    };
    d
}

/// `__frcp_rn`.
#[inline(always)]
pub(super) fn reciprocal(x: f32) -> f32 {
    let y: f32;
    // SAFETY: Scalar arithmetic without memory effects.
    unsafe { asm!("rcp.rn.f32 {y}, {x};", y = out(reg32) y, x = in(reg32) x, options(nomem, nostack)) };
    y
}

#[inline(always)]
fn shuffle_xor(value: f32, offset: u32) -> f32 {
    let other: f32;
    // SAFETY: All 32 lanes of the warp execute every shuffle with a full mask.
    unsafe {
        asm!(
            "shfl.sync.bfly.b32 {other}, {value}, {offset}, 31, -1;",
            other = out(reg32) other,
            value = in(reg32) value,
            offset = in(reg32) offset,
            options(nomem, nostack),
        )
    };
    other
}

/// `warp_max<4>`: offsets 2 then 1 within each four-lane row group.
#[inline(always)]
pub(super) fn quad_max(x: f32) -> f32 {
    let x = max(x, shuffle_xor(x, 2));
    max(x, shuffle_xor(x, 1))
}

/// `warp_sum<4>`: offsets 2 then 1 within each four-lane row group.
#[inline(always)]
pub(super) fn quad_sum(x: f32) -> f32 {
    let x = x + shuffle_xor(x, 2);
    x + shuffle_xor(x, 1)
}

/// `pack_f16x2(lo, hi)`: RN, `lo` in the low half.
#[inline(always)]
pub(super) fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    let packed: u32;
    // SAFETY: Scalar conversion without memory effects.
    unsafe {
        asm!("cvt.rn.f16x2.f32 {p}, {hi}, {lo};", p = out(reg32) packed, hi = in(reg32) hi,
            lo = in(reg32) lo, options(nomem, nostack))
    };
    packed
}

/// `pack_bf16x2(lo, hi)`: RNE, `lo` in the low half.
#[inline(always)]
pub(super) fn pack_bf16x2(lo: f32, hi: f32) -> u32 {
    let packed: u32;
    // SAFETY: Scalar conversion without memory effects.
    unsafe {
        asm!("cvt.rn.bf16x2.f32 {p}, {hi}, {lo};", p = out(reg32) packed, hi = in(reg32) hi,
            lo = in(reg32) lo, options(nomem, nostack))
    };
    packed
}
