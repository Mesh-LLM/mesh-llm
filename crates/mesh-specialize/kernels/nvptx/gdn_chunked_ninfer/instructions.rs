// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' src/ops/common/{mma,memory,math}.cuh at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modification notice: Rust inline-PTX wrappers over 32-bit shared addresses; adds
// explicit shared/global vector accesses, `bar.warp.sync`, 16-lane shuffles, and
// `fma.rn.f32` in place of CUDA C++ intrinsics and nvcc FMA contraction.
use core::arch::asm;

#[inline(always)]
pub(super) fn thread_x() -> u32 {
    let value: u32;
    // SAFETY: Reads the calling thread's special register without memory effects.
    unsafe { asm!("mov.u32 {value}, %tid.x;", value = out(reg32) value, options(nomem, nostack)) };
    value
}

#[inline(always)]
pub(super) fn block_x() -> u32 {
    let value: u32;
    // SAFETY: Reads the calling thread's special register without memory effects.
    unsafe { asm!("mov.u32 {value}, %ctaid.x;", value = out(reg32) value, options(nomem, nostack)) };
    value
}

/// `__syncthreads()`.
#[inline(always)]
pub(super) fn bar_sync() {
    // SAFETY: Callers reach every barrier with all CTA threads, in the same order.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

/// `__syncwarp()`.
#[inline(always)]
pub(super) fn warp_sync() {
    // SAFETY: Callers execute this with all 32 lanes converged.
    unsafe { asm!("bar.warp.sync 0xffffffff;", options(nostack)) };
}

/// Ninfer `exp2_approx`.
#[inline(always)]
pub(super) fn exp2_approx(exponent: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar approximate exponential without memory or stack effects.
    unsafe {
        asm!("ex2.approx.f32 {result}, {exponent};",
            result = out(reg32) result, exponent = in(reg32) exponent,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
pub(super) fn fma_rn(left: f32, right: f32, addend: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
    unsafe {
        asm!("fma.rn.f32 {result}, {left}, {right}, {addend};",
            result = out(reg32) result, left = in(reg32) left,
            right = in(reg32) right, addend = in(reg32) addend,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
pub(super) fn decode_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Ninfer `pack_bf16x2(lo, hi)`: `cvt.rn.bf16x2.f32` (first source is the high half).
#[inline(always)]
pub(super) fn pack_bf16x2(lo: f32, hi: f32) -> u32 {
    let packed: u32;
    // SAFETY: Scalar conversion without memory or stack effects.
    unsafe {
        asm!("cvt.rn.bf16x2.f32 {packed}, {hi}, {lo};",
            packed = out(reg32) packed, hi = in(reg32) hi, lo = in(reg32) lo,
            options(nomem, nostack));
    }
    packed
}

/// `__shfl_up_sync(0xffff, value, delta, 16)`; only lanes 0..16 may execute it.
#[inline(always)]
pub(super) fn shfl_up_16(value: f32, delta: u32) -> f32 {
    let result: f32;
    // SAFETY: Lanes 0..16 execute together under mask 0xffff; c = (32 - 16) << 8.
    unsafe {
        asm!("shfl.sync.up.b32 {result}, {value}, {delta}, 0x1000, 0xffff;",
            result = out(reg32) result, value = in(reg32) value, delta = in(reg32) delta,
            options(nomem, nostack));
    }
    result
}

/// `__shfl_sync(0xffff, value, source, 16)`; only lanes 0..16 may execute it.
#[inline(always)]
pub(super) fn shfl_idx_16(value: f32, source: u32) -> f32 {
    let result: f32;
    // SAFETY: Lanes 0..16 execute together under mask 0xffff; c = ((32 - 16) << 8) | 0x1f.
    unsafe {
        asm!("shfl.sync.idx.b32 {result}, {value}, {source}, 0x101f, 0xffff;",
            result = out(reg32) result, value = in(reg32) value, source = in(reg32) source,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
pub(super) fn ld_shared_f32(address: u32) -> f32 {
    let value: f32;
    // SAFETY: Caller supplies an aligned address inside this CTA's shared window.
    unsafe {
        asm!("ld.shared.f32 {value}, [{address}];",
            value = out(reg32) value, address = in(reg32) address, options(nostack));
    }
    value
}

#[inline(always)]
pub(super) fn ld_shared_u32(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Caller supplies an aligned address inside this CTA's shared window.
    unsafe {
        asm!("ld.shared.u32 {value}, [{address}];",
            value = out(reg32) value, address = in(reg32) address, options(nostack));
    }
    value
}

#[inline(always)]
pub(super) fn ld_shared_v4_u32(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller supplies a 16-byte-aligned address inside this CTA's shared window.
    unsafe {
        asm!("ld.shared.v4.u32 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
            address = in(reg32) address, options(nostack));
    }
    [a, b, c, d]
}

#[inline(always)]
pub(super) fn st_shared_f32(address: u32, value: f32) {
    // SAFETY: Caller supplies an aligned address inside this CTA's shared window.
    unsafe {
        asm!("st.shared.f32 [{address}], {value};",
            address = in(reg32) address, value = in(reg32) value, options(nostack));
    }
}

#[inline(always)]
pub(super) fn st_shared_u32(address: u32, value: u32) {
    // SAFETY: Caller supplies an aligned address inside this CTA's shared window.
    unsafe {
        asm!("st.shared.u32 [{address}], {value};",
            address = in(reg32) address, value = in(reg32) value, options(nostack));
    }
}

#[inline(always)]
pub(super) fn st_shared_v2_f32(address: u32, value: [f32; 2]) {
    // SAFETY: Caller supplies an 8-byte-aligned address inside this CTA's shared window.
    unsafe {
        asm!("st.shared.v2.f32 [{address}], {{{a}, {b}}};",
            address = in(reg32) address, a = in(reg32) value[0], b = in(reg32) value[1],
            options(nostack));
    }
}

#[inline(always)]
pub(super) fn st_shared_v4_u32(address: u32, value: [u32; 4]) {
    // SAFETY: Caller supplies a 16-byte-aligned address inside this CTA's shared window.
    unsafe {
        asm!("st.shared.v4.u32 [{address}], {{{a}, {b}, {c}, {d}}};",
            address = in(reg32) address, a = in(reg32) value[0], b = in(reg32) value[1],
            c = in(reg32) value[2], d = in(reg32) value[3], options(nostack));
    }
}

/// # Safety
/// `pointer` addresses four readable, 16-byte-aligned FP32 values.
#[inline(always)]
pub(super) unsafe fn ld_global_v4_f32(pointer: *const f32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    // SAFETY: Caller guarantees the readable aligned vector.
    unsafe {
        asm!("ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{pointer}];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
            pointer = in(reg64) pointer as u64, options(nostack, readonly));
    }
    [a, b, c, d]
}

/// # Safety
/// `pointer` addresses two readable, 8-byte-aligned FP32 values.
#[inline(always)]
pub(super) unsafe fn ld_global_v2_f32(pointer: *const f32) -> [f32; 2] {
    let (a, b): (f32, f32);
    // SAFETY: Caller guarantees the readable aligned vector.
    unsafe {
        asm!("ld.global.v2.f32 {{{a}, {b}}}, [{pointer}];",
            a = out(reg32) a, b = out(reg32) b,
            pointer = in(reg64) pointer as u64, options(nostack, readonly));
    }
    [a, b]
}

/// # Safety
/// `pointer` addresses two writable, 8-byte-aligned FP32 values.
#[inline(always)]
pub(super) unsafe fn st_global_v2_f32(pointer: *mut f32, value: [f32; 2]) {
    // SAFETY: Caller guarantees the writable aligned vector.
    unsafe {
        asm!("st.global.v2.f32 [{pointer}], {{{a}, {b}}};",
            pointer = in(reg64) pointer as u64, a = in(reg32) value[0], b = in(reg32) value[1],
            options(nostack));
    }
}

/// # Safety
/// `pointer` addresses 16 writable bytes at a 16-byte boundary.
#[inline(always)]
pub(super) unsafe fn st_global_v4_u32(pointer: *mut u8, value: [u32; 4]) {
    // SAFETY: Caller guarantees the writable aligned vector.
    unsafe {
        asm!("st.global.v4.u32 [{pointer}], {{{a}, {b}, {c}, {d}}};",
            pointer = in(reg64) pointer as u64, a = in(reg32) value[0], b = in(reg32) value[1],
            c = in(reg32) value[2], d = in(reg32) value[3], options(nostack));
    }
}

/// # Safety
/// `pointer` addresses four writable, 4-byte-aligned bytes (one packed BF16 pair).
#[inline(always)]
pub(super) unsafe fn st_global_b32(pointer: *mut u16, value: u32) {
    // SAFETY: Caller guarantees the writable aligned word.
    unsafe {
        asm!("st.global.b32 [{pointer}], {value};",
            pointer = in(reg64) pointer as u64, value = in(reg32) value, options(nostack));
    }
}

#[inline(always)]
pub(super) fn ldmatrix_x2(address: u32) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    // SAFETY: All 32 lanes execute x2; lanes 0..16 address aligned 16-byte rows.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{r0}, {r1}}}, [{address}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1, address = in(reg32) address,
            options(nostack));
    }
    [r0, r1]
}

#[inline(always)]
pub(super) fn ldmatrix_x4(address: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    // SAFETY: All 32 lanes address aligned 16-byte rows of four 8x8 matrices.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{address}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
            address = in(reg32) address, options(nostack));
    }
    [r0, r1, r2, r3]
}

#[inline(always)]
pub(super) fn ldmatrix_x4_t(address: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    // SAFETY: All 32 lanes address aligned 16-byte rows of four 8x8 matrices.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{address}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
            address = in(reg32) address, options(nostack));
    }
    [r0, r1, r2, r3]
}

/// Ninfer `mma_bf16`: m16n8k16 row.col, FP32 accumulate.
#[inline(always)]
pub(super) fn mma_bf16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = c;
    // SAFETY: The whole warp executes the standard BF16 m16n8k16 mapping.
    unsafe {
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1],
            a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack));
    }
    [d0, d1, d2, d3]
}

/// Ninfer `mma_tf32_bits`: m16n8k8 row.col; operands are FP32 bit patterns.
#[inline(always)]
pub(super) fn mma_tf32(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = c;
    // SAFETY: The whole warp executes the standard TF32 m16n8k8 mapping.
    unsafe {
        asm!("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1],
            a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack));
    }
    [d0, d1, d2, d3]
}

/// Ninfer `cp_async<16, Cache::cg>`.
///
/// # Safety
/// `destination` is a 16-byte-aligned shared address; `source` is 16 readable bytes.
#[inline(always)]
pub(super) unsafe fn cp_async_cg16(destination: u32, source: *const u8) {
    // SAFETY: Caller guarantees distinct shared destination and aligned readable source.
    unsafe {
        asm!("cvta.to.global.u64 {global}, {source};",
            "cp.async.cg.shared.global [{destination}], [{global}], 16;",
            global = out(reg64) _, source = in(reg64) source as u64,
            destination = in(reg32) destination, options(nostack));
    }
}

/// Ninfer `cp_async_zfill<16, Cache::cg>`: `bytes` is 16 or 0 (zero fill).
///
/// # Safety
/// As `cp_async_cg16`; with `bytes == 0` the source must still be a live allocation address.
#[inline(always)]
pub(super) unsafe fn cp_async_cg16_zfill(destination: u32, source: *const u8, bytes: u32) {
    // SAFETY: Caller guarantees distinct shared destination and aligned live source.
    unsafe {
        asm!("cvta.to.global.u64 {global}, {source};",
            "cp.async.cg.shared.global [{destination}], [{global}], 16, {bytes};",
            global = out(reg64) _, source = in(reg64) source as u64,
            destination = in(reg32) destination, bytes = in(reg32) bytes,
            options(nostack));
    }
}

#[inline(always)]
pub(super) fn cp_commit() {
    // SAFETY: Every thread commits exactly one (possibly empty) group per stage.
    unsafe { asm!("cp.async.commit_group;", options(nostack)) };
}

#[inline(always)]
pub(super) fn cp_wait1() {
    // SAFETY: Completes all but the newest committed group.
    unsafe { asm!("cp.async.wait_group 1;", options(nostack)) };
}

#[inline(always)]
pub(super) fn cp_wait0() {
    // SAFETY: Completes every committed group.
    unsafe { asm!("cp.async.wait_group 0;", options(nostack)) };
}
