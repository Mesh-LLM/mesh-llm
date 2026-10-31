// SPDX-License-Identifier: Apache-2.0
// NInfer contributors, pin e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d
// (src/ops/common/memory.cuh `cp_async<4>`/`cp_wait<1>`, src/ops/linear/nvfp4/nvfp4_codec.cuh
// `nvfp4_scaled_pair_bf16`, `fp8_shared_storage`/`nvfp4_shared_storage`).
// Modification notice: Rust inline-PTX wrappers for the small-token A16 sliced-K ports;
// they extend the FP8 head port's wrappers (`fp8_a16_head_mma/ptx.rs`).
use core::arch::asm;

/// One CTA-local static shared allocation per entry, named uniquely so no two kernels in
/// the module declare the same symbol. Each entry calls its function exactly once.
macro_rules! shared_tile {
    ($name:ident, $declare:literal, $load:literal) => {
        #[inline(always)]
        pub(super) fn $name() -> u32 {
            let base: u32;
            // SAFETY: One aligned CTA-local allocation of the stated size.
            unsafe { asm!($declare, $load, base = out(reg32) base, options(nostack)) };
            base
        }
    };
}

// `Fp8A16SlicedKMmaSchedule<16, 8, 1>::kSharedBytes`: 16 * 1024 codes + 16 * 8 * 64 * 2.
shared_tile!(
    fp8_w16s1_tile,
    "{{ .shared .align 16 .b8 a16_verify_fp8_w16s1_tile[32768];",
    "mov.u32 {base}, a16_verify_fp8_w16s1_tile; }}"
);
// `Fp8A16SlicedKMmaSchedule<8, 8, 2>`: 2 * (16 * 512 + 8 * 8 * 64 * 2).
shared_tile!(
    fp8_w8s2_tile,
    "{{ .shared .align 16 .b8 a16_verify_fp8_w8s2_tile[32768];",
    "mov.u32 {base}, a16_verify_fp8_w8s2_tile; }}"
);
// `fp8_a16_small_t_w4v16_segments`: 16 * 256 codes + 4 * 8 * 64 * 2 activations, aliased
// by the 16 W16 slice partials (16 * 32 * 16).
shared_tile!(
    fp8_w4v16_tile,
    "{{ .shared .align 16 .b8 a16_verify_fp8_w4v16_tile[8192];",
    "mov.u32 {base}, a16_verify_fp8_w4v16_tile; }}"
);
// `Nvfp4A16SlicedKMmaSchedule<4, 8, 2>`: 2 * (16 * (128 + 16) + 4 * 8 * 64 * 2) = 12,800.
shared_tile!(
    nvfp4_w4s2_tile,
    "{{ .shared .align 16 .b8 a16_verify_nvfp4_w4s2_tile[12800];",
    "mov.u32 {base}, a16_verify_nvfp4_w4s2_tile; }}"
);
// `Nvfp4A16SlicedKMmaSchedule<8, 8, 2>`: 2 * (16 * (256 + 32) + 8 * 8 * 64 * 2) = 25,600.
shared_tile!(
    nvfp4_w8s2_tile,
    "{{ .shared .align 16 .b8 a16_verify_nvfp4_w8s2_tile[25600];",
    "mov.u32 {base}, a16_verify_nvfp4_w8s2_tile; }}"
);

/// `cp_wait<1>()`: leave the newest committed group in flight (two-stage pipelines).
#[inline(always)]
pub(super) fn wait_one() {
    // SAFETY: Waits for the issuing thread's older committed copies.
    unsafe { asm!("cp.async.wait_group 1;", options(nostack)) };
}

/// `cp_async<4, Cache::ca>` of one 4-byte scale group from `base + offset` bytes.
#[inline(always)]
pub(super) unsafe fn copy_ca4(destination: u32, base: *const u8, offset: u64) {
    // SAFETY: Caller supplies a 4-byte aligned shared slot and a readable, 4-byte
    // aligned global span.
    unsafe {
        asm!("{{ .reg .b64 generic, global; add.s64 generic, {base}, {offset};",
            "cvta.to.global.u64 global, generic;",
            "cp.async.ca.shared.global [{destination}], [global], 4; }}",
            destination = in(reg32) destination, base = in(reg64) base,
            offset = in(reg64) offset, options(nostack))
    };
}

/// One staged byte, zero-extended.
#[inline(always)]
pub(super) fn load_u8(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Initialized staged byte inside this CTA's tile after the copy barrier.
    unsafe {
        asm!("ld.shared.u8 {value}, [{address}];", value = out(reg32) value,
            address = in(reg32) address, options(nostack))
    };
    value
}

/// `nvfp4_scaled_pair_bf16`: two E2M1 values (low nibble first) times one E4M3 scale,
/// multiplied in FP32 and rounded to BF16x2 (low half is the low nibble). Both factors are
/// exact in FP32 and every finite product is exact in BF16, so the rounding never changes
/// a value.
#[inline(always)]
pub(super) fn scaled_pair(code: u32, scale: u32) -> u32 {
    let pair: u32;
    // SAFETY: Register-only conversions; SM100a/SM120a provide the E2M1x2 form.
    unsafe {
        asm!("{{ .reg .b8 q0, q1, q2, q3; .reg .b32 halves, scale_halves;",
            ".reg .b16 low, high, scale_code, scale_low, scale_high;",
            ".reg .f32 x, y, multiplier;",
            "mov.b32 {{q0, q1, q2, q3}}, {code};",
            "cvt.rn.f16x2.e2m1x2 halves, q0;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 x, low;",
            "cvt.f32.f16 y, high;",
            "cvt.u16.u32 scale_code, {scale};",
            "cvt.rn.f16x2.e4m3x2 scale_halves, scale_code;",
            "mov.b32 {{scale_low, scale_high}}, scale_halves;",
            "cvt.f32.f16 multiplier, scale_low;",
            "mul.rn.f32 x, x, multiplier;",
            "mul.rn.f32 y, y, multiplier;",
            "cvt.rn.bf16x2.f32 {pair}, y, x; }}",
            code = in(reg32) code, scale = in(reg32) scale, pair = out(reg32) pair,
            options(pure, nomem, nostack))
    };
    pair
}
