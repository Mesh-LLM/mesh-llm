// SPDX-License-Identifier: Apache-2.0
// NInfer contributors, pin e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d
// (src/ops/common/mma.cuh, src/ops/common/memory.cuh, fp8_a16_codec.cuh).
// Modification notice: Rust inline-PTX wrappers for the FP8 A16 sliced-K head port.
use core::arch::asm;

/// Static shared bytes: `Fp8A16SlicedKMmaSchedule<16, 8, 1>::kSharedBytes`.
pub(super) const SHARED_BYTES: u32 = 32_768;

#[inline(always)]
pub(super) fn coordinates() -> (u32, u32) {
    let thread: u32;
    let block: u32;
    // SAFETY: Register-only reads of the thread and CTA identifiers.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {block}, %ctaid.x;",
            thread = out(reg32) thread, block = out(reg32) block,
            options(pure, nomem, nostack))
    };
    (thread, block)
}

/// CTA-local union of code/activation staging and the split-K partial plane.
#[inline(always)]
pub(super) fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: One aligned CTA-local allocation; the kernel calls this exactly once.
    unsafe {
        asm!("{{ .shared .align 16 .b8 fp8_a16_head_mma_tile[{bytes}];",
            "mov.u32 {base}, fp8_a16_head_mma_tile; }}",
            bytes = const SHARED_BYTES, base = out(reg32) base, options(nostack))
    };
    base
}

#[inline(always)]
pub(super) fn barrier() {
    // SAFETY: All 512 threads reach every CTA barrier uniformly.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
pub(super) fn commit() {
    // SAFETY: Commits the issuing thread's outstanding asynchronous copies.
    unsafe { asm!("cp.async.commit_group;", options(nostack)) };
}

/// `cp_wait<0>()`: one stage, so every wait drains all committed groups.
#[inline(always)]
pub(super) fn wait_all() {
    // SAFETY: Waits for the issuing thread's committed copies.
    unsafe { asm!("cp.async.wait_group 0;", options(nostack)) };
}

/// `cp_async<16, Cache::cg>` for weight codes from `base + offset` bytes.
#[inline(always)]
pub(super) unsafe fn copy_cg(destination: u32, base: *const u8, offset: u64) {
    // SAFETY: Caller supplies a 16-byte aligned shared slot and readable global span.
    unsafe {
        asm!("{{ .reg .b64 generic, global; add.s64 generic, {base}, {offset};",
            "cvta.to.global.u64 global, generic;",
            "cp.async.cg.shared.global [{destination}], [global], 16; }}",
            destination = in(reg32) destination, base = in(reg64) base,
            offset = in(reg64) offset, options(nostack))
    };
}

/// `cp_async_zfill<16, Cache::ca>` for activations from `base + offset` bytes;
/// `bytes` is 16 or 0.
#[inline(always)]
pub(super) unsafe fn copy_ca_fill(destination: u32, base: *const u16, offset: u64, bytes: u32) {
    // SAFETY: Caller supplies a 16-byte aligned shared slot and a valid aligned
    // global source; zero source bytes zero-fill the whole 16-byte slot.
    unsafe {
        asm!("{{ .reg .b64 generic, global; add.s64 generic, {base}, {offset};",
            "cvta.to.global.u64 global, generic;",
            "cp.async.ca.shared.global [{destination}], [global], 16, {bytes}; }}",
            destination = in(reg32) destination, base = in(reg64) base,
            offset = in(reg64) offset, bytes = in(reg32) bytes, options(nostack))
    };
}

/// Two adjacent staged E4M3 codes as the low 16 bits.
#[inline(always)]
pub(super) fn code_pair(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Aligned staged code pair inside this CTA's tile after the copy barrier.
    unsafe {
        asm!("ld.shared.u16 {value}, [{address}];", value = out(reg32) value,
            address = in(reg32) address, options(nostack))
    };
    value
}

/// `fp8_e4m3x2_to_bf16x2_bits`: E4M3x2 -> FP16x2 -> BF16x2, low byte to low half.
/// Every finite E4M3 value is exact in FP16, FP32 and BF16.
#[inline(always)]
pub(super) fn widen_pair(bits: u32) -> u32 {
    let pair: u32;
    // SAFETY: Register-only conversions; SM89+ provides cvt.f16x2.e4m3x2.
    unsafe {
        asm!("{{ .reg .b16 codes, low, high; .reg .b32 halves; .reg .f32 flo, fhi;",
            "cvt.u16.u32 codes, {bits};",
            "cvt.rn.f16x2.e4m3x2 halves, codes;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 flo, low;",
            "cvt.f32.f16 fhi, high;",
            "cvt.rn.bf16x2.f32 {pair}, fhi, flo; }}",
            bits = in(reg32) bits, pair = out(reg32) pair, options(pure, nomem, nostack))
    };
    pair
}

#[inline(always)]
pub(super) fn matrix(address: u32) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: Full warp participates with aligned swizzled shared BF16 row addresses.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{low}, {high}}}, [{address}];",
            low = out(reg32) low, high = out(reg32) high, address = in(reg32) address,
            options(nostack))
    };
    [low, high]
}

#[inline(always)]
pub(super) fn mma(a: [u32; 4], b: [u32; 2], d: [f32; 4]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = d;
    // SAFETY: Full warp executes the upstream row.col BF16 fragment mapping.
    unsafe {
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ",
            "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, ",
            "{{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1], a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack))
    };
    [d0, d1, d2, d3]
}

/// Odd warps publish their fragment, then every thread meets one unconditional barrier.
/// The predicate keeps the barrier out of divergent control flow.
#[inline(always)]
pub(super) fn store_odd_partial_barrier(address: u32, warp: u32, acc: [f32; 4]) {
    // SAFETY: Each odd-warp lane owns its aligned 16-byte slot; all threads reach the barrier.
    unsafe {
        asm!("{{ .reg .b32 parity; .reg .pred odd;",
            "and.b32 parity, {warp}, 1; setp.ne.u32 odd, parity, 0;",
            "@odd st.shared.v4.f32 [{address}], {{{d0}, {d1}, {d2}, {d3}}};",
            "bar.sync 0; }}",
            address = in(reg32) address, warp = in(reg32) warp,
            d0 = in(reg32) acc[0], d1 = in(reg32) acc[1],
            d2 = in(reg32) acc[2], d3 = in(reg32) acc[3], options(nostack))
    };
}

#[inline(always)]
pub(super) fn store_partial(address: u32, d: [f32; 4]) {
    // SAFETY: Each lane owns its aligned 16-byte fragment during this reduction phase.
    unsafe {
        asm!("st.shared.v4.f32 [{address}], {{{d0}, {d1}, {d2}, {d3}}};",
            address = in(reg32) address, d0 = in(reg32) d[0], d1 = in(reg32) d[1],
            d2 = in(reg32) d[2], d3 = in(reg32) d[3], options(nostack))
    };
}

#[inline(always)]
pub(super) fn partial(address: u32) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    // SAFETY: Aligned initialized fragment after the corresponding CTA barrier.
    unsafe {
        asm!("ld.shared.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [{address}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            address = in(reg32) address, options(nostack))
    };
    [d0, d1, d2, d3]
}

#[inline(always)]
fn add(left: f32, right: f32) -> f32 {
    let value: f32;
    // SAFETY: Register-only round-to-nearest FP32 addition.
    unsafe {
        asm!("add.rn.f32 {value}, {left}, {right};", value = out(reg32) value,
            left = in(reg32) left, right = in(reg32) right, options(pure, nomem, nostack))
    };
    value
}

/// `accumulator.{x,y,z,w} += partner.{x,y,z,w}`, constant indices only.
#[inline(always)]
pub(super) fn add4(left: [f32; 4], right: [f32; 4]) -> [f32; 4] {
    [
        add(left[0], right[0]),
        add(left[1], right[1]),
        add(left[2], right[2]),
        add(left[3], right[3]),
    ]
}

#[inline(always)]
pub(super) fn mul(left: f32, right: f32) -> f32 {
    let value: f32;
    // SAFETY: Register-only round-to-nearest FP32 multiplication.
    unsafe {
        asm!("mul.rn.f32 {value}, {left}, {right};", value = out(reg32) value,
            left = in(reg32) left, right = in(reg32) right, options(pure, nomem, nostack))
    };
    value
}

/// Raw BF16 row-scale bits at `base + offset` bytes, zero-extended.
#[inline(always)]
pub(super) unsafe fn scale_bits(base: *const u16, offset: u64) -> u32 {
    let bits: u32;
    // SAFETY: Caller supplies one aligned readable immutable BF16 scale.
    unsafe {
        asm!("{{ .reg .b64 generic, global; add.s64 generic, {base}, {offset};",
            "cvta.to.global.u64 global, generic;",
            "ld.global.nc.u16 {bits}, [global]; }}",
            bits = out(reg32) bits, base = in(reg64) base, offset = in(reg64) offset,
            options(readonly, nostack))
    };
    bits
}

#[inline(always)]
pub(super) fn shuffle(value: u32, lane: u32) -> u32 {
    let result: u32;
    // SAFETY: All 32 lanes of warp zero participate, including lanes with no scale load.
    unsafe {
        asm!("shfl.sync.idx.b32 {result}, {value}, {lane}, 0x1f, 0xffffffff;",
            result = out(reg32) result, value = in(reg32) value, lane = in(reg32) lane,
            options(nomem, nostack))
    };
    result
}

/// `__float2bfloat16_rn(value)` stored at `base + offset` bytes.
#[inline(always)]
pub(super) unsafe fn store_bf16(base: *mut u16, offset: u64, value: f32) {
    // SAFETY: Caller owns this aligned writable BF16 output element.
    unsafe {
        asm!("{{ .reg .b16 bits; .reg .b64 generic, global;",
            "add.s64 generic, {base}, {offset}; cvta.to.global.u64 global, generic;",
            "cvt.rn.bf16.f32 bits, {value};",
            "st.global.b16 [global], bits; }}",
            base = in(reg64) base, offset = in(reg64) offset, value = in(reg32) value,
            options(nostack))
    };
}

/// FP32 store at `base + offset` bytes.
#[inline(always)]
pub(super) unsafe fn store_f32(base: *mut f32, offset: u64, value: f32) {
    // SAFETY: Caller owns this aligned writable FP32 output element.
    unsafe {
        asm!("{{ .reg .b64 generic, global;",
            "add.s64 generic, {base}, {offset}; cvta.to.global.u64 global, generic;",
            "st.global.f32 [global], {value}; }}",
            base = in(reg64) base, offset = in(reg64) offset, value = in(reg32) value,
            options(nostack))
    };
}
