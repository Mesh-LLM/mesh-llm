use core::arch::asm;

#[inline(always)]
pub(super) fn widen(value: u32) -> usize {
    let result: usize;
    // SAFETY: NVPTX64 pointer-sized integer widening is exact.
    unsafe {
        asm!("cvt.u64.u32 {result}, {value};", result = out(reg64) result,
        value = in(reg32) value, options(nomem, nostack))
    };
    result
}

#[inline(always)]
pub(super) fn coordinates() -> (usize, usize, usize) {
    let (thread, block, window): (u32, u32, u32);
    // SAFETY: Read-only special-register access.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {block}, %ctaid.x;",
        "mov.u32 {window}, %ctaid.y;", thread = out(reg32) thread,
        block = out(reg32) block, window = out(reg32) window, options(nomem, nostack))
    };
    (widen(thread), widen(block), widen(window))
}

#[inline(always)]
pub(super) fn base() -> usize {
    let address: usize;
    // SAFETY: One aligned CTA-local allocation, exclusively indexed by this kernel.
    unsafe {
        asm!("{{ .shared .align 16 .b8 fc_r64t128[10496];",
        "mov.u64 {address}, fc_r64t128; }}", address = out(reg64) address, options(nostack))
    };
    address
}

#[inline(always)]
pub(super) fn barrier() {
    // SAFETY: Every thread executes both barriers in each uniform staging iteration.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
pub(super) fn base_k64() -> usize {
    let address: usize;
    // SAFETY: Two aligned, disjoint 10496-byte G32 slots belong to this CTA.
    unsafe {
        asm!("{{ .shared .align 16 .b8 fc_r64t128_k64[20992];",
        "mov.u64 {address}, fc_r64t128_k64; }}", address = out(reg64) address, options(nostack))
    };
    address
}

#[inline(always)]
pub(super) fn store_byte(address: usize, value: u8) {
    // SAFETY: Unique loader owns this in-bounds shared byte until the next barrier.
    unsafe {
        asm!("st.shared.u8 [{address}], {value};", address = in(reg64) address,
        value = in(reg16) u16::from(value), options(nostack))
    };
}

#[inline(always)]
pub(super) fn store_half(address: usize, value: u16) {
    // SAFETY: Unique loader owns this aligned shared word until the next barrier.
    unsafe {
        asm!("st.shared.u16 [{address}], {value};", address = in(reg64) address,
        value = in(reg16) value, options(nostack))
    };
}

#[inline(always)]
pub(super) fn store_f32(address: usize, value: f32) {
    // SAFETY: Unique row loader owns this aligned scale slot.
    unsafe {
        asm!("st.shared.f32 [{address}], {value};", address = in(reg64) address,
        value = in(reg32) value, options(nostack))
    };
}

#[inline(always)]
pub(super) fn load_word(address: usize) -> u32 {
    let value: u32;
    // SAFETY: Aligned initialized shared pair, visible after the staging barrier.
    unsafe {
        asm!("ld.shared.u32 {value}, [{address}];", address = in(reg64) address,
        value = out(reg32) value, options(nostack))
    };
    value
}

#[inline(always)]
pub(super) fn load_f32(address: usize) -> f32 {
    let value: f32;
    // SAFETY: Aligned initialized row scale after the staging barrier.
    unsafe {
        asm!("ld.shared.f32 {value}, [{address}];", address = in(reg64) address,
        value = out(reg32) value, options(nostack))
    };
    value
}

#[inline(always)]
pub(super) fn signed_pair(address: usize) -> u32 {
    let pair: u32;
    // SAFETY: Initialized aligned code pair; signed bytes including -128 are BF16-exact.
    unsafe {
        asm!("{{ .reg .b32 bits, lo, hi; .reg .f32 flo, fhi; .reg .b16 blo, bhi;",
        "ld.shared.u16 bits, [{address}];",
        "shl.b32 lo, bits, 24; shr.s32 lo, lo, 24;",
        "shl.b32 hi, bits, 16; shr.s32 hi, hi, 24;",
        "cvt.rn.f32.s32 flo, lo; cvt.rn.f32.s32 fhi, hi;",
        "cvt.rn.bf16.f32 blo, flo; cvt.rn.bf16.f32 bhi, fhi;",
        "mov.b32 {pair}, {{blo, bhi}}; }}", address = in(reg64) address,
        pair = out(reg32) pair, options(nostack))
    };
    pair
}

#[inline(always)]
pub(super) fn mma(weights: [u32; 4], input: [u32; 2], dot: [f32; 4]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = dot;
    // SAFETY: Full warp uses m16n8k16 row.col BF16 register fragments.
    unsafe {
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}},",
        "{{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
        d0 = inout(reg32) d0, d1 = inout(reg32) d1, d2 = inout(reg32) d2, d3 = inout(reg32) d3,
        a0 = in(reg32) weights[0], a1 = in(reg32) weights[1],
        a2 = in(reg32) weights[2], a3 = in(reg32) weights[3],
        b0 = in(reg32) input[0], b1 = in(reg32) input[1], options(nomem, nostack))
    };
    [d0, d1, d2, d3]
}

#[inline(always)]
pub(super) fn half(bits: u16) -> f32 {
    let value: f32;
    // SAFETY: Register-only IEEE FP16 decoding, including signed scales.
    unsafe {
        asm!("cvt.f32.f16 {value}, {bits};", value = out(reg32) value,
        bits = in(reg16) bits, options(nomem, nostack))
    };
    value
}

#[inline(always)]
pub(super) fn fma(dot: f32, scale: f32, accumulator: f32) -> f32 {
    let value: f32;
    // SAFETY: Register-only explicit FP32 RNE fused group scaling and accumulation.
    unsafe {
        asm!("fma.rn.f32 {value}, {dot}, {scale}, {accumulator};",
        value = out(reg32) value, dot = in(reg32) dot, scale = in(reg32) scale,
        accumulator = in(reg32) accumulator, options(nomem, nostack))
    };
    value
}

#[inline(always)]
pub(super) fn bf16(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Register-only RNE final output conversion.
    unsafe {
        asm!("cvt.rn.bf16.f32 {bits}, {value};", bits = out(reg16) bits,
        value = in(reg32) value, options(nomem, nostack))
    };
    bits
}
