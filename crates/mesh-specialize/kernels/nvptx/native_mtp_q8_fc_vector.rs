// SPDX-License-Identifier: Apache-2.0
// Derived from the Rust R64T128 FC port beside this file. Its NInfer source
// attribution and pinned arithmetic reference apply. Modification: aligned
// vector staging and constant-index fragment consumption and stores.
//! Inactive R64T128 K64 candidate, exposed only by the operator diagnostic.
use core::arch::asm;

const SLOT: usize = 10496;

struct Operands {
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    output: *mut u16,
    tokens: usize,
}

struct Tile {
    shared: usize,
    row0: usize,
    token0: usize,
    thread: usize,
}

struct Accumulators {
    f0: [f32; 4],
    f1: [f32; 4],
    f2: [f32; 4],
    f3: [f32; 4],
    f4: [f32; 4],
    f5: [f32; 4],
    f6: [f32; 4],
    f7: [f32; 4],
}

#[inline(always)]
fn widen(value: u32) -> usize {
    let result: usize;
    // SAFETY: Register-only exact widening on NVPTX64, no memory or validity risk.
    unsafe {
        asm!("cvt.u64.u32 {result}, {value};", result = out(reg64) result,
            value = in(reg32) value, options(nomem, nostack))
    };
    result
}

#[inline(always)]
fn coordinates() -> (usize, usize, usize) {
    let (thread, block, window): (u32, u32, u32);
    // SAFETY: Read-only special registers; launch contract bounds all coordinates.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {window}, %ctaid.y;", thread = out(reg32) thread,
            block = out(reg32) block, window = out(reg32) window,
            options(nomem, nostack))
    };
    (widen(thread), widen(block), widen(window))
}

#[inline(always)]
fn shared_base() -> usize {
    let address: usize;
    // SAFETY: Bounds/alignment: this entry owns one CTA-local 16-aligned allocation.
    unsafe {
        asm!("{{ .shared .align 16 .b8 fc_vector_k64[20992];",
            "mov.u64 {address}, fc_vector_k64; }}", address = out(reg64) address,
            options(nostack))
    };
    address
}

#[inline(always)]
fn barrier() {
    // SAFETY: Races: all 256 threads reach both barriers in every uniform pair.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
unsafe fn copy_vector(source: *const u8, destination: usize) {
    // SAFETY: Bounds/alignment/races: stage assigns a unique 16-aligned complete
    // vector in live global storage and a disjoint shared vector to this thread.
    unsafe {
        asm!("{{ .reg .b32 v0, v1, v2, v3;",
            "ld.global.v4.b32 {{v0, v1, v2, v3}}, [{source}];",
            "st.shared.v4.b32 [{destination}], {{v0, v1, v2, v3}}; }}",
            source = in(reg64) source, destination = in(reg64) destination,
            options(nostack))
    };
}

#[inline(always)]
fn zero_vector(destination: usize) {
    // SAFETY: Bounds/alignment/races: stage owns this aligned shared vector;
    // all four words are initialized even when the corresponding token is absent.
    unsafe {
        asm!("st.shared.v4.b32 [{destination}], {{0, 0, 0, 0}};",
            destination = in(reg64) destination, options(nostack))
    };
}

#[inline(always)]
unsafe fn stage(tile: &Tile, operands: &Operands, group: usize) {
    // 128 vectors cover 64 rows of 32 signed code bytes, without a row crossing.
    if tile.thread < 128 {
        let row = tile.thread / 2;
        let k = group * 32 + tile.thread % 2 * 16;
        // SAFETY: Bounds/alignment: row <64, k <=10224; complete code plane,
        // 16-aligned base and 10240-byte row stride satisfy the vector contract.
        unsafe {
            copy_vector(
                operands.codes.add((tile.row0 + row) * 10240 + k),
                tile.shared + tile.thread * 16,
            )
        };
    }
    if tile.thread < 64 {
        // SAFETY: Bounds/alignment: one initialized FP16 scale per row/group;
        // caller supplies two-byte alignment and 320 scales per complete row.
        let bits = unsafe {
            operands
                .scales
                .add((tile.row0 + tile.thread) * 320 + group)
                .read()
        };
        let value: f32;
        // SAFETY: Register-only exact FP16 decoding; caller guarantees finite scales.
        unsafe {
            asm!("cvt.f32.f16 {value}, {bits};", value = out(reg32) value,
                bits = in(reg16) bits, options(nomem, nostack))
        };
        let address = tile.shared + 10240 + tile.thread * 4;
        // SAFETY: Bounds/alignment/races: unique row writer in 256-byte scale region.
        unsafe {
            asm!("st.shared.f32 [{address}], {value};", address = in(reg64) address,
                value = in(reg32) value, options(nostack))
        };
    }
    // 512 vectors cover 128 tokens of 32 BF16 words. Each vector stays in a token.
    let mut vector = tile.thread;
    while vector < 512 {
        let token = tile.token0 + vector / 4;
        let destination = tile.shared + 2048 + vector * 16;
        if token < operands.tokens {
            // SAFETY: Bounds/alignment: mask precedes pointer formation and load;
            // eight BF16 values fit in the live token, no padded tokens are read.
            unsafe {
                copy_vector(
                    operands
                        .input
                        .add(token * 10240 + group * 32 + vector % 4 * 8)
                        .cast(),
                    destination,
                )
            };
        } else {
            zero_vector(destination);
        }
        vector += 256;
    }
}

#[inline(always)]
fn load_word(address: usize) -> u32 {
    let value: u32;
    // SAFETY: Bounds/alignment/initialization: consume reads staged aligned BF16
    // pairs after the CTA barrier and before any slot overwrite.
    unsafe {
        asm!("ld.shared.u32 {value}, [{address}];", address = in(reg64) address,
            value = out(reg32) value, options(nostack))
    };
    value
}

#[inline(always)]
fn load_scale(address: usize) -> f32 {
    let value: f32;
    // SAFETY: Bounds/alignment/initialization: consume selects one staged row scale.
    unsafe {
        asm!("ld.shared.f32 {value}, [{address}];", address = in(reg64) address,
            value = out(reg32) value, options(nostack))
    };
    value
}

#[inline(always)]
fn signed_pair(address: usize) -> u32 {
    let pair: u32;
    // SAFETY: Bounds/alignment/initialization: consume selects an initialized code
    // pair after the barrier. Every signed i8, including -128, is BF16-exact.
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
fn mma(weights: [u32; 4], input: [u32; 2], dot: [f32; 4]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = dot;
    // SAFETY: Instruction contract: all lanes execute the same m16n8k16 row.col
    // BF16 instruction, with the unchanged old R64T128 register fragment mapping.
    unsafe {
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}},",
            "{{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) weights[0], a1 = in(reg32) weights[1],
            a2 = in(reg32) weights[2], a3 = in(reg32) weights[3],
            b0 = in(reg32) input[0], b1 = in(reg32) input[1], options(nomem, nostack))
    };
    [d0, d1, d2, d3]
}

#[inline(always)]
fn scale_fma(dot: f32, scale: f32, accumulator: f32) -> f32 {
    let value: f32;
    // SAFETY: Register-only explicit FP32 RNE scale FMA; no reassociation.
    unsafe {
        asm!("fma.rn.f32 {value}, {dot}, {scale}, {accumulator};",
            value = out(reg32) value, dot = in(reg32) dot,
            scale = in(reg32) scale, accumulator = in(reg32) accumulator,
            options(nomem, nostack))
    };
    value
}

#[inline(always)]
fn consume_fragment<const F: usize>(
    tile: &Tile,
    w0: [u32; 4],
    w1: [u32; 4],
    s0: f32,
    s1: f32,
    acc: [f32; 4],
) -> [f32; 4] {
    let lane = tile.thread % 32;
    let token = tile.thread / 32 % 2 * 64 + F * 8 + lane / 4;
    let address = tile.shared + 2048 + token * 64 + lane % 4 * 4;
    let dot = mma(w0, [load_word(address), load_word(address + 16)], [0.0; 4]);
    let dot = mma(w1, [load_word(address + 32), load_word(address + 48)], dot);
    [
        scale_fma(dot[0], s0, acc[0]),
        scale_fma(dot[1], s0, acc[1]),
        scale_fma(dot[2], s1, acc[2]),
        scale_fma(dot[3], s1, acc[3]),
    ]
}

#[inline(always)]
fn consume(tile: &Tile, acc: &mut Accumulators) {
    let lane = tile.thread % 32;
    let row = tile.thread / 32 / 2 * 16 + lane / 4;
    let address = tile.shared + row * 32 + lane % 4 * 2;
    let s0 = load_scale(tile.shared + 10240 + row * 4);
    let s1 = load_scale(tile.shared + 10240 + (row + 8) * 4);
    // Both K16 weight fragments are loaded/converted once per lane/G32.
    let w0 = [
        signed_pair(address),
        signed_pair(address + 256),
        signed_pair(address + 8),
        signed_pair(address + 264),
    ];
    let w1 = [
        signed_pair(address + 16),
        signed_pair(address + 272),
        signed_pair(address + 24),
        signed_pair(address + 280),
    ];
    acc.f0 = consume_fragment::<0>(tile, w0, w1, s0, s1, acc.f0);
    acc.f1 = consume_fragment::<1>(tile, w0, w1, s0, s1, acc.f1);
    acc.f2 = consume_fragment::<2>(tile, w0, w1, s0, s1, acc.f2);
    acc.f3 = consume_fragment::<3>(tile, w0, w1, s0, s1, acc.f3);
    acc.f4 = consume_fragment::<4>(tile, w0, w1, s0, s1, acc.f4);
    acc.f5 = consume_fragment::<5>(tile, w0, w1, s0, s1, acc.f5);
    acc.f6 = consume_fragment::<6>(tile, w0, w1, s0, s1, acc.f6);
    acc.f7 = consume_fragment::<7>(tile, w0, w1, s0, s1, acc.f7);
}

#[inline(always)]
unsafe fn store_component<const F: usize, const I: usize>(
    tile: &Tile,
    operands: &Operands,
    value: f32,
) {
    let lane = tile.thread % 32;
    let warp = tile.thread / 32;
    let token = tile.token0 + warp % 2 * 64 + F * 8 + lane % 4 * 2 + I % 2;
    let row = tile.row0 + warp / 2 * 16 + lane / 4 + I / 2 * 8;
    if token < operands.tokens {
        let bits: u16;
        // SAFETY: Register-only final BF16 RNE conversion, identical to old entry.
        unsafe {
            asm!("cvt.rn.bf16.f32 {bits}, {value};", bits = out(reg16) bits,
                value = in(reg32) value, options(nomem, nostack))
        };
        // SAFETY: Bounds/alignment/aliasing: launch contract supplies live output;
        // fragment map uniquely owns this word, mask precedes pointer formation.
        unsafe { operands.output.add(token * 5120 + row).write(bits) };
    }
}

#[inline(always)]
unsafe fn store_fragment<const F: usize>(tile: &Tile, operands: &Operands, acc: [f32; 4]) {
    // SAFETY: Each const component uses the unchanged bijective output map;
    // store_component masks live tokens and the launch contract covers all rows.
    unsafe {
        store_component::<F, 0>(tile, operands, acc[0]);
        store_component::<F, 1>(tile, operands, acc[1]);
        store_component::<F, 2>(tile, operands, acc[2]);
        store_component::<F, 3>(tile, operands, acc[3]);
    }
}

/// Vector-staged signed-G32 FC, two ordered groups per K64 iteration.
///
/// # Safety
/// NVPTX64 sm80+, grid [80,ceil(tokens/128),1], block [256,1,1], tokens=1..=2048.
/// Supply initialized, live, disjoint device-global planes: codes[5120,10240]
/// signed-i8 bits, scales[5120,320] FP16, input[tokens,10240] BF16, and writable
/// output[tokens,5120] BF16. Codes and input bases MUST be 16-byte aligned;
/// scales/output require two-byte alignment. No padding, repack or transpose.
/// Inputs/scales/intermediates must be finite; negative and zero scales are valid.
/// Static shared memory 20992 bytes, dynamic shared zero, no scratch. Caller
/// synchronizes plane lifetimes and excludes concurrent mutation/overlapping output.
/// Private instruction helpers rely on these device-only bounds and barriers.
///
/// # Testing
/// Source-only candidate. Miri cannot execute NVPTX assembly. Parent must compile,
/// bit-compare old R64T128, and run device memcheck/racecheck/synccheck before use.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_q8_fc_vector_k64(
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    output: *mut u16,
    tokens: u32,
) {
    let operands = Operands {
        codes,
        scales,
        input,
        output,
        tokens: widen(tokens),
    };
    let (thread, block, window) = coordinates();
    let tile = Tile {
        shared: shared_base(),
        row0: block * 64,
        token0: window * 128,
        thread,
    };
    let next = Tile {
        shared: tile.shared + SLOT,
        ..tile
    };
    let mut acc = Accumulators {
        f0: [0.0; 4],
        f1: [0.0; 4],
        f2: [0.0; 4],
        f3: [0.0; 4],
        f4: [0.0; 4],
        f5: [0.0; 4],
        f6: [0.0; 4],
        f7: [0.0; 4],
    };
    for pair in 0..160 {
        // SAFETY: Bounds/alignment/races: complete caller planes and disjoint
        // shared slots cover groups 2*pair and 2*pair+1, each with unique writers.
        unsafe {
            stage(&tile, &operands, pair * 2);
            stage(&next, &operands, pair * 2 + 1);
        }
        barrier();
        consume(&tile, &mut acc);
        consume(&next, &mut acc);
        barrier();
    }
    // SAFETY: Bounds/aliasing: all eight const fragments have disjoint outputs,
    // and each component masks tail tokens before forming a global pointer.
    unsafe {
        store_fragment::<0>(&tile, &operands, acc.f0);
        store_fragment::<1>(&tile, &operands, acc.f1);
        store_fragment::<2>(&tile, &operands, acc.f2);
        store_fragment::<3>(&tile, &operands, acc.f3);
        store_fragment::<4>(&tile, &operands, acc.f4);
        store_fragment::<5>(&tile, &operands, acc.f5);
        store_fragment::<6>(&tile, &operands, acc.f6);
        store_fragment::<7>(&tile, &operands, acc.f7);
    }
}
