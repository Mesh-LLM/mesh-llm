// SPDX-License-Identifier: Apache-2.0
// NInfer e31bc99b A8 fragment mapping, modified for Rust inline PTX and SM120.
use core::arch::asm;

#[inline(always)]
pub(crate) fn coordinates() -> (u32, u32, u32) {
    let (thread, block, shared): (u32, u32, u32);
    // SAFETY: Declares exactly one aligned static CTA scratch buffer.
    unsafe {
        asm!(
            ".shared .align 16 .b8 fp8_a8_tile[49152];",
            "mov.u32 {shared}, fp8_a8_tile;",
            "mov.u32 {thread}, %tid.x;", "mov.u32 {block}, %ctaid.x;",
            shared = out(reg32) shared, thread = out(reg32) thread,
            block = out(reg32) block, options(nostack),
        );
    }
    (thread, block, shared)
}

#[inline(always)]
pub(crate) fn barrier() {
    // SAFETY: Every CTA thread reaches barriers in the same order.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
pub(crate) fn wait(two_groups: bool) {
    // SAFETY: Uniform K loop; wait_group 0 drains the final outstanding copies.
    unsafe {
        if two_groups {
            asm!("cp.async.wait_group 1;", options(nostack));
        } else {
            asm!("cp.async.wait_group 0;", options(nostack));
        }
    }
}

#[inline(always)]
pub(crate) const fn swizzle(row: u32, byte: u32) -> u32 {
    ((byte / 16) ^ (row & 7)) * 16 + (byte & 15)
}

pub(crate) struct Layout {
    pub lane: u32,
    pub warp_token: u32,
    pub warp_row: u32,
}

pub(crate) struct Fragments {
    pub a0: [u32; 4],
    pub a1: [u32; 4],
    pub b0: [u32; 2],
    pub b1: [u32; 2],
    pub b2: [u32; 2],
    pub b3: [u32; 2],
}

impl Layout {
    #[inline(always)]
    pub(crate) fn a<const TOKEN: u32>(&self, base: u32, step: u32) -> [u32; 4] {
        let matrix = self.lane >> 3;
        let row = self.warp_token * 32 + TOKEN * 16 + (self.lane & 7) + ((matrix & 1) * 8);
        let address = base + row * 128 + swizzle(row, step * 32 + (matrix >> 1) * 16);
        let (r0, r1, r2, r3): (u32, u32, u32, u32);
        // SAFETY: All 32 lanes load four aligned 8x8 matrices from a completed stage.
        unsafe {
            asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{address}];",
                r0 = out(reg32) r0, r1 = out(reg32) r1,
                r2 = out(reg32) r2, r3 = out(reg32) r3,
                address = in(reg32) address, options(nostack));
        }
        [r0, r1, r2, r3]
    }

    #[inline(always)]
    fn b<const ROW: u32>(&self, base: u32, step: u32) -> [u32; 2] {
        let row = self.warp_row * 32 + ROW * 8 + (self.lane & 7);
        let address = base + row * 128 + swizzle(row, step * 32 + ((self.lane >> 3) & 1) * 16);
        let (r0, r1): (u32, u32);
        // SAFETY: All lanes execute x2; lanes 0..15 provide the two aligned matrices.
        unsafe {
            asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{r0}, {r1}}}, [{address}];",
                r0 = out(reg32) r0, r1 = out(reg32) r1,
                address = in(reg32) address, options(nostack));
        }
        [r0, r1]
    }

    #[inline(always)]
    pub(crate) fn load(&self, activation: u32, weight: u32, step: u32) -> Fragments {
        Fragments {
            a0: self.a::<0>(activation, step), a1: self.a::<1>(activation, step),
            b0: self.b::<0>(weight, step), b1: self.b::<1>(weight, step),
            b2: self.b::<2>(weight, step), b3: self.b::<3>(weight, step),
        }
    }
}

#[inline(always)]
pub(crate) fn mma(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = c;
    // SAFETY: Complete warp executes the SM120 E4M3 m16n8k32 mapping.
    unsafe {
        asm!(
            "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32 ",
            "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, ",
            "{{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1],
            a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack),
        );
    }
    [d0, d1, d2, d3]
}

/// `mma` through `kind::mxf8f6f4.block_scale.scale_vec::1X` with UE8M0 scale byte 0x7F
/// (2^0 = 1) on both operands: same m16n8k32 A/B fragment registers as `mma`, so the
/// caller's `ldmatrix` mapping is unchanged. Opt-in (`MESH_SPECIALIZE_FP8_MMA=mxf8f6f4`).
#[inline(always)]
pub(crate) fn mma_mxf8(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = c;
    // SAFETY: Complete warp executes the SM120a block-scaled E4M3 m16n8k32 MMA. The braced
    // block scopes the scale register, set to four UE8M0 bytes of 0x7F, so whichever byte
    // and thread selector `{0, 0}` picks the scale is exactly 1.0.
    unsafe {
        asm!(
            "{{ .reg .b32 unit; mov.b32 unit, 0x7f7f7f7f;",
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 ",
            "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, ",
            "{{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}}, unit, {{0, 0}}, unit, {{0, 0}}; }}",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1],
            a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack),
        );
    }
    [d0, d1, d2, d3]
}
