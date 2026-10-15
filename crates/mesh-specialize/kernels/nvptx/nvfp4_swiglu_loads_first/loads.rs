use core::arch::asm;

#[derive(Clone, Copy)]
pub(super) struct Row {
    pub codes: *const u8,
    pub scale: *const u8,
    pub inverse: f32,
}

pub(super) struct Phase {
    pub scales: [u32; 2],
    pub codes: [[u32; 2]; 2],
    pub pairs: [u32; 8],
}

#[inline(always)]
pub(super) fn coordinates() -> (u32, u32) {
    let thread: u32;
    let block: u32;
    // SAFETY: Register-only thread and CTA identifiers.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {block}, %ctaid.x;",
            thread = out(reg32) thread, block = out(reg32) block,
            options(pure, nomem, nostack));
    }
    (thread, block)
}

#[inline(always)]
pub(super) const fn scale_offset(row: usize, group: usize, width: usize) -> usize {
    ((row / 128) * (width / 64) + group / 4) * 512
        + (row % 32) * 16 + ((row % 128) / 32) * 4 + group % 4
}

#[inline(always)]
pub(super) unsafe fn phase(rows: [Row; 2], input: *const u16, index: usize) -> Phase {
    let gate_scale: u32;
    let up_scale: u32;
    let (gate_low, gate_high, up_low, up_high): (u32, u32, u32, u32);
    let (pair0, pair1, pair2, pair3, pair4, pair5, pair6, pair7):
        (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: Caller proves this lane's complete 16-value slice is within K.
    // Row bases preserve code alignment; input is aligned to 16 bytes.
    // Deliberately not pure: both phases' loads must precede ordered arithmetic.
    unsafe {
        asm!(
            "ld.global.nc.u8 {gate_scale}, [{gs}];",
            "ld.global.nc.u8 {up_scale}, [{us}];",
            "ld.global.nc.v2.u32 {{{gate_low}, {gate_high}}}, [{gc}];",
            "ld.global.nc.v2.u32 {{{up_low}, {up_high}}}, [{uc}];",
            "ld.global.v4.u32 {{{pair0}, {pair1}, {pair2}, {pair3}}}, [{input}];",
            "ld.global.v4.u32 {{{pair4}, {pair5}, {pair6}, {pair7}}}, [{input}+16];",
            gs = in(reg64) rows[0].scale.wrapping_add(index * 4096),
            us = in(reg64) rows[1].scale.wrapping_add(index * 4096),
            gc = in(reg64) rows[0].codes.wrapping_add(index * 256),
            uc = in(reg64) rows[1].codes.wrapping_add(index * 256),
            input = in(reg64) input.wrapping_add(index * 512),
            gate_scale = out(reg32) gate_scale, up_scale = out(reg32) up_scale,
            gate_low = out(reg32) gate_low, gate_high = out(reg32) gate_high,
            up_low = out(reg32) up_low, up_high = out(reg32) up_high,
            pair0 = out(reg32) pair0, pair1 = out(reg32) pair1,
            pair2 = out(reg32) pair2, pair3 = out(reg32) pair3,
            pair4 = out(reg32) pair4, pair5 = out(reg32) pair5,
            pair6 = out(reg32) pair6, pair7 = out(reg32) pair7,
            options(readonly, nostack),
        );
    }
    Phase {
        scales: [gate_scale, up_scale],
        codes: [[gate_low, gate_high], [up_low, up_high]],
        pairs: [pair0, pair1, pair2, pair3, pair4, pair5, pair6, pair7],
    }
}
