use core::arch::asm;

#[inline(always)]
pub(super) unsafe fn codes(pointer: *const u8) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: Caller supplies eight readable immutable bytes at 8-byte alignment.
    unsafe {
        asm!(
            "ld.global.nc.v2.u32 {{{low}, {high}}}, [{pointer}];",
            low = out(reg32) low,
            high = out(reg32) high,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [low, high]
}

#[inline(always)]
pub(super) unsafe fn activations(pointer: *const u16) -> [u32; 4] {
    let first: u32;
    let second: u32;
    let third: u32;
    let fourth: u32;
    // SAFETY: Caller supplies eight readable BF16 elements at 16-byte alignment.
    unsafe {
        asm!(
            "ld.global.v4.u32 {{{first}, {second}, {third}, {fourth}}}, [{pointer}];",
            first = out(reg32) first,
            second = out(reg32) second,
            third = out(reg32) third,
            fourth = out(reg32) fourth,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [first, second, third, fourth]
}

#[inline(always)]
pub(super) fn iterations() -> u32 {
    let result: u32;
    // SAFETY: Register-only move hides the static count from LLVM's unroller.
    unsafe {
        asm!(
            "mov.u32 {result}, {count};",
            result = out(reg32) result,
            count = in(reg32) 17_u32,
            options(pure, nomem, nostack),
        )
    };
    result
}
