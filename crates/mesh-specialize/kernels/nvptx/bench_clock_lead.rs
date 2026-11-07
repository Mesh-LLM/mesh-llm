//! Benchmark-only clock-ramp lead, outside model timing.
use core::arch::asm;

#[inline(always)]
fn globaltimer() -> u64 {
    let value: u64;
    // SAFETY: Reads the device nanosecond timer; no memory or stack access.
    // Deliberately not pure: every loop iteration must read the timer again.
    unsafe { asm!("mov.u64 {}, %globaltimer;", out(reg64) value, options(nomem, nostack)) };
    value
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bench_clock_lead_spin(duration_ns: u64) {
    let start = globaltimer();
    while globaltimer().wrapping_sub(start) < duration_ns {}
}
