//! PTX 8.0 grid dependency control, supported on sm_90 and newer.
use core::arch::asm;

/// Order dependent global reads after all prerequisite grids complete and flush.
#[inline(always)]
pub(super) fn wait() {
    // SAFETY: Called before dependent memory access in an audited entry. The
    // memory clobber is intentional: neither Rust nor LLVM may hoist reads.
    unsafe { asm!("griddepcontrol.wait;", options(nostack)) };
}

/// Each thread reaches this after its final global store. Exiting threads also
/// implicitly trigger; this is not a publication fence for downstream readers.
#[inline(always)]
pub(super) fn launch_dependents() {
    // SAFETY: Successors must wait for completion before reading outputs. No
    // assumption of concurrent scheduling or inter-grid forward progress is made.
    unsafe { asm!("griddepcontrol.launch_dependents;", options(nostack)) };
}
