//! Draft FC reads the two halves of the logical concatenation directly.
use super::super::Operands;
use super::{ptx, run_fc};

/// Same arithmetic and output map as `native_mtp_q8_fc_mma`.
///
/// # Safety
/// Grid `[80, ceil(tokens/128), 1]`, block `[256, 1, 1]`, tokens in `1..=2048`.
/// Same complete aligned FC weight planes as the contiguous entry. The two
/// input planes and the distinct output plane are each `[tokens, 5120]` BF16.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_q8_fc_mma_split_input(
    codes: *const u8,
    scales: *const u16,
    embedding: *const u16,
    output: *mut u16,
    hidden: *const u16,
    tokens: u32,
) {
    let operands = Operands {
        codes,
        scales,
        input: embedding,
        output,
        tokens: ptx::widen(tokens),
    };
    // SAFETY: Both aligned input halves have the same row extent, and the
    // activation-plane boundary falls between complete K64 tiles.
    unsafe { run_fc(&operands, Some(hidden)) }
}
