//! Private small-row candidate; parent registration and selector default remain off.
use super::fp8_a16_decode::{
    bf16_rn, chain_total, load_scale, mainloop, warp_reduce_sum, warp_rows,
};

#[path = "fp8_mlp_verify_fused/arithmetic.rs"]
mod arithmetic;
use arithmetic::{decode_bf16, encode_bf16, multiply_rn, token_index};

/// Fuse two original T1 projections with the unfused MLP activation boundaries.
///
/// # Safety
/// Launch grid `[n.div_ceil(16), rows, 1]`, block `[256, 1, 1]`, dynamic shared 0.
/// `rows` is 2..=5, `n` is 1..=32768, `k` is 256..=32768 divisible by 256.
/// `input` is token-major `[rows,k]`, initialized finite BF16, 16-byte aligned.
/// Both code planes are full row-major `[n,k]`, initialized finite E4M3FN,
/// 8-byte aligned; each scale plane is `[n]`, initialized finite signed BF16.
/// `output`/`activated_output` each cover `rows*n` writable u16 elements;
/// `silu_output`/`unrounded_output` each cover `rows*n` writable f32 elements.
/// All four outputs are token-major `[rows,n]`, nonnull, pairwise disjoint,
/// disjoint from every input, and aligned to their element type. Scales are
/// 2-byte aligned. Input spans stay immutable and all spans stay allocated
/// through kernel completion and any graph replay. Each extent fits usize.
/// Parent must reject nonfinite/overflowed projection and activation results
/// before accepting output. This entry has no device status or nullable outputs.
/// The T1 reduction differs from rows2..4 SIMT and rows5 sliced verify.
#[unsafe(no_mangle)]
#[expect(clippy::too_many_arguments, reason = "frozen ordered device ABI")]
pub unsafe extern "ptx-kernel" fn fp8_mlp_verify_fused(
    input: *const u16,
    gate_codes: *const u8,
    gate_scales: *const u16,
    up_codes: *const u8,
    up_scales: *const u16,
    output: *mut u16,
    silu_output: *mut f32,
    activated_output: *mut u16,
    unrounded_output: *mut f32,
    n: u32,
    k: u32,
    rows: u32,
) {
    let token = token_index();
    if token >= rows {
        return;
    }
    let Some(warp) = warp_rows(n) else {
        return;
    };
    // SAFETY: token < rows, K bounded; token*K stays inside the immutable input
    // allocation. K*2 is divisible by 512, preserving 16-byte vector alignment.
    let token_input = unsafe { input.add((token * k) as usize) };
    // SAFETY: Full [N,K] codes and token's [K] input meet original mainloop
    // extents/alignment. Entire warp executes; helper clamps the second tail row.
    let gate = unsafe { mainloop(token_input, gate_codes, &warp, k) };
    // SAFETY: The same full-warp and live-span guarantees hold for up_codes.
    let up = unsafe { mainloop(token_input, up_codes, &warp, k) };
    for slot in 0..2 {
        let channel = warp.rows[slot];
        let gate_total = warp_reduce_sum(chain_total(gate[slot]));
        let up_total = warp_reduce_sum(chain_total(up[slot]));
        if warp.lane == 0 && channel < warp.n {
            // SAFETY: channel < N; each scale address is 2-byte aligned,
            // initialized, immutable, and live through completion by contract.
            let gate_scale = unsafe { load_scale(gate_scales.add(channel)) };
            // SAFETY: Same [N] extent, alignment, and lifetime for up scales.
            let up_scale = unsafe { load_scale(up_scales.add(channel)) };
            let gate_value = decode_bf16(bf16_rn(multiply_rn(gate_total, gate_scale)));
            let up_value = decode_bf16(bf16_rn(multiply_rn(up_total, up_scale)));
            let silu = super::silu::silu(gate_value);
            let activated = encode_bf16(silu);
            let product = multiply_rn(decode_bf16(activated), up_value);
            let index = token as usize * warp.n + channel;
            // SAFETY: Lane0 uniquely owns (token,channel); four disjoint live
            // allocations cover rows*N with element alignment. No output read.
            unsafe {
                output.add(index).write(encode_bf16(product));
                silu_output.add(index).write(silu);
                activated_output.add(index).write(activated);
                unrounded_output.add(index).write(product);
            }
        }
    }
}
