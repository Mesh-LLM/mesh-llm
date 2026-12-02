#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

use core::arch::asm;

mod a16_verify;
mod attention_gate;
mod attention_gate_rows;
mod attention_online;
mod attention_prepare;
mod attention_prepare_rows;
mod attention_reduction;
mod attention_staged_fp64;
mod attention_unrolled_fp64;
mod attention_warp_fp64;
mod attn_prep_fused;
mod bench_clock_lead;
mod bf16_ab_decode_fp32;
mod bf16_ab_decode_fp64;
mod bf16_linear;
mod bf16_linear_decode;
mod bf16_linear_rounding;
mod causal_attention;
mod causal_conv4;
mod causal_conv4_ninfer;
mod embedding_norm;
mod embedding_norm_fp8;
mod embedding_norm_wide;
mod exponential;
mod exponential_probe;
mod exponential_unrolled;
mod fp8_a16_add_shared_tokens;
mod fp8_a16_add_token_rows;
mod fp8_a16_decode;
mod fp8_a16_gdn_conv;
mod fp8_a16_head;
mod fp8_a16_head_mma;
mod fp8_a16_linear_add;
mod fp8_a16_shared_tokens;
mod fp8_a16_token_rows;
mod fp8_a8_prefill;
mod fp8_a8_prefill_splitk;
mod fp8_a8_prefill_tma;
mod fp8_a8_prefill_tma_tiles;
mod fp8_a8_swiglu;
mod fp8_a8_swiglu_tma;
mod fp8_add_k17408_loads_first;
mod fp8_embedding_gather;
mod fp8_linear;
mod fp8_linear_exact;
mod fp8_linear_exact4;
mod fp8_linear_exact_vector16;
mod fp8_linear_rounding;
mod fp8_native_prefill;
mod fp8_pair_loads_first;
mod fp8_prefill_exact;
mod fp8_quantize;
mod fp8_quantize_rows;
mod fp8_quantize_rows_reciprocal;
mod fp8_swiglu_exact;
mod fp8_verify_exact;
mod gated_rms_norm;
mod gated_rms_norm_ninfer;
mod gated_rms_norm_rows;
mod gdn_canonical_conv;
mod gdn_chunked;
mod gdn_chunked_ninfer;
mod gdn_conv_loads_first;
mod gdn_gates_f32_params;
mod gdn_gating_ninfer;
mod gdn_gating_small_t;
mod gdn_norm_gating_ninfer;
mod gdn_prepare;
mod gdn_qk_norm_rows;
mod gdn_recurrent;
mod gdn_recurrent_ninfer;
mod gdn_verify_fp32_window;
mod gdn_verify_v2;
mod graph_position;
mod greedy_bf16;
mod grid_dependency;
mod kv_fp8;
mod logprob_math;
mod memory;
mod mtp_norm;
mod mtp_round_control;
mod norm_prefill;
mod norm_v2;
mod nvfp4_a16_linear_add;
mod nvfp4_a4_down_ninfer;
mod nvfp4_a4_linear_add;
mod nvfp4_a4_linear_add_tma;
mod nvfp4_a4_linear_add_tma128;
mod nvfp4_a4_small;
mod nvfp4_a4_swiglu;
mod nvfp4_a4_swiglu_tma;
mod nvfp4_gemm;
mod ordinary_mma;
mod prefill_fused_quant;
mod prefill_norm_rsqrt;
mod prefill_small_ops;
mod register_budget;
mod residual_norm;
mod rms_norm;
mod row_logprob_topk;
mod silu;
mod silu_probe;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: an unexpected device panic must terminate the kernel.
    unsafe { asm!("trap;", options(noreturn)) }
}

/// One warp computes a 16x8 output tile from prepacked FP4 register fragments.
/// This is an instruction correctness probe, not a production GEMM.
///
/// # Safety
/// Launch exactly one 32-thread block. A/B contain 128/64 u32 words; each scale
/// input contains 32 words. Output contains 128 f32 elements. All pointers are
/// device allocations, disjoint, aligned, and remain live through completion.
/// `selector_a` is 0..=1 and `selector_b` is 0..=3, uniform across the warp.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn probe_nvfp4_mma(
    a: *const u32,
    b: *const u32,
    scale_a: *const u32,
    scale_b: *const u32,
    output: *mut f32,
    selector_a: u16,
    selector_b: u16,
) {
    let lane: u32;
    // SAFETY: reads this thread's lane identifier without changing memory.
    unsafe { asm!("mov.u32 {}, %laneid;", out(reg32) lane, options(nomem, nostack)) };
    let lane = lane as usize;
    // SAFETY: the launch contract supplies complete per-lane fragments.
    let (a0, a1, a2, a3, b0, b1, sa, sb) = unsafe {
        (
            *a.add(lane * 4),
            *a.add(lane * 4 + 1),
            *a.add(lane * 4 + 2),
            *a.add(lane * 4 + 3),
            *b.add(lane * 2),
            *b.add(lane * 2 + 1),
            *scale_a.add(lane),
            *scale_b.add(lane),
        )
    };
    let (mut d0, mut d1, mut d2, mut d3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    // SAFETY: all 32 lanes execute the same SM120a instruction with legal scale
    // selectors. Byte selectors are zero as required for scale_vec::4X.
    unsafe {
        asm!(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 ",
            "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, ",
            "{{{d0}, {d1}, {d2}, {d3}}}, {sa}, {{0, {ta}}}, {sb}, {{0, {tb}}};",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) a0, a1 = in(reg32) a1,
            a2 = in(reg32) a2, a3 = in(reg32) a3,
            b0 = in(reg32) b0, b1 = in(reg32) b1,
            sa = in(reg32) sa, sb = in(reg32) sb,
            ta = in(reg16) selector_a, tb = in(reg16) selector_b,
            options(nomem, nostack),
        );
        // SAFETY: every lane owns four distinct output slots.
        output.add(lane * 4).write(d0);
        output.add(lane * 4 + 1).write(d1);
        output.add(lane * 4 + 2).write(d2);
        output.add(lane * 4 + 3).write(d3);
    }
}

mod nvfp4_quantize;
mod nvfp4_quantize_ninfer;
mod prefill_ninfer_fp8;
mod prefill_ninfer_nvfp4;
mod prefill_ninfer_rms;

mod mtp_source_ops;
mod native_mtp_proposal_token;
mod native_mtp_q4;
mod native_mtp_q8;
mod native_mtp_q8_fc_r64t128;
mod native_mtp_q8_fc_vector;
mod native_mtp_q8_kv_c128_pair;
mod native_mtp_q8_projection;
mod native_mtp_q8_sliced_k_fc;
mod nvfp4_a4_prefill;
mod nvfp4_decode_exact;
mod nvfp4_decode_prmt;
mod nvfp4_down_shared_tokens;
mod nvfp4_linear;
mod nvfp4_prefill_tiled;
mod nvfp4_prefill_wide;
mod nvfp4_swiglu_a16;
mod nvfp4_swiglu_loads_first;
mod nvfp4_swiglu_shared_tokens;
mod nvfp4_token_rows;

mod mlp_activation;
mod residual_add;

mod gdn_replay;

mod attention_split;
mod attention_split_fp8;
mod attention_split_fp8_mma;
mod attention_split_fp8_v2;
mod attention_split_math;
mod attention_split_mma;
mod attention_split_reduce;
mod attention_split_reduce_v2;
mod attention_split_v2;
mod attention_verify_qcache;
mod kv_fp8_append;
mod kv_fp8_append_hadamard;
mod kv_fp8_grouped_mma;
mod kv_fp8_hadamard;
mod kv_fp8_verify_v2;

mod attention_prompt;
mod attention_prompt_fp8_mma;
mod attention_prompt_fp8_mma_ops;
mod attention_prompt_fp8_mma_split;
mod attention_prompt_fp8_mma_split_bounds;
mod attention_prompt_fp8_mma_v2;
mod attention_prompt_fp8_mma_v2_ops;
mod attention_prompt_fp8_mma_v3;
mod attention_prompt_fp8_mma_v3_ops;
mod attention_prompt_fp8_mma_vio;
mod attention_prompt_ops;
mod attention_prompt_pipelined;
mod attention_prompt_tiled;
mod attention_prompt_tiled_fp8;
mod attention_v_fp16;
mod kv_fp8_hadamard_prompt;
