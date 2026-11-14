//! Wave-2 prefill exact checks and isolated kernel timings (`prefill-wave2-20261114`).
//! Each entry needs Linux and CUDA; elsewhere it fails with the missing prerequisite.

macro_rules! linux_cuda {
    ($(#[$doc:meta])* $name:ident => $path:path, $what:literal) => {
        $(#[$doc])*
        pub fn $name(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
            #[cfg(target_os = "linux")]
            return $path(ptx, device);
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (ptx, device);
                anyhow::bail!(concat!($what, " requires Linux and CUDA"))
            }
        }
    };
}

linux_cuda!(
    /// C-1/D-1/C-2: `_ws` / `_ws_hint` vs `_ldm` vs `_tma`, zero tolerance, both MLP shapes.
    nvfp4_tma_ws_exact => super::super::cuda::nvfp4_tma_ws_trial::run,
    "NVFP4 TMA warp-specialized exact check"
);
linux_cuda!(
    /// C-1/D-1/C-2: kernel-only time of `_ldm`, `_tma`, `_ws`, `_ws_hint` at 1,024 and 2,048 rows.
    nvfp4_tma_ws_timing => super::super::cuda::nvfp4_tma_ws_trial::timing,
    "NVFP4 TMA warp-specialized timing"
);
linux_cuda!(
    /// B-1/B-2: hinted producer mainloop and producer SwiGLU vs the defaults, zero tolerance.
    fp8_prefill_wave2_exact => super::super::cuda::fp8_gemm_tail_trial::wave2::run,
    "FP8 prefill wave-2 exact check"
);
linux_cuda!(
    /// B-1/B-2: kernel-only time of the default and wave-2 FP8 prefill entries at 2,048 rows.
    fp8_prefill_wave2_timing => super::super::cuda::fp8_gemm_tail_trial::wave2::timing,
    "FP8 prefill wave-2 timing"
);
linux_cuda!(
    /// A-0: BF16->FP16 V conversion cost per key block (tiled vs `_vf16`, bit-identical outputs).
    prompt_v_convert_timing => super::super::cuda::prompt_v_convert_trial::run,
    "A-0 prompt V conversion timing"
);
linux_cuda!(
    /// E-3: `attention_prep_qk_fused_v2` vs `attention_prep_qk_fused`, zero tolerance.
    attn_prep_qk_v2_exact => super::super::cuda::attn_prep_qk_v2_trial::run,
    "E-3 attention prep v2 exact check"
);
linux_cuda!(
    /// E-3: kernel-only time of both Q/K prep entries at 2,048 rows.
    attn_prep_qk_v2_timing => super::super::cuda::attn_prep_qk_v2_trial::timing,
    "E-3 attention prep v2 timing"
);
linux_cuda!(
    /// Wave 3: `MESH_SPECIALIZE_KV_V_FP16` off vs on through append/prompt/decode/verify/merge
    /// at 2K and 32K, zero tolerance, FP64 third way, adversarial V rejected by the guard.
    kv_v_fp16_exact => super::super::cuda::kv_v_fp16_trial::run,
    "FP16 V cache exact check"
);
linux_cuda!(
    /// FP8 decode/draft merge: real FP8 grouped partials merged by reduce v1 vs v2, zero tolerance.
    fp8_grouped_reduce_v2_exact => super::super::cuda::kv_fp8_grouped_trial::reduce_v2::run,
    "FP8 grouped reduce v2 exact check"
);
