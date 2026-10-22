//! Public operator entry for `xtask specialize kv-fp8-hw-decode-check`.

pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_hw_decode_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 KV hardware decode qualification requires Linux")
    }
}
