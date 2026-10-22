//! Independent FP8 prompt fixtures and public operator qualification entry.

pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_prompt_direct_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 prompt direct qualification requires Linux")
    }
}

#[cfg(any(test, target_os = "linux"))]
#[path = "kv_fp8_prompt_direct_check/fixture.rs"]
pub(crate) mod fixture;
