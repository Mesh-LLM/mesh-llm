//! Explicit diagnostic sequence API. Ordinary model requests never enter this path.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestSequence {
    pub prompts: Vec<Vec<u32>>,
    pub output_tokens: usize,
    pub capacity: usize,
    pub cache_entries: usize,
    pub cache_bytes: usize,
    /// Also run the in-flight retirement lifecycle case on `prompts[0]`.
    #[serde(default)]
    pub in_flight_retirement: bool,
    /// Pair queued cold fallback with untouched reuse using prompts[0] and [1].
    #[serde(default)]
    pub queued_prefix_retirement: bool,
}

impl RequestSequence {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (2..=32).contains(&self.prompts.len()),
            "sequence requires 2..=32 prompts"
        );
        ensure!(
            (2..=512).contains(&self.output_tokens),
            "output budget must be 2..=512"
        );
        ensure!(
            (1..=40_960).contains(&self.capacity),
            "capacity must be 1..=40960"
        );
        ensure!(
            self.cache_entries > 0 && self.cache_bytes > 0,
            "cache limits must be positive"
        );
        for tokens in &self.prompts {
            ensure!(
                (3..=32_767).contains(&tokens.len()),
                "prompt must contain 3..=32767 tokens"
            );
            ensure!(
                tokens.iter().all(|&id| id < 248_320),
                "token outside Qwen vocabulary"
            );
            ensure!(
                tokens.len() + self.output_tokens <= self.capacity,
                "sequence exceeds capacity"
            );
        }
        if self.queued_prefix_retirement {
            ensure!(
                self.prompts[1].len() > self.prompts[0].len()
                    && self.prompts[1].starts_with(&self.prompts[0]),
                "queued retirement requires prompts[1] = prompts[0] + nonempty suffix"
            );
        }
        Ok(())
    }
}

pub fn run(
    path: &Path,
    ptx: &str,
    device: i32,
    request: &RequestSequence,
) -> Result<serde_json::Value> {
    request.validate()?;
    #[cfg(target_os = "linux")]
    return super::cuda::stream_forward::request_sequence::run(path, ptx, device, request);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (path, ptx, device);
        anyhow::bail!("request sequence requires Linux CUDA")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sequence() -> RequestSequence {
        RequestSequence {
            prompts: vec![vec![1, 2, 3], vec![1, 2, 3, 4]],
            output_tokens: 2,
            capacity: 6,
            cache_entries: 1,
            cache_bytes: 1024,
            in_flight_retirement: false,
            queued_prefix_retirement: false,
        }
    }

    #[test]
    fn in_flight_retirement_is_opt_in() {
        let base = r#"{"prompts":[[1,2,3],[1,2,3]],"output_tokens":2,"capacity":6,"cache_entries":1,"cache_bytes":1024"#;
        let off: RequestSequence = serde_json::from_str(&format!("{base}}}")).unwrap();
        assert!(!off.in_flight_retirement);
        assert!(!off.queued_prefix_retirement);
        let on: RequestSequence =
            serde_json::from_str(&format!("{base},\"in_flight_retirement\":true}}")).unwrap();
        assert!(on.in_flight_retirement);
    }

    #[test]
    fn queued_retirement_requires_a_strict_extension_of_the_warm_prefix() {
        let mut request = sequence();
        request.queued_prefix_retirement = true;
        request.validate().unwrap();
        for prompt in [vec![1, 2, 3], vec![1, 2, 4, 5], vec![1, 2]] {
            request.prompts[1] = prompt;
            assert!(request.validate().is_err());
        }
    }

    #[test]
    fn validates_every_prompt_not_just_seed() {
        let mut request = sequence();
        request.prompts[1].push(5);
        assert!(request.validate().is_err());
        request.prompts[1] = vec![1, 2, 248_320];
        assert!(request.validate().is_err());
    }

    #[test]
    fn ordered_suffix_sequence_preserves_input() {
        let request = sequence();
        request.validate().unwrap();
        assert_eq!(request.prompts[1], vec![1, 2, 3, 4]);
        assert_eq!(request.prompts[0], vec![1, 2, 3]);
    }
}
