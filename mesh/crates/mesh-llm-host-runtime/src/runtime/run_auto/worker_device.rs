//! Device policy for incoming stages, including when the node starts on standby.
use skippy_protocol::StageDevice;

/// A worker's CPU budget belongs to the local operator. Do not inherit
/// the coordinator's thread count or forward other serving overrides.
pub(super) fn thread_tuning(
    config: &crate::plugin::MeshConfig,
) -> skippy_serving::settings::ServingTuning {
    let defaults = config.defaults.as_ref().and_then(|d| d.throughput.as_ref());
    skippy_serving::settings::ServingTuning {
        n_threads: defaults.and_then(|d| d.threads),
        n_threads_batch: defaults.and_then(|d| d.threads_batch),
        ..Default::default()
    }
}

/// An all-device benchmark only describes a pin on a single-GPU host.
pub(super) fn benchmark_matches_selection(
    selected: Option<&StageDevice>,
    inventory: Option<&str>,
) -> bool {
    selected.is_none_or(|device| {
        !device.backend_device.eq_ignore_ascii_case("cpu")
            && inventory.is_some_and(|csv| !csv.is_empty() && !csv.contains(','))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_stages_use_only_the_local_cpu_thread_defaults() {
        let config = toml::from_str(
            "[defaults.throughput]\nthreads = 1\nthreads_batch = 3\ncontinuous_batching = true",
        )
        .unwrap();
        let tuning = thread_tuning(&config);
        assert_eq!(
            (tuning.n_threads, tuning.n_threads_batch),
            (Some(1), Some(3))
        );
        assert!(tuning.continuous_batching.is_none());
        let automatic = thread_tuning(&toml::from_str("").unwrap());
        assert_eq!(
            (automatic.n_threads, automatic.n_threads_batch),
            (None, None)
        );
    }

    #[test]
    fn benchmarks_only_the_devices_that_can_run_the_stage() {
        let selected = |backend: &str| StageDevice {
            backend_device: backend.into(),
            stable_id: None,
            index: None,
            vram_bytes: None,
        };
        let gpu = selected("CUDA0");
        assert!(!benchmark_matches_selection(
            Some(&selected("CPU")),
            Some("8")
        ));
        assert!(!benchmark_matches_selection(Some(&gpu), Some("24,8")));
        assert!(!benchmark_matches_selection(Some(&gpu), None));
        assert!(benchmark_matches_selection(None, Some("24,8")));
        assert!(benchmark_matches_selection(Some(&gpu), Some("8")));
    }
}
