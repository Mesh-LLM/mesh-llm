//! Compile-gated virtual hardware personas for agent and integration verification.
//!
//! Activated only when compiled with `--features synthetic-runtime` and
//! `MESH_LLM_SIM_HARDWARE` is set to a non-empty preset name, JSON file path,
//! or inline JSON object. Feeds simulated GPU and RAM facts through the same
//! `apply_gpu_probe_outcome_to_survey` budget math real hardware probes use.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;

use super::{Collector, GpuFacts, HardwareSurvey, Metric, apply_gpu_probe_outcome_to_survey};

/// Environment variable selecting a simulated hardware persona.
/// An empty value counts as unset.
pub const SIM_HARDWARE_ENV: &str = "MESH_LLM_SIM_HARDWARE";

const GIB: u64 = 1024 * 1024 * 1024;

/// Built-in hardware persona names accepted by [`SIM_HARDWARE_ENV`].
pub const PRESET_NAMES: &[&str] = &[
    "cpu-only-16gb",
    "8gb-rtx4060",
    "24gb-rtx4090",
    "2x24gb-3090",
    "mac-64gb-unified",
    "mac-128gb-unified",
    "rocm-gfx1151",
    "mi300x-192gb",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulatedGpuSpec {
    pub display_name: String,
    #[serde(default)]
    pub backend_device: Option<String>,
    pub vram_bytes: u64,
    #[serde(default)]
    pub reserved_bytes: Option<u64>,
    #[serde(default)]
    pub unified_memory: bool,
    #[serde(default)]
    pub stable_id: Option<String>,
    #[serde(default)]
    pub pci_bdf: Option<String>,
    #[serde(default)]
    pub vendor_uuid: Option<String>,
    #[serde(default)]
    pub metal_registry_id: Option<String>,
    #[serde(default)]
    pub mem_bandwidth_gbps: Option<f64>,
    #[serde(default)]
    pub compute_tflops_fp32: Option<f64>,
    #[serde(default)]
    pub compute_tflops_fp16: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulatedHardwareProfile {
    pub name: String,
    #[serde(default)]
    pub hostname: Option<String>,
    pub system_ram_bytes: u64,
    #[serde(default)]
    pub igpu_memory_ceiling_bytes: Option<u64>,
    #[serde(default)]
    pub gpus: Vec<SimulatedGpuSpec>,
}

impl SimulatedHardwareProfile {
    fn to_gpu_facts(&self) -> Vec<GpuFacts> {
        self.gpus
            .iter()
            .enumerate()
            .map(|(index, gpu)| GpuFacts {
                index,
                display_name: gpu.display_name.clone(),
                backend_device: gpu.backend_device.clone(),
                vram_bytes: gpu.vram_bytes,
                reserved_bytes: gpu.reserved_bytes,
                mem_bandwidth_gbps: gpu.mem_bandwidth_gbps,
                compute_tflops_fp32: gpu.compute_tflops_fp32,
                compute_tflops_fp16: gpu.compute_tflops_fp16,
                unified_memory: gpu.unified_memory,
                stable_id: gpu.stable_id.clone(),
                pci_bdf: gpu.pci_bdf.clone(),
                vendor_uuid: gpu.vendor_uuid.clone(),
                metal_registry_id: gpu.metal_registry_id.clone(),
                dxgi_luid: None,
                pnp_instance_id: None,
            })
            .collect()
    }
}

/// Returns whether a simulated hardware persona is configured via [`SIM_HARDWARE_ENV`].
pub fn is_active() -> bool {
    raw_env_spec().is_some()
}

/// Returns the active persona's display label when simulated hardware is active.
pub fn active_profile_label() -> Option<String> {
    load_active_profile()
        .ok()
        .flatten()
        .map(|profile| profile.name)
}

/// Loads the active simulated hardware profile from [`SIM_HARDWARE_ENV`], if set.
pub fn load_active_profile() -> Result<Option<SimulatedHardwareProfile>> {
    let Some(spec) = raw_env_spec() else {
        return Ok(None);
    };
    parse_profile_spec(&spec).map(Some)
}

/// Parses a persona preset name, `@path/to/profile.json`, `path.json`, or inline JSON.
pub fn parse_profile_spec(spec: &str) -> Result<SimulatedHardwareProfile> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        bail!("{SIM_HARDWARE_ENV} spec must not be empty");
    }
    if trimmed.starts_with('{') {
        return serde_json::from_str(trimmed)
            .with_context(|| format!("parse inline JSON from {SIM_HARDWARE_ENV}"));
    }
    if let Some(path) = trimmed.strip_prefix('@') {
        return load_profile_file(Path::new(path.trim()));
    }
    if let Some(preset) = built_in_preset(trimmed) {
        return Ok(preset);
    }
    let candidate = Path::new(trimmed);
    if candidate.is_file() || trimmed.ends_with(".json") {
        return load_profile_file(candidate);
    }
    bail!(
        "unknown simulated hardware persona '{trimmed}'; expected one of [{}], inline JSON, or a JSON file path",
        PRESET_NAMES.join(", ")
    )
}

fn load_profile_file(path: &Path) -> Result<SimulatedHardwareProfile> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read simulated hardware profile {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("parse simulated hardware profile {}", path.display()))
}

fn raw_env_spec() -> Option<String> {
    std::env::var(SIM_HARDWARE_ENV)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn built_in_preset(name: &str) -> Option<SimulatedHardwareProfile> {
    match name {
        "cpu-only-16gb" => Some(SimulatedHardwareProfile {
            name: "cpu-only-16gb".into(),
            hostname: Some("sim-cpu-16gb".into()),
            system_ram_bytes: 16 * GIB,
            igpu_memory_ceiling_bytes: None,
            gpus: Vec::new(),
        }),
        "8gb-rtx4060" => Some(discrete_nvidia_preset(
            "8gb-rtx4060",
            "sim-rtx4060-8gb",
            32 * GIB,
            &[DiscreteCardPreset {
                display_name: "NVIDIA GeForce RTX 4060",
                vram_bytes: 8 * GIB,
                reserved_bytes: Some(256 * 1024 * 1024),
                pci_bdf: "0000:01:00.0",
                vendor_uuid: "GPU-sim-4060-0000",
                bandwidth_gbps: 272.0,
            }],
        )),
        "24gb-rtx4090" => Some(discrete_nvidia_preset(
            "24gb-rtx4090",
            "sim-rtx4090-24gb",
            64 * GIB,
            &[DiscreteCardPreset {
                display_name: "NVIDIA GeForce RTX 4090",
                vram_bytes: 24 * GIB,
                reserved_bytes: Some(512 * 1024 * 1024),
                pci_bdf: "0000:01:00.0",
                vendor_uuid: "GPU-sim-4090-0000",
                bandwidth_gbps: 1008.0,
            }],
        )),
        "2x24gb-3090" => Some(discrete_nvidia_preset(
            "2x24gb-3090",
            "sim-2x3090-48gb",
            128 * GIB,
            &[
                DiscreteCardPreset {
                    display_name: "NVIDIA GeForce RTX 3090",
                    vram_bytes: 24 * GIB,
                    reserved_bytes: Some(512 * 1024 * 1024),
                    pci_bdf: "0000:01:00.0",
                    vendor_uuid: "GPU-sim-3090-0000",
                    bandwidth_gbps: 936.0,
                },
                DiscreteCardPreset {
                    display_name: "NVIDIA GeForce RTX 3090",
                    vram_bytes: 24 * GIB,
                    reserved_bytes: Some(512 * 1024 * 1024),
                    pci_bdf: "0000:02:00.0",
                    vendor_uuid: "GPU-sim-3090-0001",
                    bandwidth_gbps: 936.0,
                },
            ],
        )),
        "mac-64gb-unified" => Some(metal_unified_preset(
            "mac-64gb-unified",
            "sim-mac-64gb",
            "Apple M3 Max",
            64 * GIB,
            48 * GIB,
            400.0,
        )),
        "mac-128gb-unified" => Some(metal_unified_preset(
            "mac-128gb-unified",
            "sim-mac-128gb",
            "Apple M3 Ultra",
            128 * GIB,
            96 * GIB,
            800.0,
        )),
        "rocm-gfx1151" => Some(SimulatedHardwareProfile {
            name: "rocm-gfx1151".into(),
            hostname: Some("sim-rocm-gfx1151".into()),
            system_ram_bytes: 128 * GIB,
            igpu_memory_ceiling_bytes: Some(96 * GIB),
            gpus: vec![SimulatedGpuSpec {
                display_name: "AMD Radeon 8060S".into(),
                backend_device: Some("ROCm0".into()),
                vram_bytes: 96 * GIB,
                reserved_bytes: None,
                unified_memory: true,
                stable_id: Some("pci:0000:c5:00.0".into()),
                pci_bdf: Some("0000:c5:00.0".into()),
                vendor_uuid: None,
                metal_registry_id: None,
                mem_bandwidth_gbps: Some(256.0),
                compute_tflops_fp32: Some(29.0),
                compute_tflops_fp16: Some(58.0),
            }],
        }),
        "mi300x-192gb" => Some(SimulatedHardwareProfile {
            name: "mi300x-192gb".into(),
            hostname: Some("sim-mi300x-192gb".into()),
            system_ram_bytes: 512 * GIB,
            igpu_memory_ceiling_bytes: None,
            gpus: vec![SimulatedGpuSpec {
                display_name: "AMD Instinct MI300X".into(),
                backend_device: Some("ROCm0".into()),
                vram_bytes: 192 * GIB,
                reserved_bytes: None,
                unified_memory: false,
                stable_id: Some("pci:0000:65:00.0".into()),
                pci_bdf: Some("0000:65:00.0".into()),
                vendor_uuid: None,
                metal_registry_id: None,
                mem_bandwidth_gbps: Some(5300.0),
                compute_tflops_fp32: Some(163.0),
                compute_tflops_fp16: Some(1307.0),
            }],
        }),
        _ => None,
    }
}

struct DiscreteCardPreset<'a> {
    display_name: &'a str,
    vram_bytes: u64,
    reserved_bytes: Option<u64>,
    pci_bdf: &'a str,
    vendor_uuid: &'a str,
    bandwidth_gbps: f64,
}

fn discrete_nvidia_preset(
    name: &str,
    hostname: &str,
    system_ram_bytes: u64,
    cards: &[DiscreteCardPreset<'_>],
) -> SimulatedHardwareProfile {
    let gpus = cards
        .iter()
        .enumerate()
        .map(|(index, card)| SimulatedGpuSpec {
            display_name: card.display_name.into(),
            backend_device: Some(format!("CUDA{index}")),
            vram_bytes: card.vram_bytes,
            reserved_bytes: card.reserved_bytes,
            unified_memory: false,
            stable_id: Some(format!("pci:{}", card.pci_bdf)),
            pci_bdf: Some(card.pci_bdf.into()),
            vendor_uuid: Some(card.vendor_uuid.into()),
            metal_registry_id: None,
            mem_bandwidth_gbps: Some(card.bandwidth_gbps),
            compute_tflops_fp32: None,
            compute_tflops_fp16: None,
        })
        .collect();
    SimulatedHardwareProfile {
        name: name.into(),
        hostname: Some(hostname.into()),
        system_ram_bytes,
        igpu_memory_ceiling_bytes: None,
        gpus,
    }
}

fn metal_unified_preset(
    name: &str,
    hostname: &str,
    display_name: &str,
    system_ram_bytes: u64,
    working_set_bytes: u64,
    bandwidth_gbps: f64,
) -> SimulatedHardwareProfile {
    SimulatedHardwareProfile {
        name: name.into(),
        hostname: Some(hostname.into()),
        system_ram_bytes,
        igpu_memory_ceiling_bytes: None,
        gpus: vec![SimulatedGpuSpec {
            display_name: display_name.into(),
            backend_device: Some("MTL0".into()),
            vram_bytes: working_set_bytes,
            reserved_bytes: None,
            unified_memory: true,
            stable_id: Some("metal:0".into()),
            pci_bdf: None,
            vendor_uuid: None,
            metal_registry_id: Some("0x100000sim".into()),
            mem_bandwidth_gbps: Some(bandwidth_gbps),
            compute_tflops_fp32: None,
            compute_tflops_fp16: None,
        }],
    }
}

struct SimulatedHardwareCollector {
    profile: SimulatedHardwareProfile,
}

impl Collector for SimulatedHardwareCollector {
    fn collect(&self, metrics: &[Metric]) -> HardwareSurvey {
        let mut survey = HardwareSurvey::default();
        let gpus = self.profile.to_gpu_facts();
        let system_ram = self.profile.system_ram_bytes;
        let ceiling = self.profile.igpu_memory_ceiling_bytes;
        let _ = apply_gpu_probe_outcome_to_survey(
            &mut survey,
            metrics,
            Ok::<Vec<GpuFacts>, ()>(gpus),
            || system_ram,
            || ceiling,
        );
        if metrics.contains(&Metric::Hostname) {
            survey.hostname = self.profile.hostname.clone();
        }
        survey
    }
}

pub(super) fn collector() -> Option<Box<dyn Collector>> {
    match load_active_profile() {
        Ok(Some(profile)) => Some(Box::new(SimulatedHardwareCollector { profile })),
        Ok(None) => None,
        Err(error) => {
            tracing::error!(%error, "invalid {SIM_HARDWARE_ENV}; falling back to real hardware");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    struct EnvGuard {
        prev: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn set(value: Option<&str>) -> Self {
            let prev = std::env::var_os(SIM_HARDWARE_ENV);
            match value {
                // SAFETY: all tests using EnvGuard are marked #[serial].
                Some(v) => unsafe { std::env::set_var(SIM_HARDWARE_ENV, v) },
                // SAFETY: all tests using EnvGuard are marked #[serial].
                None => unsafe { std::env::remove_var(SIM_HARDWARE_ENV) },
            }
            Self { prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match self.prev.take() {
                // SAFETY: all tests using EnvGuard are marked #[serial].
                Some(v) => unsafe { std::env::set_var(SIM_HARDWARE_ENV, v) },
                // SAFETY: all tests using EnvGuard are marked #[serial].
                None => unsafe { std::env::remove_var(SIM_HARDWARE_ENV) },
            }
        }
    }

    #[test]
    fn all_builtin_presets_parse_and_resolve_pinnable_ids() {
        for &preset in PRESET_NAMES {
            let profile = parse_profile_spec(preset).expect("builtin preset should parse");
            assert_eq!(profile.name, preset);
            let facts = profile.to_gpu_facts();
            if preset == "cpu-only-16gb" {
                assert!(facts.is_empty());
            } else {
                let ids = super::super::pinnable_gpu_stable_ids(&facts);
                assert!(!ids.is_empty(), "preset {preset} should have pinnable IDs");
                for id in ids {
                    assert!(
                        super::super::resolve_pinned_gpu(Some(&id), &facts).is_ok(),
                        "preset {preset} stable id {id} must resolve"
                    );
                }
            }
        }
    }

    #[test]
    #[serial(real_collector)]
    fn simulated_8gb_persona_computes_real_ram_offload_and_gpu_facts() {
        let _guard = EnvGuard::set(Some("8gb-rtx4060"));
        let survey = super::super::survey();
        assert_eq!(survey.gpu_count, 1);
        assert_eq!(survey.gpu_name.as_deref(), Some("NVIDIA GeForce RTX 4060"));
        assert_eq!(survey.hostname.as_deref(), Some("sim-rtx4060-8gb"));
        assert!(!survey.is_soc);
        assert_eq!(survey.gpus.len(), 1);
        assert_eq!(survey.gpus[0].vram_bytes, 8 * GIB);
        assert_eq!(
            survey.gpus[0].stable_id.as_deref(),
            Some("pci:0000:01:00.0")
        );
        // 8 GiB VRAM + 90% of (32 - 8) GiB system RAM offload
        let expected_offload = ((24 * GIB) as f64 * 0.90) as u64;
        assert_eq!(survey.vram_bytes, 8 * GIB + expected_offload);
        assert_eq!(survey.ram_offload_bytes, expected_offload);
    }

    #[test]
    #[serial(real_collector)]
    fn simulated_mac_unified_persona_has_zero_ram_offload_and_metal_id() {
        let _guard = EnvGuard::set(Some("mac-64gb-unified"));
        let survey = super::super::survey();
        assert!(survey.is_soc);
        assert_eq!(survey.gpu_count, 1);
        assert_eq!(survey.vram_bytes, 48 * GIB);
        assert_eq!(survey.ram_offload_bytes, 0);
        assert_eq!(survey.gpus[0].stable_id.as_deref(), Some("metal:0"));
        assert_eq!(
            survey.gpu_name_source,
            Some(super::super::GpuNameSource::MetalDefaultDevice)
        );
    }

    #[test]
    #[serial(real_collector)]
    fn simulated_cpu_only_persona_never_falls_back_to_host_gpus() {
        let _guard = EnvGuard::set(Some("cpu-only-16gb"));
        let survey = super::super::survey();
        assert_eq!(survey.gpu_count, 0);
        assert!(survey.gpus.is_empty());
        assert_eq!(survey.system_ram_bytes, Some(16 * GIB));
        assert_eq!(survey.vram_bytes, ((16 * GIB) as f64 * 0.75) as u64);
    }

    #[test]
    #[serial(real_collector)]
    fn empty_env_var_counts_as_unset() {
        let _guard = EnvGuard::set(Some("   "));
        assert!(!is_active());
    }

    #[test]
    fn inline_json_profile_parses() {
        let spec = r#"{"name":"custom-12gb","system_ram_bytes":34359738368,"gpus":[{"display_name":"Custom GPU","backend_device":"CUDA0","vram_bytes":12884901888,"stable_id":"pci:0000:04:00.0","pci_bdf":"0000:04:00.0"}]}"#;
        let profile = parse_profile_spec(spec).expect("inline JSON should parse");
        assert_eq!(profile.name, "custom-12gb");
        assert_eq!(profile.gpus.len(), 1);
    }
}
