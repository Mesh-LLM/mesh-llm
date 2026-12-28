//! Initial split costs use GPU bandwidth as a proxy for sequentially
//! reading a stage's weights. Busy-time feedback has its own measured rates.

use super::device_budget::{DraftPlacement, StageDevices};
use crate::inference::skippy;
use crate::mesh;
use crate::models::gguf::GgufCompactMeta;
use crate::runtime::StartupPinnedGpuTarget;
use anyhow::{Context, Result};
use mesh_llm_membership::peer_state::PEER_STALE_SECS;
use mesh_llm_system::capacity::cpu_stage_capacity_bytes as cpu_capacity;
use skippy_runtime::{BackendDevice, BackendDeviceType};
use std::time::Duration;

/// Stage 0 can select a local device. Workers receive the coordinator's
/// layer count, split mode and main GPU, never its local device pin.
#[derive(Clone, Copy, Default)]
pub(in crate::runtime) struct LocalStageResources {
    pub(in crate::runtime) vram_override: Option<u64>,
    local: Bandwidth,
    worker_offload: Offload,
    worker_main_gpu: Option<usize>,
    local_pool: bool,
    worker_pool: bool,
    host_prefix: u32,
    gpu_start: u32,
    layer_split: bool,
    host_cache: bool,
    draft: Option<DraftPlacement>,
    pinned_draft: Option<DraftPlacement>,
}

#[derive(Clone, Copy, Default)]
enum Bandwidth {
    #[default]
    Unknown,
    Device(usize),
    Sequential,
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Offload {
    Cpu,
    #[default]
    Partial,
    All,
}

impl LocalStageResources {
    /// Coordinator election uses advertised capacities before any model
    /// settings or measurements take part in choosing an execution plan.
    pub(in crate::runtime) fn for_election(vram_override: Option<u64>) -> Self {
        Self {
            vram_override,
            ..Self::default()
        }
    }

    pub(in crate::runtime) fn for_split(
        node: &mesh::Node,
        resolved: &skippy::ResolvedSkippyConfig,
        meta: &GgufCompactMeta,
        budget: Option<u64>,
        pinned: Option<&StartupPinnedGpuTarget>,
        device_override: Option<&str>,
    ) -> Result<Self> {
        let hardware = &resolved.hardware;
        let layer_count = meta
            .executable_layer_count()
            .context("missing executable layers for split placement")?;
        // llama counts every stored block, including NextN, and the output
        // head when offloading. Stage ranges cover only the trunk.
        let gpu_layers = u32::try_from(hardware.gpu_layers).unwrap_or(u32::MAX);
        let gpu_start = meta
            .layer_count
            .saturating_add(1)
            .saturating_sub(gpu_layers);
        let host_prefix = gpu_start.max(
            skippy_protocol::HostExpertLayers::for_stage(0, layer_count, hardware.host_experts)
                .map_or(0, |layers| layers.end),
        );
        let worker_offload = match hardware.gpu_layers {
            0 => Offload::Cpu,
            _ if host_prefix == 0 => Offload::All,
            _ => Offload::Partial,
        };
        // llama checks main_gpu even when n_gpu_layers is zero. A named
        // device replaces this selection only for the local load.
        let worker_main_gpu = (hardware.split_mode == skippy_protocol::SplitMode::None)
            .then(|| hardware.main_gpu.unwrap_or(0) as usize);
        let all_gpu = worker_offload == Offload::All;
        let device = device_override
            .or_else(|| pinned.map(|gpu| gpu.backend_device.as_str()))
            .or(hardware.device.as_deref());
        let mut vram_override = budget;
        let local = if worker_offload == Offload::Cpu
            || device
                .is_some_and(|d| d.eq_ignore_ascii_case("cpu") || d.eq_ignore_ascii_case("cpu0"))
        {
            if device.is_none()
                && let Some(index @ 1..) = worker_main_gpu
            {
                local_main_gpu(node, index)?;
            }
            vram_override = Some(cpu_capacity(
                budget.unwrap_or(node.vram_bytes()).min(node.vram_bytes()),
                node.advertised_memory.system_ram_bytes,
                node.cpu_onnx_capacity_bytes,
            ));
            Bandwidth::Unknown
        } else if let Some(device) = device {
            match pinned.filter(|gpu| gpu.backend_device == device && all_gpu) {
                Some(gpu) => Bandwidth::Device(gpu.index),
                None => Bandwidth::Unknown,
            }
        } else if let Some(main) = worker_main_gpu {
            let index = local_main_gpu(node, main)?;
            let capacity = device_capacity(
                index,
                node.gpu_vram.as_deref(),
                node.gpu_reserved_bytes.as_deref(),
            )
            .with_context(|| format!("missing allocatable VRAM for split main GPU {index}"))?;
            vram_override = Some(budget.unwrap_or(node.vram_bytes()).min(capacity));
            if all_gpu {
                Bandwidth::Device(index)
            } else {
                Bandwidth::Unknown
            }
        } else if all_gpu
            && flat_inventory(
                node.gpu_vram.as_deref(),
                Some(node.advertised_memory.total_bytes),
            )
        {
            Bandwidth::Sequential
        } else {
            Bandwidth::Unknown
        };
        let worker_pool = worker_main_gpu.is_none() && worker_offload != Offload::Cpu;
        Ok(Self {
            vram_override,
            local,
            worker_offload,
            worker_main_gpu,
            local_pool: worker_pool && device.is_none(),
            worker_pool,
            host_prefix,
            gpu_start,
            layer_split: matches!(
                hardware.split_mode,
                skippy_protocol::SplitMode::Auto | skippy_protocol::SplitMode::Layer
            ),
            host_cache: resolved.model_fit.kv_offload_resolved == Some(false),
            draft: None,
            pinned_draft: None,
        })
    }

    /// A draft is loaded with its own device list and GPU layer count. A
    /// worker pin overrides its device name, but preserves the layer count.
    pub(in crate::runtime) fn with_draft(
        mut self,
        resolved: &skippy::ResolvedSkippyConfig,
        layers: Option<u32>,
    ) -> Self {
        let speculative = &resolved.speculative;
        if speculative.decode.dflash.is_none() {
            return self;
        }
        let gpu_layers = speculative
            .draft_n_gpu_layers
            .unwrap_or(resolved.hardware.gpu_layers);
        let placement = match gpu_layers {
            0 => DraftPlacement::Host,
            n if n < 0 || layers.is_some_and(|count| n as u32 > count) => DraftPlacement::Gpu,
            _ => DraftPlacement::Partial,
        };
        self.pinned_draft = Some(placement);
        self.draft = Some(match speculative.decode.draft_device.as_deref() {
            Some("CPU") => DraftPlacement::Host,
            // A worker that lacks this alias falls back to the target.
            Some("CPU0") if placement != DraftPlacement::Host => DraftPlacement::Partial,
            _ => placement,
        });
        self
    }

    pub(super) fn local_devices(self, node: &mesh::Node) -> StageDevices {
        self.devices(
            self.local_pool,
            node.gpu_vram.as_deref(),
            node.gpu_reserved_bytes.as_deref(),
            Some(node.advertised_memory.total_bytes),
            node.advertised_memory.system_ram_bytes,
            node.cpu_onnx_capacity_bytes,
        )
    }

    pub(in crate::runtime) fn worker_devices(self, peer: &mesh::PeerInfo) -> StageDevices {
        let memory = peer.memory.unwrap_or_default();
        self.devices(
            self.worker_pool,
            peer.gpu_vram.as_deref(),
            peer.gpu_reserved_bytes.as_deref(),
            Some(memory.total_bytes),
            memory.system_ram_bytes,
            memory.ram_offload_bytes,
        )
    }

    fn devices(
        self,
        pool: bool,
        vram: Option<&str>,
        reserved: Option<&str>,
        total: Option<u64>,
        ram: Option<u64>,
        offload: u64,
    ) -> StageDevices {
        // A GPU's advertised bytes say nothing about the CPU prefix.
        // Missing host information must not invent a RAM allowance.
        let host_cache = self.host_cache && self.worker_offload != Offload::Cpu;
        let host_draft = matches!(
            self.draft,
            Some(DraftPlacement::Host | DraftPlacement::Partial)
        );
        let host = (self.worker_offload != Offload::Cpu
            && (self.host_prefix > 0 || host_cache || host_draft))
            .then(|| {
                (
                    self.host_prefix,
                    cpu_capacity(ram.unwrap_or(offload), ram, offload),
                )
            });
        // A CPU target can still offload the draft. As with a single
        // main_gpu, the target's budget cannot prove another GPU fits.
        let separate = (self.worker_main_gpu.is_some() || self.worker_offload == Offload::Cpu)
            && matches!(
                self.draft,
                Some(DraftPlacement::Gpu | DraftPlacement::Partial)
            );
        let cards = if let Some(csv) = vram.filter(|v| separate || (pool && v.contains(','))) {
            let mut count = 0u8;
            csv.split(',')
                .map(|_| {
                    let index = count;
                    count = count.checked_add(1)?;
                    device_capacity(usize::from(index), vram, reserved)
                })
                .collect::<Option<Vec<_>>>()
                .unwrap_or_else(|| vec![0])
        } else {
            Vec::new()
        };
        let draft_limit = separate.then(|| cards.iter().copied().min()).flatten();
        StageDevices::new(
            if pool { cards } else { Vec::new() },
            self.layer_split && flat_inventory(vram, total),
            self.gpu_start,
            host,
        )
        .with_cache_placement(host_cache, self.draft.unwrap_or_default(), draft_limit)
    }

    pub(in crate::runtime) fn capacity(self, advertised: u64) -> u64 {
        self.vram_override
            .map_or(advertised, |limit| limit.min(advertised))
    }

    /// Only an explicit, device-capped worker announcement can supersede
    /// the coordinator's GPU ordinal. Legacy and private inventories cannot.
    pub(in crate::runtime) fn for_worker(mut self, peer: &mesh::PeerInfo) -> Self {
        if peer
            .memory
            .is_some_and(|memory| memory.worker_device_pinned)
        {
            self.worker_main_gpu = None;
            self.worker_pool = false;
            self.draft = self.pinned_draft;
        }
        self
    }

    pub(in crate::runtime) fn worker_capacity(self, peer: &mesh::PeerInfo) -> Option<u64> {
        let inventory = peer.gpu_vram.as_deref();
        let total = peer.memory.map(|m| m.total_bytes);
        if self.worker_offload == Offload::Cpu {
            if let Some(index @ 1..) = self.worker_main_gpu
                && (!flat_inventory(inventory, total) || inventory?.split(',').nth(index).is_none())
            {
                return None;
            }
            // A worker can expose less system RAM than accelerator memory.
            // A reported offload budget further limits the available share.
            let memory = peer.memory?;
            if memory.system_ram_bytes.is_none() && memory.ram_offload_bytes == 0 {
                return None;
            }
            let capacity = cpu_capacity(
                peer.vram_bytes,
                memory.system_ram_bytes,
                memory.ram_offload_bytes,
            );
            return (capacity > 0).then_some(capacity);
        }
        let Some(index) = self.worker_main_gpu else {
            return Some(peer.vram_bytes);
        };
        // No per-device inventory means the aggregate is not evidence
        // that the requested device exists or can fit this stage.
        if !flat_inventory(inventory, total) {
            return None;
        }
        device_capacity(index, inventory, peer.gpu_reserved_bytes.as_deref())
            .map(|capacity| capacity.min(peer.vram_bytes))
    }

    pub(in crate::runtime) fn local_rate(self, gbps: Option<&[f64]>) -> Option<u64> {
        let rates = gbps?;
        match self.local {
            Bandwidth::Unknown => None,
            Bandwidth::Device(index) => bytes_per_second(*rates.get(index)?),
            // A token visits the layers in sequence. Without a known
            // per-device split use a conservative rate for the whole stage.
            Bandwidth::Sequential => rates
                .iter()
                .try_fold(u64::MAX, |slowest, &value| {
                    Some(slowest.min(bytes_per_second(value)?))
                })
                .filter(|_| !rates.is_empty()),
        }
    }

    /// Benchmark expiry is checked by mesh::current_gpu_bandwidth.
    /// A fresh measurement still requires recent direct contact.
    pub(in crate::runtime) fn worker_rate(
        self,
        gbps: Option<&str>,
        vram: Option<&str>,
        device_total: Option<u64>,
        direct_age: Duration,
    ) -> Option<u64> {
        if self.worker_offload != Offload::All || direct_age >= Duration::from_secs(PEER_STALE_SECS)
        {
            return None;
        }
        // GPU count is a u8 in HardwareSurvey. Reject incomplete lists and
        // oversized input without allocating a vector from the peer's payload.
        let mut slowest = u64::MAX;
        let mut selected = None;
        let mut count = 0u8;
        for field in gbps?.split(',') {
            let rate = bytes_per_second(field.trim().parse().ok()?)?;
            if Some(usize::from(count)) == self.worker_main_gpu {
                selected = Some(rate);
            }
            count = count.checked_add(1)?;
            slowest = slowest.min(rate);
        }
        if count > 1 && (vram.is_none() || !flat_inventory(vram, device_total)) {
            return None;
        }
        if let Some(inventory) = vram {
            let mut devices = inventory.split(',');
            for _ in 0..count {
                devices.next()?.trim().parse::<u64>().ok()?;
            }
            if devices.next().is_some() {
                return None;
            }
        }
        if self.worker_main_gpu.is_some() {
            selected
        } else {
            Some(slowest)
        }
    }
}

/// The CSV includes integrated devices beside discrete ones, while the
/// itemized hardware total excludes them. Compare raw bytes, before driver
/// reservations, safety margin and --max-vram. A peer cannot tell us which
/// slot was excluded, so do not index or aggregate a mismatched inventory.
fn flat_inventory(vram: Option<&str>, total: Option<u64>) -> bool {
    let Some(csv) = vram.filter(|csv| csv.contains(',')) else {
        return true;
    };
    let mut count = 0u8;
    let sum = csv.split(',').try_fold(0u64, |sum, value| {
        count = count.checked_add(1)?;
        let size = value.trim().parse::<u64>().ok()?;
        if size == 0 {
            return None;
        }
        sum.checked_add(size)
    });
    sum.is_some() && sum == total
}

fn local_main_gpu(node: &mesh::Node, index: usize) -> Result<usize> {
    let csv = node.gpu_vram.as_deref().unwrap_or_default();
    let total = node.advertised_memory.total_bytes;
    let slot = if !csv.contains(',') {
        // On a CPU-only host llama has no device list to index.
        (index == 0 || csv.is_empty()).then_some(index)
    } else if total == 0 && flat_inventory(Some(csv), Some(node.vram_bytes())) {
        // A snapshot without the itemized breakdown can only prove that
        // every slot counts when its entire raw inventory was advertised.
        csv.split(',').nth(index).map(|_| index)
    } else {
        let devices = skippy_runtime::backend_devices_untraced()
            .context("cannot verify local split main GPU against the native device list")?;
        let survey = crate::system::hardware::survey();
        native_slot(&devices, &survey.gpus, csv, index)
    };
    slot.with_context(|| format!("unknown or ambiguous local split main GPU {index}"))
}

/// llama numbers discrete GPUs after removing duplicate device IDs. An
/// explicit pin has its own inventory index and never goes through here.
fn native_slot(
    devices: &[BackendDevice],
    gpus: &[crate::system::hardware::GpuFacts],
    csv: &str,
    index: usize,
) -> Option<usize> {
    let mut inventory = csv.split(',');
    let mut ids = std::collections::HashSet::new();
    let mut discrete = Vec::new();
    let mut count = 0usize;
    for device in devices {
        match device.device_type {
            BackendDeviceType::Gpu | BackendDeviceType::IntegratedGpu => {}
            BackendDeviceType::Cpu | BackendDeviceType::Accelerator | BackendDeviceType::Meta => {
                continue;
            }
        }
        // CUDA reports usable memory, whereas the survey may obtain raw
        // VRAM and a separate driver reserve from NVML. Match the backend
        // name and compare the announcement against the enriched survey.
        let gpu = gpus.get(count)?;
        if gpu.index != count
            || gpu.backend_device.as_deref() != Some(device.name.as_str())
            || inventory.next()?.trim().parse::<u64>().ok()? != gpu.vram_bytes
        {
            return None;
        }
        if device.device_type == BackendDeviceType::Gpu
            && device.device_id.as_ref().is_none_or(|id| ids.insert(id))
        {
            discrete.push(count);
        }
        count += 1;
    }
    if inventory.next().is_some() || count != gpus.len() {
        return None;
    }
    if discrete.is_empty() {
        // Multiple integrated devices may belong to different backends.
        // llama keeps only the first backend, which this API does not expose.
        return (index == 0 && count > 0).then_some(0);
    }
    discrete.get(index).copied()
}

fn device_capacity(index: usize, vram: Option<&str>, reserved: Option<&str>) -> Option<u64> {
    let bytes = vram?.split(',').nth(index)?.trim().parse().ok()?;
    let reserve = match reserved {
        Some(values) => match values.split(',').nth(index)?.trim() {
            "" => None,
            value => Some(value.parse().ok()?),
        },
        None => None,
    };
    let capacity = mesh_llm_system::vram::allocatable_bytes(bytes, reserve);
    (capacity > 0).then_some(capacity)
}

fn bytes_per_second(gbps: f64) -> Option<u64> {
    // A saturating cast would turn infinity or overflow into the fastest GPU.
    let bytes = gbps * 1_000_000_000.0;
    (1.0..u64::MAX as f64)
        .contains(&bytes)
        .then_some(bytes as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peer(gbps: Option<&str>, vram: Option<&str>, age: Duration) -> Option<u64> {
        LocalStageResources {
            worker_offload: Offload::All,
            ..Default::default()
        }
        .worker_rate(gbps, vram, Some(300), age)
    }

    fn test_config() -> skippy::ResolvedSkippyConfig {
        skippy::resolve_skippy_config_for_selector(
            skippy::SkippyConfigResolveRequest {
                mesh_config: &crate::plugin::MeshConfig::default(),
                model_id: "test",
                model_path: std::path::Path::new("/models/test.gguf"),
                model_bytes: 100_000_000,
                allocatable_memory_bytes: None,
                request_defaults: None,
                package_generation: None,
                compact_meta: None,
            },
            None,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn full_gpu_offload_includes_nextn_blocks_and_the_output_head() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9337 })
            .await
            .unwrap();
        let mut config = test_config();
        let meta = GgufCompactMeta {
            layer_count: 33,
            nextn_predict_layers: 1,
            ..Default::default()
        };
        assert_eq!(meta.executable_layer_count(), Some(32));
        let rate = Some(71_000_000_000);
        for (layers, expected) in [(33, None), (34, rate), (-1, rate)] {
            config.hardware.gpu_layers = layers;
            let stage =
                LocalStageResources::for_split(&node, &config, &meta, None, None, None).unwrap();
            assert_eq!(stage.local_rate(Some(&[71.0])), expected);
            assert_eq!(
                stage.worker_rate(Some("71"), Some("100"), None, Duration::ZERO),
                expected
            );
        }
    }

    #[tokio::test]
    async fn a_pin_uses_only_the_selected_device_and_respects_overrides() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9337 })
            .await
            .unwrap();
        let config = test_config();
        let gpu = StartupPinnedGpuTarget {
            unified_memory: false,
            index: 1,
            stable_id: "test-gpu".into(),
            backend_device: "CUDA1".into(),
            vram_bytes: 24_000_000_000,
            reserved_bytes: None,
        };
        let meta = GgufCompactMeta {
            layer_count: 24,
            ..Default::default()
        };
        let stage = |pin, device| {
            LocalStageResources::for_split(&node, &config, &meta, None, pin, device).unwrap()
        };
        let rates: &[f64] = &[451.0, 71.25];
        let all = stage(None, None);
        assert_eq!(all.local_rate(Some(rates)), Some(71_250_000_000));
        assert_eq!(all.local_rate(Some(&[300.0, 300.0])), Some(300_000_000_000));
        assert_eq!(all.local_rate(Some(&[])), None);
        assert_eq!(all.local_rate(Some(&[1.0, f64::NAN])), None);
        let pinned = stage(Some(&gpu), None);
        assert_eq!(pinned.local_rate(Some(rates)), Some(71_250_000_000));
        assert_eq!(pinned.local_rate(Some(&rates[..1])), None);
        assert_eq!(
            stage(Some(&gpu), Some("CUDA1")).local_rate(Some(rates)),
            Some(71_250_000_000)
        );
        let cpu = stage(Some(&gpu), Some("CPU"));
        assert_eq!(cpu.local_rate(Some(rates)), None);
        assert_eq!(
            cpu.worker_rate(Some("451"), Some("100"), None, Duration::ZERO),
            Some(451_000_000_000)
        );
    }

    #[tokio::test]
    async fn auto_and_layer_respect_whole_device_boundaries() {
        const GB: u64 = 1_000_000_000;
        let mut node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9337 })
            .await
            .unwrap();
        node.gpu_vram = Some("9000000000,8000000000".into());
        node.gpu_reserved_bytes = Some("1000000000,0".into());
        node.advertised_memory.total_bytes = 17 * GB;
        let mut config = test_config();
        let meta = GgufCompactMeta {
            layer_count: 12,
            ..Default::default()
        };
        for mode in [
            skippy_protocol::SplitMode::Auto,
            skippy_protocol::SplitMode::Layer,
        ] {
            config.hardware.split_mode = mode;
            let local =
                LocalStageResources::for_split(&node, &config, &meta, None, None, None).unwrap();
            let devices = local.local_devices(&node);
            assert_eq!(devices.capacity(20 * GB), 16 * GB);
            assert_eq!(devices.capacity(10 * GB), 10 * GB);
            assert!(devices.validate(node.id(), 0, &[4_300_000_000; 2]).is_ok());
            assert!(devices.validate(node.id(), 0, &[4_300_000_000; 3]).is_err());
            assert!(
                devices
                    .validate(node.id(), 0, &[GB, GB, 4 * GB, 4 * GB])
                    .is_err()
            );
            let worker = local.devices(
                true,
                Some("8000000000,24000000000"),
                None,
                Some(32 * GB),
                None,
                0,
            );
            assert!(worker.validate(node.id(), 0, &[5 * GB; 4]).is_ok());
            assert!(
                worker
                    .validate(node.id(), 0, &[8 * GB, GB, GB, GB])
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn worker_draft_device_respects_the_local_pin_and_offload_override() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9337 })
            .await
            .unwrap();
        let mut resolved = test_config();
        let meta = GgufCompactMeta {
            layer_count: 40,
            ..Default::default()
        };
        resolved.hardware.gpu_layers = -1;
        resolved.hardware.split_mode = skippy_protocol::SplitMode::None;
        resolved.speculative.decode.dflash = Some(skippy_serving::DFlashProposalConfig {
            draft_model_path: "/models/draft.gguf".into(),
            max_draft_tokens: None,
            target_layers: Vec::new(),
            context_window: None,
            feature_encoding: None,
        });
        let layout =
            LocalStageResources::for_split(&node, &resolved, &meta, None, None, Some("CUDA0"))
                .unwrap();
        resolved.speculative.decode.draft_device = Some("CUDA1".into());
        let layout = layout.with_draft(&resolved, Some(8));
        let mut devices = layout
            .devices(
                layout.worker_pool,
                Some("24000000000,4000000000"),
                None,
                Some(28_000_000_000),
                Some(16_000_000_000),
                0,
            )
            .with_tail(40, &[]);
        devices.set_state(std::sync::Arc::new(
            super::super::device_budget::DeviceState {
                recurrent: vec![0; 40],
                draft_weights: 4_000_000_000,
                ..Default::default()
            },
        ));
        assert!(devices.validate(node.id(), 39, &[5_000_000_000]).is_err());
        // A fully CPU-resident target may also request CUDA1 explicitly for the draft.
        let mut cpu_target = resolved.clone();
        cpu_target.hardware.gpu_layers = 0;
        cpu_target.hardware.split_mode = skippy_protocol::SplitMode::Layer;
        cpu_target.speculative.draft_n_gpu_layers = Some(-1);
        let target = LocalStageResources::for_split(&node, &cpu_target, &meta, None, None, None)
            .unwrap()
            .with_draft(&cpu_target, Some(8));
        assert!(!target.worker_pool);
        for (inventory, fits) in [
            ("24000000000,4000000000", false),
            ("24000000000,8000000000", true),
        ] {
            let mut worker = target
                .devices(
                    target.worker_pool,
                    Some(inventory),
                    None,
                    None,
                    Some(16_000_000_000),
                    0,
                )
                .with_tail(40, &[]);
            worker.set_state(std::sync::Arc::new(
                super::super::device_budget::DeviceState {
                    recurrent: vec![0; 40],
                    draft_weights: 5_000_000_000,
                    ..Default::default()
                },
            ));
            assert_eq!(
                worker.validate(node.id(), 39, &[8_000_000_000]).is_ok(),
                fits
            );
        }
        // A pin replaces the transmitted draft device on the worker.
        resolved.speculative.decode.draft_device = Some("CPU".into());
        let host = layout.with_draft(&resolved, Some(8));
        assert_eq!(host.draft, Some(DraftPlacement::Host));
        assert_eq!(host.pinned_draft, Some(DraftPlacement::Gpu));
        resolved.speculative.draft_n_gpu_layers = Some(0);
        let cpu = layout.with_draft(&resolved, Some(8));
        assert_eq!(cpu.pinned_draft, Some(DraftPlacement::Host));
    }

    #[tokio::test]
    async fn partial_offload_fits_only_the_cpu_prefix_against_host_ram() {
        const GB: u64 = 1_000_000_000;
        let mut node = mesh::Node::new_for_tests(mesh::NodeRole::Host { http_port: 9337 })
            .await
            .unwrap();
        node.advertised_memory.system_ram_bytes = Some(8 * GB);
        let mut config = test_config();
        let meta = GgufCompactMeta {
            layer_count: 12,
            ..Default::default()
        };
        config.hardware.gpu_layers = 1;
        let stage =
            LocalStageResources::for_split(&node, &config, &meta, None, None, None).unwrap();
        let err = stage
            .local_devices(&node)
            .validate(node.id(), 0, &[GB; 12])
            .unwrap_err();
        assert!(err.to_string().contains("host RAM"));
        config.hardware.gpu_layers = 9;
        let stage =
            LocalStageResources::for_split(&node, &config, &meta, None, None, None).unwrap();
        let devices = stage.local_devices(&node);
        assert!(devices.validate(node.id(), 0, &[2 * GB; 6]).is_err());
        assert!(devices.validate(node.id(), 1, &[2 * GB; 6]).is_ok());
        assert!(devices.validate(node.id(), 4, &[2 * GB; 6]).is_ok());
        let worker = stage.devices(false, None, None, None, Some(32 * GB), 5 * GB);
        assert!(worker.validate(node.id(), 0, &[GB; 5]).is_err());
        assert!(worker.validate(node.id(), 4, &[2 * GB; 5]).is_ok());
        let unknown = stage.devices(false, None, None, None, None, 0);
        assert!(unknown.validate(node.id(), 0, &[GB]).is_err());
        assert!(unknown.validate(node.id(), 4, &[GB]).is_ok());
    }

    #[test]
    fn zero_and_overflowing_device_shares_cannot_be_normalized() {
        for invalid in [vec![0, 0], vec![u64::MAX, 1], vec![2, 0]] {
            assert_eq!(
                StageDevices::new(invalid, true, 0, None).capacity(u64::MAX),
                0
            );
        }
    }

    #[test]
    fn native_main_gpu_ignores_an_igpu_and_duplicate_backends() {
        let gpu = |device_type, id: &str, memory_total| BackendDevice {
            device_type,
            device_id: Some(id.to_owned()),
            name: id.to_owned(),
            description: None,
            memory_total,
            memory_free: 0,
            caps: 0,
        };
        let devices = [
            gpu(BackendDeviceType::IntegratedGpu, "integrated", 16),
            gpu(BackendDeviceType::Gpu, "A", 8),
            gpu(BackendDeviceType::Gpu, "A", 8),
            gpu(BackendDeviceType::Gpu, "B", 24),
        ];
        let mut gpus = devices
            .iter()
            .enumerate()
            .map(|(index, device)| crate::system::hardware::GpuFacts {
                index,
                backend_device: Some(device.name.clone()),
                vram_bytes: device.memory_total,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let vram = "16,8,8,24";
        assert_eq!(native_slot(&devices, &gpus, vram, 0), Some(1));
        assert_eq!(native_slot(&devices, &gpus, vram, 1), Some(3));
        assert_eq!(native_slot(&devices, &gpus, vram, 2), None);
        assert_eq!(native_slot(&devices, &gpus, "8,16,8,24", 0), None);
        assert_eq!(native_slot(&devices[..2], &gpus[..2], "16,8", 1), None);
        gpus[3].vram_bytes = 25;
        assert_eq!(native_slot(&devices, &gpus, "16,8,8,25", 1), Some(3));
        gpus[3].backend_device = Some("other".into());
        assert_eq!(native_slot(&devices, &gpus, "16,8,8,25", 1), None);
    }

    #[test]
    fn ambiguous_worker_inventory_never_supplies_a_rate() {
        let all = LocalStageResources {
            worker_offload: Offload::All,
            ..Default::default()
        };
        for main in [None, Some(0), Some(1)] {
            let selected = LocalStageResources {
                worker_main_gpu: main,
                ..all
            };
            for total in [None, Some(0), Some(200)] {
                assert_eq!(
                    selected.worker_rate(Some("30,400"), Some("100,200"), total, Duration::ZERO),
                    None
                );
            }
        }
        assert!(flat_inventory(Some("100,200"), Some(300)));
        assert!(!flat_inventory(Some("0,200"), Some(200)));
        assert!(!flat_inventory(Some("1,18446744073709551615"), Some(0)));
    }

    #[test]
    fn cpu_layers_without_an_offload_credit_still_fit_system_ram() {
        assert_eq!(cpu_capacity(24, Some(8), 0), 8);
        assert_eq!(cpu_capacity(24, Some(8), 6), 6);
        assert_eq!(cpu_capacity(4, Some(8), 6), 4);
    }

    #[test]
    fn main_gpu_capacity_checks_the_same_slot_and_driver_reservation() {
        let vram = Some("8000,24000");
        let reserve = Some(",1000");
        assert_eq!(device_capacity(0, vram, reserve), Some(8000));
        assert_eq!(device_capacity(1, vram, reserve), Some(23000));
        assert_eq!(device_capacity(1, vram, Some("0")), None);
        assert_eq!(device_capacity(1, vram, Some("0,24000")), None);
        assert_eq!(device_capacity(1, vram, Some("0,bad")), None);
        assert_eq!(device_capacity(2, vram, reserve), None);
        assert_eq!(device_capacity(0, None, None), None);
    }

    #[test]
    fn a_stale_peer_does_not_supply_a_speed() {
        let expiry = Duration::from_secs(PEER_STALE_SECS);
        let rates = Some("451, 71.25");
        assert_eq!(
            peer(rates, Some("100,200"), expiry - Duration::from_secs(1)),
            Some(71_250_000_000)
        );
        assert_eq!(peer(rates, None, expiry), None);
        assert_eq!(peer(None, None, Duration::ZERO), None);
        assert_eq!(peer(rates, Some("100"), Duration::ZERO), None);
        assert_eq!(peer(Some("451"), Some("100,200"), Duration::ZERO), None);
    }

    #[test]
    fn partial_and_out_of_range_measurements_are_unknown() {
        for invalid in [
            "",
            "10,",
            ",5",
            "10,bad",
            "1,0",
            "-1",
            "NaN",
            "inf",
            "1e-20",
            "1e310",
            "1e13",
            "1e10,1e10",
        ] {
            assert_eq!(peer(Some(invalid), None, Duration::ZERO), None, "{invalid}");
        }
        let too_many = vec!["1"; 256].join(",");
        assert_eq!(peer(Some(&too_many), None, Duration::ZERO), None);
    }
}
