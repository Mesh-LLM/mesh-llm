//! Capacity a node advertises to the mesh, and how that single number breaks
//! down.
//!
//! The survey reports raw device memory; a node announces one placement
//! budget (`vram_bytes`). This module derives that budget and the itemized
//! view behind it, so the runtime, the console and the CLI all read the same
//! arithmetic instead of each recomputing its own.

use crate::hardware::HardwareSurvey;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn mesh_capacity_bytes(hw: &HardwareSurvey) -> u64 {
    if unified_memory_only(hw) {
        return hw.vram_bytes;
    }

    let gpu_capacity = crate::hardware::memory_bearing_gpus(&hw.gpus)
        .map(|gpu| crate::vram::allocatable_bytes(gpu.vram_bytes, gpu.reserved_bytes))
        .sum();
    if gpu_capacity > 0 {
        return gpu_capacity;
    }

    let legacy_gpu_capacity = hw
        .gpu_vram
        .iter()
        .enumerate()
        .map(|(index, &vram)| {
            crate::vram::allocatable_bytes(vram, hw.gpu_reserved.get(index).copied().flatten())
        })
        .sum();
    if legacy_gpu_capacity > 0 {
        legacy_gpu_capacity
    } else {
        // A non-SoC node without enumerated accelerator memory cannot host a
        // GPU stage. Keep the broader RAM/offload budget local-only instead
        // of advertising it as accelerator capacity.
        0
    }
}

/// A host whose accelerator memory is the system memory: its budget comes
/// from a platform working set (Metal) or a platform policy (the Tegra
/// collector), not from device VRAM minus a driver reserve.
fn unified_memory_only(hw: &HardwareSurvey) -> bool {
    hw.is_soc && (hw.gpus.is_empty() || hw.gpus.iter().all(|gpu| gpu.unified_memory))
}

/// Whether the host holds accelerator memory independent of its system RAM:
/// only then can a model split between the two count each byte once. A
/// unified-memory host serves both shares from the same physical memory, and
/// a host without enumerated accelerator memory has no device share to split
/// onto, so a per-share split there would count its RAM twice.
pub fn has_independent_accelerator_memory(hw: &HardwareSurvey) -> bool {
    !unified_memory_only(hw) && mesh_capacity_bytes(hw) > 0
}

pub fn capped_capacity_bytes(capacity_bytes: u64, max_vram_gb: Option<f64>) -> u64 {
    max_vram_gb
        .map(|cap| capacity_bytes.min((cap * 1e9) as u64))
        .unwrap_or(capacity_bytes)
}

pub fn advertised_capacity_bytes(hw: &HardwareSurvey, max_vram_gb: Option<f64>) -> u64 {
    let detected = mesh_capacity_bytes(hw);
    match (detected, max_vram_gb) {
        (0, Some(cap)) => hw.vram_bytes.min((cap * 1e9) as u64),
        _ => capped_capacity_bytes(detected, max_vram_gb),
    }
}

/// Budget the local fit and auto-join plan against. By default it is what the
/// accelerators can hold, the same device memory the node advertises: a model
/// that only fits by spilling into system RAM decodes an order of magnitude
/// slower, so that path is opt-in through `host_ram_offload`. A host without
/// enumerated accelerator memory has nothing to spill from; system RAM is the
/// only memory it serves from, so it keeps its RAM-backed budget either way.
///
/// `max_vram_gb` caps device memory. On an accelerator host that opted into
/// host-RAM offload, the RAM credit comes on top of the capped device share,
/// so the cap and the offload combine instead of the cap bounding both. On a
/// host without accelerator memory the cap bounds its RAM-backed budget, the
/// only one it has, and on a unified-memory host the device memory is the
/// system memory, so the cap bounds the whole budget there too. A zero cap
/// is how a client, or a node without a native runtime, says it serves
/// nothing, and it leaves no budget at all.
pub fn local_fit_capacity_bytes(
    hw: &HardwareSurvey,
    max_vram_gb: Option<f64>,
    host_ram_offload: bool,
) -> u64 {
    let accelerator_bytes = mesh_capacity_bytes(hw);
    if accelerator_bytes == 0 || unified_memory_only(hw) {
        return capped_capacity_bytes(hw.vram_bytes, max_vram_gb);
    }
    if !host_ram_offload {
        return capped_capacity_bytes(accelerator_bytes, max_vram_gb);
    }
    let ram_credit = host_ram_credit_bytes(hw);
    let device_bytes = capped_capacity_bytes(hw.vram_bytes - ram_credit, max_vram_gb);
    if device_bytes == 0 {
        return 0;
    }
    device_bytes.saturating_add(ram_credit)
}

/// What the survey's budget carries beyond the enumerated device memory on
/// an accelerator host: the system RAM a model may spill into once the owner
/// opted into host-RAM offload. Zero when the budget trails the device
/// memory, and on a SoC, as in the survey's own `ram_offload_bytes`.
fn host_ram_credit_bytes(hw: &HardwareSurvey) -> u64 {
    if hw.is_soc {
        return 0;
    }
    let (device_vram, _) = enumerated_device_memory(hw);
    hw.vram_bytes.saturating_sub(device_vram)
}

/// The share of the local fit budget that system RAM backs, after any
/// `max_vram_gb` cap: the RAM credit on an accelerator host that opted into
/// host-RAM offload (a cap on the device memory leaves it whole), zero on
/// one that did not, the whole budget on a host without accelerator memory.
/// A pinned GPU adds this share to its own device memory, so pinning honours
/// the same setting as the whole node.
pub fn local_ram_share_bytes(
    hw: &HardwareSurvey,
    max_vram_gb: Option<f64>,
    host_ram_offload: bool,
) -> u64 {
    let (device_vram, _) = enumerated_device_memory(hw);
    let device_share = capped_capacity_bytes(device_vram, max_vram_gb);
    hw.ram_offload_bytes.min(
        local_fit_capacity_bytes(hw, max_vram_gb, host_ram_offload).saturating_sub(device_share),
    )
}

/// Budget a CPU-only task runtime fits against, independent of
/// `host_ram_offload`: it executes in system RAM, never in device memory, so
/// its budget is the host's RAM share, capped by `max_vram_gb` like every
/// other RAM-backed budget. Zero where the local fit budget already answers
/// for it instead: a unified-memory host (the device memory is the system
/// memory) and a host without accelerator memory (its RAM is the whole fit
/// budget).
pub fn cpu_onnx_capacity_bytes(hw: &HardwareSurvey, max_vram_gb: Option<f64>) -> u64 {
    if hw.is_soc || mesh_capacity_bytes(hw) == 0 {
        return 0;
    }
    capped_capacity_bytes(hw.ram_offload_bytes, max_vram_gb)
}

/// What turning `host_ram_offload` on would add to the local fit budget.
/// Zero when it is already on, and on hosts where the setting changes
/// nothing: without accelerator memory, or with unified memory.
pub fn host_ram_offload_gain_bytes(
    hw: &HardwareSurvey,
    max_vram_gb: Option<f64>,
    host_ram_offload: bool,
) -> u64 {
    if host_ram_offload {
        return 0;
    }
    local_fit_capacity_bytes(hw, max_vram_gb, true).saturating_sub(local_fit_capacity_bytes(
        hw,
        max_vram_gb,
        false,
    ))
}

static PROCESS_HOST_RAM_OFFLOAD: AtomicBool = AtomicBool::new(false);

/// Records this process's `gpu.host_ram_offload` for the local-fit consumers
/// that do not carry the config: model resolution, search and the model CLI.
/// Set from the loaded config at startup; unset reads as off, the default.
pub fn set_process_host_ram_offload(enabled: bool) {
    PROCESS_HOST_RAM_OFFLOAD.store(enabled, Ordering::Relaxed);
}

pub fn process_host_ram_offload() -> bool {
    PROCESS_HOST_RAM_OFFLOAD.load(Ordering::Relaxed)
}

/// This host's local fit budget under the process setting, for consumers
/// that size or select models without a config in hand.
pub fn local_fit_budget_bytes(hw: &HardwareSurvey) -> u64 {
    local_fit_capacity_bytes(hw, None, process_host_ram_offload())
}

pub use mesh_llm_types::mesh::AdvertisedMemory;

pub fn advertised_memory(
    hw: &HardwareSurvey,
    max_vram_gb: Option<f64>,
    safety_margin_bytes: u64,
    host_ram_offload: bool,
) -> AdvertisedMemory {
    let (device_vram, driver_reserved) = enumerated_device_memory(hw);
    let budget = advertised_capacity_bytes(hw, max_vram_gb);
    // A host without enumerated accelerator memory only reaches a non-zero
    // budget through an explicit `max_vram_gb` cap on its CPU budget; that
    // bounded budget is then the whole of what it offers.
    let total_bytes = if device_vram == 0 {
        budget
    } else {
        device_vram
    };
    let reserved_bytes = driver_reserved.min(total_bytes);
    // On a unified-memory host the platform's own budget is a policy (Metal's
    // working set, Tegra's 90% of RAM): whatever it keeps back from the
    // enumerated memory is a platform reserve, not something the owner set.
    // Discrete hosts budget the device memory minus the driver reserve, so
    // nothing lands here.
    let platform_reserve_bytes = if unified_memory_only(hw) {
        total_bytes
            .saturating_sub(reserved_bytes)
            .saturating_sub(mesh_capacity_bytes(hw))
    } else {
        0
    };
    let owner_ceiling = total_bytes
        .saturating_sub(reserved_bytes)
        .saturating_sub(platform_reserve_bytes);
    // The budget never exceeds what the platform leaves to the owner; the
    // clamp only keeps the invariant if a survey ever reports otherwise.
    let usable_bytes = budget
        .saturating_sub(safety_margin_bytes)
        .min(owner_ceiling);
    let configured_reserve_bytes = owner_ceiling.saturating_sub(usable_bytes);
    // The RAM-backed share of the local budget: on an accelerator host it is
    // the RAM credit, whole under a `max_vram_gb` cap since the cap bounds
    // device memory, and none without host-RAM offload; on a CPU-only host
    // it is the whole budget, which the cap does bound.
    let ram_offload_bytes = local_ram_share_bytes(hw, max_vram_gb, host_ram_offload);
    AdvertisedMemory {
        total_bytes,
        reserved_bytes,
        platform_reserve_bytes,
        configured_reserve_bytes,
        usable_bytes,
        system_ram_bytes: hw.system_ram_bytes,
        ram_offload_bytes,
    }
}

/// Sum of the enumerated device memory and of the reserved bytes the platform
/// reported for it, with the same precedence as `mesh_capacity_bytes`: the
/// per-device facts first, the legacy per-GPU lists otherwise.
fn enumerated_device_memory(hw: &HardwareSurvey) -> (u64, u64) {
    if !hw.gpus.is_empty() {
        let gpus = || crate::hardware::memory_bearing_gpus(&hw.gpus);
        let vram = gpus().map(|gpu| gpu.vram_bytes).sum();
        let reserved = gpus().filter_map(|gpu| gpu.reserved_bytes).sum();
        return (vram, reserved);
    }
    let vram = hw.gpu_vram.iter().sum();
    let reserved = hw.gpu_reserved.iter().flatten().sum();
    (vram, reserved)
}

pub use skippy_config::capacity::{
    BUILTIN_SAFETY_MARGIN_GB, safety_margin_bytes, safety_margin_mib,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuFacts;

    fn gpu(vram_bytes: u64, reserved_bytes: Option<u64>, unified_memory: bool) -> GpuFacts {
        GpuFacts {
            vram_bytes,
            reserved_bytes,
            unified_memory,
            ..GpuFacts::default()
        }
    }

    #[test]
    fn only_independent_accelerator_memory_admits_a_split() {
        // A CPU-only host: no enumerated accelerator memory, RAM is the only
        // memory it serves from, so a device share has nowhere to live.
        let cpu_only = HardwareSurvey {
            vram_bytes: 32_000_000_000,
            system_ram_bytes: Some(32_000_000_000),
            ram_offload_bytes: 32_000_000_000,
            ..HardwareSurvey::default()
        };
        assert!(!has_independent_accelerator_memory(&cpu_only));

        // A unified-memory SoC: the device share is the system memory.
        let soc = HardwareSurvey {
            vram_bytes: 16_000_000_000,
            is_soc: true,
            gpus: vec![gpu(16_000_000_000, None, true)],
            ..HardwareSurvey::default()
        };
        assert!(!has_independent_accelerator_memory(&soc));

        // A discrete card holds device memory of its own.
        let discrete = HardwareSurvey {
            vram_bytes: 12_000_000_000,
            gpu_vram: vec![12_000_000_000],
            gpus: vec![gpu(12_000_000_000, None, false)],
            ..HardwareSurvey::default()
        };
        assert!(has_independent_accelerator_memory(&discrete));
    }

    #[test]
    fn discrete_gpu_breakdown_itemizes_driver_reserve_margin_and_offload() {
        // 12 GB device, 0.5 GB driver reserve, 2 GB margin, 32 GB host:
        // 9.5 GB usable, and the 18 GB RAM credit stays a local-only item.
        let hw = HardwareSurvey {
            vram_bytes: 30_000_000_000,
            gpu_vram: vec![12_000_000_000],
            gpu_reserved: vec![Some(500_000_000)],
            gpus: vec![gpu(12_000_000_000, Some(500_000_000), false)],
            system_ram_bytes: Some(32_000_000_000),
            ram_offload_bytes: 18_000_000_000,
            ..HardwareSurvey::default()
        };

        let memory = advertised_memory(&hw, None, 2_000_000_000, true);

        assert_eq!(
            memory,
            AdvertisedMemory {
                total_bytes: 12_000_000_000,
                reserved_bytes: 500_000_000,
                platform_reserve_bytes: 0,
                configured_reserve_bytes: 2_000_000_000,
                usable_bytes: 9_500_000_000,
                system_ram_bytes: Some(32_000_000_000),
                ram_offload_bytes: 18_000_000_000,
            }
        );
        assert_breakdown_adds_up(&memory);
    }

    #[test]
    fn max_vram_cap_remainder_lands_in_the_configured_reserve() {
        // 40 GB device, 1 GB driver reserve, capped at 32 GB, 2 GB margin:
        // 30 GB usable, and the owner withholds the 7 GB cap remainder plus
        // the 2 GB margin.
        let hw = HardwareSurvey {
            vram_bytes: 491_000_000_000,
            gpu_vram: vec![40_000_000_000],
            gpu_reserved: vec![Some(1_000_000_000)],
            gpus: vec![gpu(40_000_000_000, Some(1_000_000_000), false)],
            ..HardwareSurvey::default()
        };

        let memory = advertised_memory(&hw, Some(32.0), 2_000_000_000, true);

        assert_eq!(memory.total_bytes, 40_000_000_000);
        assert_eq!(memory.reserved_bytes, 1_000_000_000);
        assert_eq!(memory.configured_reserve_bytes, 9_000_000_000);
        assert_eq!(memory.usable_bytes, 30_000_000_000);
        assert_breakdown_adds_up(&memory);
    }

    #[test]
    fn max_vram_cap_leaves_the_ram_backed_share_of_the_local_budget_whole() {
        // 12 GB device credited to 30 GB with RAM: the cap bounds the device
        // memory, so the 18 GB RAM share stays whole whether the cap sits
        // above the device memory or under it.
        let hw = HardwareSurvey {
            vram_bytes: 30_000_000_000,
            gpu_vram: vec![12_000_000_000],
            gpu_reserved: vec![None],
            gpus: vec![gpu(12_000_000_000, None, false)],
            system_ram_bytes: Some(32_000_000_000),
            ram_offload_bytes: 18_000_000_000,
            ..HardwareSurvey::default()
        };

        assert_eq!(
            advertised_memory(&hw, None, 0, true).ram_offload_bytes,
            18_000_000_000
        );
        assert_eq!(
            advertised_memory(&hw, Some(20.0), 0, true).ram_offload_bytes,
            18_000_000_000
        );
        assert_eq!(
            advertised_memory(&hw, Some(8.0), 0, true).ram_offload_bytes,
            18_000_000_000
        );
        assert_eq!(
            advertised_memory(&hw, Some(8.0), 0, false).ram_offload_bytes,
            0
        );
    }

    #[test]
    fn unified_memory_breakdown_reports_the_working_set_as_total() {
        // The Metal survey reports the recommended working set as the device
        // memory with no driver reserve, so only the margin is withheld.
        let hw = HardwareSurvey {
            vram_bytes: 96_000_000_000,
            is_soc: true,
            gpu_vram: vec![96_000_000_000],
            gpu_reserved: vec![None],
            gpus: vec![gpu(96_000_000_000, None, true)],
            ..HardwareSurvey::default()
        };

        let memory = advertised_memory(&hw, None, 2_000_000_000, true);

        assert_eq!(memory.total_bytes, 96_000_000_000);
        assert_eq!(memory.reserved_bytes, 0);
        assert_eq!(memory.platform_reserve_bytes, 0);
        assert_eq!(memory.configured_reserve_bytes, 2_000_000_000);
        assert_eq!(memory.usable_bytes, 94_000_000_000);
        assert_eq!(memory.ram_offload_bytes, 0);
        assert_breakdown_adds_up(&memory);
    }

    #[test]
    fn tegra_shaped_survey_reports_the_platform_share_as_platform_reserve() {
        // The Tegra collector reports physical RAM as the device memory and
        // budgets 90% of it without a driver reserve: the 10% it keeps back
        // is platform policy, not an owner setting.
        let hw = HardwareSurvey {
            vram_bytes: 57_600_000_000,
            is_soc: true,
            gpu_vram: vec![64_000_000_000],
            gpu_reserved: Vec::new(),
            system_ram_bytes: Some(64_000_000_000),
            ..HardwareSurvey::default()
        };

        let memory = advertised_memory(&hw, None, 0, true);

        assert_eq!(memory.total_bytes, 64_000_000_000);
        assert_eq!(memory.reserved_bytes, 0);
        assert_eq!(memory.platform_reserve_bytes, 6_400_000_000);
        assert_eq!(memory.configured_reserve_bytes, 0);
        assert_eq!(memory.usable_bytes, 57_600_000_000);
        assert_eq!(memory.ram_offload_bytes, 0);
        assert_breakdown_adds_up(&memory);

        // The owner's margin and cap still land in the configured reserve,
        // on top of the platform share.
        let memory = advertised_memory(&hw, Some(32.0), 2_000_000_000, true);

        assert_eq!(memory.platform_reserve_bytes, 6_400_000_000);
        assert_eq!(memory.usable_bytes, 30_000_000_000);
        assert_eq!(memory.configured_reserve_bytes, 27_600_000_000);
        assert_breakdown_adds_up(&memory);
    }

    #[test]
    fn cpu_only_host_without_cap_advertises_an_empty_breakdown() {
        // No accelerator memory to itemize; the RAM-backed local budget is
        // still reported, as an informational item.
        let hw = HardwareSurvey {
            vram_bytes: 24_000_000_000,
            system_ram_bytes: Some(32_000_000_000),
            ram_offload_bytes: 24_000_000_000,
            ..HardwareSurvey::default()
        };

        let memory = advertised_memory(&hw, None, 2_000_000_000, true);

        assert_eq!(
            memory,
            AdvertisedMemory {
                total_bytes: 0,
                reserved_bytes: 0,
                platform_reserve_bytes: 0,
                configured_reserve_bytes: 0,
                usable_bytes: 0,
                system_ram_bytes: Some(32_000_000_000),
                ram_offload_bytes: 24_000_000_000,
            }
        );
    }

    #[test]
    fn explicit_cpu_budget_is_the_whole_total_of_a_cpu_only_host() {
        // A 1 GB bounded budget under a 2 GB margin: nothing usable, and the
        // whole bounded budget counts as withheld by the owner.
        let hw = HardwareSurvey {
            vram_bytes: 16_000_000_000,
            ..HardwareSurvey::default()
        };

        let memory = advertised_memory(&hw, Some(1.0), 2_000_000_000, true);

        assert_eq!(memory.total_bytes, 1_000_000_000);
        assert_eq!(memory.usable_bytes, 0);
        assert_eq!(memory.configured_reserve_bytes, 1_000_000_000);
        assert_breakdown_adds_up(&memory);
    }

    #[test]
    fn discrete_gpu_local_fit_stays_on_the_device_unless_ram_offload_is_opted_in() {
        // The survey of a 12 GB RTX 4070 Ti in a 31 GiB Windows host: the
        // RAM credit takes the budget to 31.4 GB against 12.9 GB of device.
        let hw = HardwareSurvey {
            vram_bytes: 31_427_447_193,
            gpu_vram: vec![12_878_610_432],
            gpu_reserved: vec![None],
            gpus: vec![gpu(12_878_610_432, None, false)],
            system_ram_bytes: Some(33_488_429_056),
            ram_offload_bytes: 18_548_836_761,
            ..HardwareSurvey::default()
        };

        assert_eq!(local_fit_capacity_bytes(&hw, None, false), 12_878_610_432);
        assert_eq!(local_fit_capacity_bytes(&hw, None, true), 31_427_447_193);
        assert_eq!(advertised_memory(&hw, None, 0, false).ram_offload_bytes, 0);
        assert_eq!(
            advertised_memory(&hw, None, 0, true).ram_offload_bytes,
            18_548_836_761
        );
        // The announcement does not depend on the local choice.
        assert_eq!(
            advertised_memory(&hw, None, 0, false).usable_bytes,
            advertised_memory(&hw, None, 0, true).usable_bytes
        );
    }

    #[test]
    fn a_max_vram_cap_still_bounds_the_device_only_local_fit() {
        let hw = HardwareSurvey {
            vram_bytes: 30_000_000_000,
            gpu_vram: vec![12_000_000_000],
            gpu_reserved: vec![Some(500_000_000)],
            gpus: vec![gpu(12_000_000_000, Some(500_000_000), false)],
            ram_offload_bytes: 18_000_000_000,
            ..HardwareSurvey::default()
        };

        assert_eq!(local_fit_capacity_bytes(&hw, None, false), 11_500_000_000);
        assert_eq!(
            local_fit_capacity_bytes(&hw, Some(8.0), false),
            8_000_000_000
        );
    }

    #[test]
    fn a_max_vram_cap_bounds_the_device_and_host_ram_offload_adds_its_credit() {
        // The host in #3179: an RTX 3080 (10 GB) with a 35.7 GB RAM-backed
        // budget, served with `--max-vram 6`: 6 GB of device plus the RAM.
        let hw = HardwareSurvey {
            vram_bytes: 45_700_000_000,
            gpu_vram: vec![10_000_000_000],
            gpu_reserved: vec![Some(300_000_000)],
            gpus: vec![gpu(10_000_000_000, Some(300_000_000), false)],
            ram_offload_bytes: 35_700_000_000,
            ..HardwareSurvey::default()
        };

        assert_eq!(
            local_fit_capacity_bytes(&hw, Some(6.0), true),
            41_700_000_000
        );
        assert_eq!(local_ram_share_bytes(&hw, Some(6.0), true), 35_700_000_000);
        assert_eq!(
            host_ram_offload_gain_bytes(&hw, Some(6.0), false),
            35_700_000_000
        );
        // A cap above the card leaves the device memory as it is.
        assert_eq!(
            local_fit_capacity_bytes(&hw, Some(64.0), true),
            45_700_000_000
        );
        // The mesh still only hears about the capped device memory.
        assert_eq!(advertised_capacity_bytes(&hw, Some(6.0)), 6_000_000_000);
        // A zero cap is how clients and runtime-less nodes serve nothing.
        assert_eq!(local_fit_capacity_bytes(&hw, Some(0.0), true), 0);
        assert_eq!(local_ram_share_bytes(&hw, Some(0.0), true), 0);
    }

    #[test]
    fn a_max_vram_cap_still_bounds_the_whole_budget_where_ram_is_the_device() {
        let cpu_only = HardwareSurvey {
            vram_bytes: 24_000_000_000,
            ram_offload_bytes: 24_000_000_000,
            ..HardwareSurvey::default()
        };
        assert_eq!(
            local_fit_capacity_bytes(&cpu_only, Some(8.0), true),
            8_000_000_000
        );
        assert_eq!(
            local_ram_share_bytes(&cpu_only, Some(8.0), true),
            8_000_000_000
        );

        let unified = HardwareSurvey {
            vram_bytes: 96_000_000_000,
            is_soc: true,
            gpu_vram: vec![128_000_000_000],
            gpu_reserved: vec![None],
            gpus: vec![gpu(128_000_000_000, None, true)],
            ..HardwareSurvey::default()
        };
        assert_eq!(
            local_fit_capacity_bytes(&unified, Some(32.0), true),
            32_000_000_000
        );
        assert_eq!(
            local_fit_capacity_bytes(&unified, Some(32.0), false),
            32_000_000_000
        );
    }

    #[test]
    fn cpu_only_and_unified_hosts_keep_their_budget_without_ram_offload() {
        // No accelerator to spill from: RAM is the only memory a CPU host
        // serves from, and a unified host's budget already is its memory.
        let cpu_only = HardwareSurvey {
            vram_bytes: 24_000_000_000,
            system_ram_bytes: Some(32_000_000_000),
            ram_offload_bytes: 24_000_000_000,
            ..HardwareSurvey::default()
        };
        assert_eq!(
            local_fit_capacity_bytes(&cpu_only, None, false),
            24_000_000_000
        );
        assert_eq!(
            advertised_memory(&cpu_only, None, 0, false).ram_offload_bytes,
            24_000_000_000
        );

        let unified = HardwareSurvey {
            vram_bytes: 96_000_000_000,
            is_soc: true,
            gpu_vram: vec![96_000_000_000],
            gpu_reserved: vec![None],
            gpus: vec![gpu(96_000_000_000, None, true)],
            ..HardwareSurvey::default()
        };
        assert_eq!(
            local_fit_capacity_bytes(&unified, None, false),
            local_fit_capacity_bytes(&unified, None, true)
        );
    }

    #[test]
    fn the_offload_gain_and_ram_share_follow_the_setting_where_it_can_change_anything() {
        let discrete = HardwareSurvey {
            vram_bytes: 31_427_447_193,
            gpu_vram: vec![12_878_610_432],
            gpu_reserved: vec![None],
            gpus: vec![gpu(12_878_610_432, None, false)],
            system_ram_bytes: Some(33_488_429_056),
            ram_offload_bytes: 18_548_836_761,
            ..HardwareSurvey::default()
        };
        assert_eq!(
            host_ram_offload_gain_bytes(&discrete, None, false),
            18_548_836_761
        );
        assert_eq!(host_ram_offload_gain_bytes(&discrete, None, true), 0);
        assert_eq!(local_ram_share_bytes(&discrete, None, false), 0);
        assert_eq!(local_ram_share_bytes(&discrete, None, true), 18_548_836_761);

        // A CPU-only host, even with a `max_vram_gb` cap that gives it a
        // non-zero budget, has nothing to gain: RAM already is its budget.
        let cpu_only = HardwareSurvey {
            vram_bytes: 24_000_000_000,
            ram_offload_bytes: 24_000_000_000,
            ..HardwareSurvey::default()
        };
        assert_eq!(host_ram_offload_gain_bytes(&cpu_only, None, false), 0);
        assert_eq!(host_ram_offload_gain_bytes(&cpu_only, Some(8.0), false), 0);
        assert_eq!(
            local_ram_share_bytes(&cpu_only, None, false),
            24_000_000_000
        );

        let unified = HardwareSurvey {
            vram_bytes: 96_000_000_000,
            is_soc: true,
            gpu_vram: vec![96_000_000_000],
            gpu_reserved: vec![None],
            gpus: vec![gpu(96_000_000_000, None, true)],
            ..HardwareSurvey::default()
        };
        assert_eq!(host_ram_offload_gain_bytes(&unified, None, false), 0);
    }

    #[test]
    fn a_cpu_task_runtime_budgets_the_capped_host_ram_not_the_device() {
        // A discrete host: the CPU runtime can only use the RAM share, so
        // `--max-vram` bounds that share, not the device memory it cannot
        // reach. The setting that moves the local fit budget does not apply.
        let discrete = HardwareSurvey {
            vram_bytes: 31_427_447_193,
            gpu_vram: vec![12_878_610_432],
            gpu_reserved: vec![None],
            gpus: vec![gpu(12_878_610_432, None, false)],
            system_ram_bytes: Some(33_488_429_056),
            ram_offload_bytes: 18_548_836_761,
            ..HardwareSurvey::default()
        };
        assert_eq!(cpu_onnx_capacity_bytes(&discrete, None), 18_548_836_761);
        assert_eq!(cpu_onnx_capacity_bytes(&discrete, Some(6.0)), 6_000_000_000);

        // A CPU-only host and a unified-memory host already answer with the
        // local fit budget, which is the whole of the memory they serve from.
        let cpu_only = HardwareSurvey {
            vram_bytes: 24_000_000_000,
            ram_offload_bytes: 24_000_000_000,
            ..HardwareSurvey::default()
        };
        assert_eq!(cpu_onnx_capacity_bytes(&cpu_only, None), 0);

        let unified = HardwareSurvey {
            vram_bytes: 96_000_000_000,
            is_soc: true,
            gpu_vram: vec![96_000_000_000],
            gpu_reserved: vec![None],
            gpus: vec![gpu(96_000_000_000, None, true)],
            ..HardwareSurvey::default()
        };
        assert_eq!(cpu_onnx_capacity_bytes(&unified, None), 0);
    }

    fn assert_breakdown_adds_up(memory: &AdvertisedMemory) {
        assert_eq!(
            memory.total_bytes,
            memory.reserved_bytes
                + memory.platform_reserve_bytes
                + memory.configured_reserve_bytes
                + memory.usable_bytes
        );
    }
}
