//! The capacity a node announces, and the itemized view behind it.
//!
//! The arithmetic lives in `mesh_llm_system::capacity` so the runtime, the
//! console and the `gpus` command all derive the announced budget the same
//! way. This module re-exports it under the names the mesh code already uses,
//! and keeps the tests that exercise it through a node's startup snapshot.

pub use mesh_llm_system::capacity::AdvertisedMemory;
pub(super) use mesh_llm_system::capacity::{
    advertised_capacity_bytes, advertised_memory, cpu_onnx_capacity_bytes,
    host_ram_offload_gain_bytes, local_fit_capacity_bytes, mesh_capacity_bytes,
};

#[cfg(test)]
mod tests {
    use crate::mesh::{NodeRole, node::hardware_snapshot_for_start};
    use crate::system::hardware::{GpuFacts, HardwareSurvey};

    fn gpu(vram_bytes: u64, reserved_bytes: Option<u64>, unified_memory: bool) -> GpuFacts {
        GpuFacts {
            vram_bytes,
            reserved_bytes,
            unified_memory,
            ..GpuFacts::default()
        }
    }

    #[test]
    fn discrete_gpu_mesh_capacity_excludes_host_ram_offload_budget() {
        let hw = HardwareSurvey {
            vram_bytes: 491_000_000_000,
            gpu_vram: vec![40_000_000_000],
            gpu_reserved: vec![Some(1_000_000_000)],
            gpus: vec![gpu(40_000_000_000, Some(1_000_000_000), false)],
            ..HardwareSurvey::default()
        };

        let snapshot = hardware_snapshot_for_start(hw, &NodeRole::Worker, None, 0, true);

        assert_eq!(snapshot.vram_bytes, 39_000_000_000);
        assert_eq!(snapshot.local_runtime_capacity_bytes, 491_000_000_000);
        assert_eq!(snapshot.host_ram_capacity_bytes, 0);
    }

    #[test]
    fn local_runtime_capacity_stays_on_the_device_without_host_ram_offload() {
        // Same host as above with the default `gpu.host_ram_offload` unset:
        // the local fit plans on what the GPU holds, like the announcement.
        let hw = HardwareSurvey {
            vram_bytes: 491_000_000_000,
            gpu_vram: vec![40_000_000_000],
            gpu_reserved: vec![Some(1_000_000_000)],
            gpus: vec![gpu(40_000_000_000, Some(1_000_000_000), false)],
            ram_offload_bytes: 451_000_000_000,
            ..HardwareSurvey::default()
        };

        let snapshot = hardware_snapshot_for_start(hw, &NodeRole::Worker, None, 0, false);

        assert_eq!(snapshot.vram_bytes, 39_000_000_000);
        assert_eq!(snapshot.local_runtime_capacity_bytes, 39_000_000_000);
        assert_eq!(snapshot.host_ram_capacity_bytes, 451_000_000_000);
        assert_eq!(snapshot.memory.ram_offload_bytes, 0);
        // What the fallback message can offer: opting in would add the rest.
        assert_eq!(snapshot.host_ram_offload_gain_bytes, 452_000_000_000);
    }

    #[test]
    fn unified_memory_mesh_capacity_keeps_recommended_working_set() {
        let hw = HardwareSurvey {
            vram_bytes: 96_000_000_000,
            is_soc: true,
            gpu_vram: vec![128_000_000_000],
            gpu_reserved: vec![Some(16_000_000_000)],
            gpus: vec![gpu(128_000_000_000, Some(16_000_000_000), true)],
            ..HardwareSurvey::default()
        };

        let snapshot = hardware_snapshot_for_start(hw, &NodeRole::Worker, None, 0, true);

        assert_eq!(snapshot.vram_bytes, 96_000_000_000);
        assert_eq!(snapshot.local_runtime_capacity_bytes, 96_000_000_000);
        assert_eq!(snapshot.host_ram_capacity_bytes, 0);
    }

    #[test]
    fn missing_discrete_gpu_facts_do_not_advertise_host_ram_as_stage_capacity() {
        let hw = HardwareSurvey {
            vram_bytes: 491_000_000_000,
            is_soc: false,
            ..HardwareSurvey::default()
        };

        let snapshot = hardware_snapshot_for_start(hw, &NodeRole::Worker, None, 0, true);

        assert_eq!(snapshot.vram_bytes, 0);
        assert_eq!(snapshot.local_runtime_capacity_bytes, 491_000_000_000);
        assert_eq!(snapshot.host_ram_capacity_bytes, 0);
    }

    #[test]
    fn explicit_cpu_budget_advertises_bounded_stage_capacity() {
        let hw = HardwareSurvey {
            vram_bytes: 16_000_000_000,
            is_soc: false,
            ..HardwareSurvey::default()
        };

        let snapshot = hardware_snapshot_for_start(hw, &NodeRole::Worker, Some(1.0), 0, true);

        assert_eq!(snapshot.vram_bytes, 1_000_000_000);
        assert_eq!(snapshot.local_runtime_capacity_bytes, 1_000_000_000);
    }

    #[test]
    fn cpu_only_host_uses_node_ram_without_a_separate_host_ram_pool() {
        let hw = HardwareSurvey {
            vram_bytes: 24_000_000_000,
            ram_offload_bytes: 24_000_000_000,
            ..HardwareSurvey::default()
        };

        let snapshot = hardware_snapshot_for_start(hw, &NodeRole::Worker, None, 0, false);

        assert_eq!(snapshot.local_runtime_capacity_bytes, 24_000_000_000);
        assert_eq!(snapshot.host_ram_capacity_bytes, 0);
    }

    #[test]
    fn max_vram_caps_the_device_share_and_host_ram_offload_adds_ram_on_top() {
        // 40 GB card, 451 GB RAM credit, capped at 32 GB: the mesh sees 32 GB,
        // and with host-RAM offload the local fit plans on the 32 GB of
        // device plus the whole RAM credit, not on 32 GB in total (#3179).
        let hw = HardwareSurvey {
            vram_bytes: 491_000_000_000,
            gpu_vram: vec![40_000_000_000],
            gpu_reserved: vec![Some(1_000_000_000)],
            gpus: vec![gpu(40_000_000_000, Some(1_000_000_000), false)],
            ram_offload_bytes: 451_000_000_000,
            ..HardwareSurvey::default()
        };

        let offload =
            hardware_snapshot_for_start(hw.clone(), &NodeRole::Worker, Some(32.0), 0, true);
        assert_eq!(offload.vram_bytes, 32_000_000_000);
        assert_eq!(offload.local_runtime_capacity_bytes, 483_000_000_000);
        assert_eq!(offload.memory.ram_offload_bytes, 451_000_000_000);
        assert_eq!(offload.host_ram_offload_gain_bytes, 0);

        let device_only = hardware_snapshot_for_start(hw, &NodeRole::Worker, Some(32.0), 0, false);
        assert_eq!(device_only.vram_bytes, 32_000_000_000);
        assert_eq!(device_only.local_runtime_capacity_bytes, 32_000_000_000);
        // What the fallback message offers under the cap: the whole credit.
        assert_eq!(device_only.host_ram_offload_gain_bytes, 451_000_000_000);
    }

    #[test]
    fn a_zero_cap_leaves_no_local_budget_even_with_host_ram_offload() {
        // Clients and nodes without a native runtime start with a 0 GB cap.
        let hw = HardwareSurvey {
            vram_bytes: 491_000_000_000,
            gpu_vram: vec![40_000_000_000],
            gpu_reserved: vec![Some(1_000_000_000)],
            gpus: vec![gpu(40_000_000_000, Some(1_000_000_000), false)],
            ram_offload_bytes: 451_000_000_000,
            ..HardwareSurvey::default()
        };

        let snapshot = hardware_snapshot_for_start(hw, &NodeRole::Worker, Some(0.0), 0, true);

        assert_eq!(snapshot.vram_bytes, 0);
        assert_eq!(snapshot.local_runtime_capacity_bytes, 0);
        assert_eq!(snapshot.memory.ram_offload_bytes, 0);
    }

    #[test]
    fn snapshot_carries_the_breakdown_next_to_the_budget() {
        let hw = HardwareSurvey {
            vram_bytes: 30_000_000_000,
            gpu_vram: vec![12_000_000_000],
            gpu_reserved: vec![Some(500_000_000)],
            gpus: vec![gpu(12_000_000_000, Some(500_000_000), false)],
            ..HardwareSurvey::default()
        };

        let snapshot =
            hardware_snapshot_for_start(hw, &NodeRole::Worker, None, 2_000_000_000, true);

        assert_eq!(snapshot.vram_bytes, 11_500_000_000);
        assert_eq!(snapshot.memory.total_bytes, 12_000_000_000);
        assert_eq!(snapshot.memory.usable_bytes, 9_500_000_000);
    }
}
