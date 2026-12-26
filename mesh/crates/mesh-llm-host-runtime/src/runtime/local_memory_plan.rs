use std::sync::Mutex;

use crate::inference::skippy;

use super::context_planning::{
    MeasuredBufferFootprint, RuntimeResourcePlan, RuntimeResourcePlanBreakdown,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct MemoryPlanReconciliation {
    charged_compute_reserve_bytes: u64,
    measured_compute_bytes: Option<u64>,
    measured_kv_bytes: Option<u64>,
    residual_free_bytes: Option<u64>,
}

fn reconcile_memory_plan_with_measurements(
    breakdown: &RuntimeResourcePlanBreakdown,
    measured: Option<skippy_runtime::MeasuredNativeBuffers>,
) -> MemoryPlanReconciliation {
    let host_memory_observed = measured.is_some_and(|value| value.host_memory_observed);
    let mib_to_bytes = |mib: Option<f64>| mib.map(|value| (value * 1024.0 * 1024.0).round() as u64);
    let measured_compute_bytes = mib_to_bytes(measured.and_then(|value| value.compute_mib));
    let measured_kv_bytes = mib_to_bytes(measured.and_then(|value| value.kv_mib));
    let residual_free_bytes = match (
        host_memory_observed,
        measured_compute_bytes,
        measured_kv_bytes,
    ) {
        (false, Some(compute), Some(kv)) => Some(
            breakdown
                .vram_bytes
                .saturating_sub(breakdown.model_bytes)
                .saturating_sub(breakdown.projector_bytes)
                .saturating_sub(breakdown.speculative_bytes)
                .saturating_sub(compute)
                .saturating_sub(kv),
        ),
        _ => None,
    };
    MemoryPlanReconciliation {
        charged_compute_reserve_bytes: breakdown.compute_charge_bytes,
        measured_compute_bytes,
        measured_kv_bytes,
        residual_free_bytes,
    }
}

#[derive(Clone, Copy)]
pub(super) enum MemoryPlanStartPath {
    Direct,
    PackageV2,
}

/// Host-side tie between this process's measured native buffers and the plan
/// that produced them. The model key, context length, and lane count are
/// written together after model open so later planning cannot combine state
/// from two different starts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct MemoryPlanMeasurementKey(String);

impl MemoryPlanMeasurementKey {
    pub(super) fn new(value: String) -> Self {
        Self(value)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MeasuredPlanSnapshot {
    key: MemoryPlanMeasurementKey,
    footprint: MeasuredBufferFootprint,
}

static MEASURED_PLAN_SNAPSHOT: Mutex<Option<MeasuredPlanSnapshot>> = Mutex::new(None);

fn completed_measurement_snapshot(
    key: &MemoryPlanMeasurementKey,
    breakdown: &RuntimeResourcePlanBreakdown,
    measured: Option<skippy_runtime::MeasuredNativeBuffers>,
    reusable_workload: bool,
) -> Option<MeasuredPlanSnapshot> {
    if !reusable_workload {
        return None;
    }
    let measured = measured?;
    if measured.host_memory_observed {
        return None;
    }
    let mib_to_bytes = |mib: f64| (mib * 1024.0 * 1024.0).round() as u64;
    Some(MeasuredPlanSnapshot {
        key: key.clone(),
        footprint: MeasuredBufferFootprint {
            compute_bytes: mib_to_bytes(measured.compute_mib?),
            kv_bytes: mib_to_bytes(measured.kv_mib?),
            context_length: breakdown.context_length,
            lane_count: breakdown.slots as u32,
        },
    })
}

/// The explicit CPU selection and a pinned GPU both take precedence over the
/// host-wide survey when deciding which memory pool is being budgeted.
pub(super) fn selected_device_uses_unified_memory(
    device_override: Option<&str>,
    pinned_gpu: Option<&super::StartupPinnedGpuTarget>,
    host_unified_memory: bool,
) -> bool {
    if device_override.is_some_and(|device| device.eq_ignore_ascii_case("CPU")) {
        return false;
    }
    pinned_gpu.map_or(host_unified_memory, |gpu| gpu.unified_memory)
}

/// The budget the context planner may fill. On unified memory outside Metal
/// the budget is system RAM the OS and other programs share, so the
/// configured safety margin is kept out of the KV cache and compute buffers
/// the planner sizes, the reserve the node already advertises (#3165). The
/// weights are admitted against the full budget, so a model that loads keeps
/// loading; when the weights alone pass the reduced budget, the planner gets
/// just what they need and plans its minimum context. Elsewhere the budget
/// is device memory and passes through unchanged.
pub(super) fn context_planning_budget_bytes(
    capacity_bytes: u64,
    unified_memory: bool,
    safety_margin_bytes: u64,
    required_bytes: u64,
) -> u64 {
    if !unified_memory || cfg!(target_os = "macos") {
        return capacity_bytes;
    }
    capacity_bytes
        .saturating_sub(safety_margin_bytes)
        .max(required_bytes.min(capacity_bytes))
}

/// Return a completed native buffer measurement only when its model identity,
/// capacity pool, and allocation-affecting configuration all match.
pub(super) fn measured_buffers_footprint(
    key: &MemoryPlanMeasurementKey,
) -> Option<MeasuredBufferFootprint> {
    let snapshot = MEASURED_PLAN_SNAPSHOT.lock().ok()?.clone()?;
    if snapshot.key != *key || snapshot.footprint.context_length == 0 {
        return None;
    }
    Some(snapshot.footprint)
}

/// Emit the structured plan-time estimate while preserving the package-v2
/// discriminator used by existing telemetry queries.
pub(super) fn emit_memory_plan_resolved(
    model_name: &str,
    breakdown: Option<&RuntimeResourcePlanBreakdown>,
    start_path: MemoryPlanStartPath,
) {
    let Some(breakdown) = breakdown else {
        return;
    };
    let slots_source = plan_value_source(breakdown.slots_auto);
    let context_source = plan_value_source(breakdown.context_auto);

    macro_rules! emit {
        ($($package_field:tt)*) => {
            tracing::info!(
                model = model_name,
                $($package_field)*
                memory_plan.vram_bytes = breakdown.vram_bytes,
                memory_plan.model_bytes = breakdown.model_bytes,
                memory_plan.projector_bytes = breakdown.projector_bytes,
                memory_plan.speculative_bytes = breakdown.speculative_bytes,
                memory_plan.kv_budget_bytes = breakdown.kv_budget_bytes,
                memory_plan.planned_kv_bytes = breakdown.planned_kv_bytes,
                memory_plan.kv_bytes_per_token = breakdown.kv_bytes_per_token,
                memory_plan.compute_charge_bytes = breakdown.compute_charge_bytes,
                memory_plan.planning_source = breakdown.cost_authority.as_str(),
                memory_plan.measured_fit =
                    !super::context_planning::measured_rejection(breakdown),
                memory_plan.measured_fit_available =
                    breakdown.cost_authority == super::context_planning::CostAuthority::Measured,
                memory_plan.context_length = breakdown.context_length,
                memory_plan.slots = breakdown.slots,
                memory_plan.slots_source = slots_source,
                memory_plan.context_source = context_source,
                "memory plan resolved: charged estimates at plan time; compare with measured buffer_mib native events"
            )
        };
    }

    match start_path {
        MemoryPlanStartPath::Direct => emit!(),
        MemoryPlanStartPath::PackageV2 => emit!(memory_plan.package = "v2",),
    }
}

fn plan_value_source(automatic: bool) -> &'static str {
    if automatic { "auto" } else { "override" }
}

/// Whether the native buffer measurements describe the model alone. They also
/// record a DFlash draft context's allocations, and loading a draft model or an
/// MTP companion starts them over. A later load would read either as the
/// target's own KV rate, so a load with a draft is not reused for sizing.
pub(super) fn measures_only_the_model(resolved: &skippy::ResolvedSkippyConfig) -> bool {
    let speculative = &resolved.speculative;
    speculative.decode.dflash.is_none() && speculative.draft_model_path.is_none()
}

/// Reconcile a resolved plan against the native buffers captured during open.
pub(super) fn emit_measured_memory_reconciliation(
    model_name: &str,
    measurement_key: &MemoryPlanMeasurementKey,
    plan: &RuntimeResourcePlan,
    reusable_workload: bool,
) {
    let Some(breakdown) = plan.breakdown.as_ref() else {
        return;
    };
    let measured = skippy_runtime::measured_native_buffers();
    let reconciliation = reconcile_memory_plan_with_measurements(breakdown, measured);
    let completed_snapshot =
        completed_measurement_snapshot(measurement_key, breakdown, measured, reusable_workload);
    let measurement_reusable = completed_snapshot.is_some();
    if let Ok(mut snapshot) = MEASURED_PLAN_SNAPSHOT.lock() {
        *snapshot = completed_snapshot;
    }
    let memory_plan_measured =
        measured.is_some_and(|m| m.compute_mib.is_some() || m.kv_mib.is_some());
    tracing::info!(
        model = model_name,
        memory_plan.measured_available = memory_plan_measured,
        memory_plan.charged_compute_reserve_bytes = reconciliation.charged_compute_reserve_bytes,
        memory_plan.measured_compute_bytes = reconciliation.measured_compute_bytes.unwrap_or(0),
        memory_plan.measured_kv_bytes = reconciliation.measured_kv_bytes.unwrap_or(0),
        memory_plan.residual_free_bytes = reconciliation.residual_free_bytes.unwrap_or(0),
        memory_plan.measured_residual_available = reconciliation.residual_free_bytes.is_some(),
        memory_plan.measurement_reusable = measurement_reusable,
        "memory plan reconciled with measured native buffers"
    );
}

#[cfg(test)]
mod tests {
    use crate::inference::skippy::{self, test_hub};

    #[test]
    fn a_load_with_a_companion_does_not_measure_the_model() {
        let directory = tempfile::tempdir().unwrap();
        let [target, companion] =
            ["target.gguf", "heads.gguf"].map(|file| directory.path().join(file));
        std::fs::write(&target, test_hub::gguf(false)).unwrap();
        std::fs::write(&companion, test_hub::gguf(true)).unwrap();
        let measures_only_the_model = |config: &str| {
            let resolved = skippy::resolve_skippy_config_for_selector(
                skippy::SkippyConfigResolveRequest {
                    mesh_config: &toml::from_str(config).unwrap(),
                    model_id: "target",
                    model_path: &target,
                    model_bytes: 1,
                    allocatable_memory_bytes: None,
                    request_defaults: None,
                    package_generation: None,
                    compact_meta: None,
                },
                None,
            );
            super::measures_only_the_model(&resolved.unwrap())
        };

        assert!(measures_only_the_model(""));
        assert!(!measures_only_the_model(&format!(
            "[defaults.speculative]\ndraft_model_path = {:?}",
            companion.display().to_string()
        )));
    }

    #[test]
    fn memory_pool_follows_the_selected_device_on_a_mixed_host() {
        let mut pinned = super::super::StartupPinnedGpuTarget {
            unified_memory: true,
            index: 1,
            stable_id: "integrated".into(),
            backend_device: "Vulkan1".into(),
            vram_bytes: 8 * 1024 * 1024 * 1024,
            reserved_bytes: None,
        };
        assert!(super::selected_device_uses_unified_memory(
            None,
            Some(&pinned),
            false
        ));
        assert!(!super::selected_device_uses_unified_memory(
            Some("CPU"),
            Some(&pinned),
            true
        ));
        assert!(!super::selected_device_uses_unified_memory(
            Some("CPU"),
            None,
            true
        ));
        pinned.unified_memory = false;
        assert!(!super::selected_device_uses_unified_memory(
            None,
            Some(&pinned),
            true
        ));
        assert!(super::selected_device_uses_unified_memory(None, None, true));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn unified_memory_plans_context_inside_the_safety_margin() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // A Radeon 780M laptop with 6 GiB of budget and the default 2 GiB margin.
        let planned = super::context_planning_budget_bytes(6 * GIB, true, 2 * GIB, 3 * GIB);
        assert_eq!(planned, 4 * GIB);
        // Weights past the reduced budget still load, on their own size.
        let planned = super::context_planning_budget_bytes(6 * GIB, true, 2 * GIB, 5 * GIB);
        assert_eq!(planned, 5 * GIB);
    }

    #[test]
    fn device_memory_budget_is_unchanged() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(
            super::context_planning_budget_bytes(12 * GIB, false, 2 * GIB, 5 * GIB),
            12 * GIB
        );
    }

    use super::{
        MEASURED_PLAN_SNAPSHOT, MeasuredPlanSnapshot, MemoryPlanMeasurementKey,
        completed_measurement_snapshot, measured_buffers_footprint,
        reconcile_memory_plan_with_measurements,
    };
    use crate::runtime::context_planning::{MeasuredBufferFootprint, RuntimeResourcePlanBreakdown};

    #[test]
    fn measured_footprint_reads_one_coherent_plan_snapshot() {
        let mut snapshot = MEASURED_PLAN_SNAPSHOT.lock().unwrap();
        *snapshot = None;
        drop(snapshot);
        let first_key = MemoryPlanMeasurementKey::new("first".to_string());
        let second_key = MemoryPlanMeasurementKey::new("second".to_string());
        assert!(measured_buffers_footprint(&first_key).is_none());

        snapshot = MEASURED_PLAN_SNAPSHOT.lock().unwrap();
        *snapshot = Some(MeasuredPlanSnapshot {
            key: second_key,
            footprint: MeasuredBufferFootprint {
                compute_bytes: 10,
                kv_bytes: 20,
                context_length: 32768,
                lane_count: 4,
            },
        });
        drop(snapshot);
        assert!(measured_buffers_footprint(&first_key).is_none());

        snapshot = MEASURED_PLAN_SNAPSHOT.lock().unwrap();
        *snapshot = Some(MeasuredPlanSnapshot {
            key: first_key.clone(),
            footprint: MeasuredBufferFootprint {
                compute_bytes: 30,
                kv_bytes: 40,
                context_length: 8192,
                lane_count: 2,
            },
        });
        drop(snapshot);
        let footprint = measured_buffers_footprint(&first_key).expect("matching snapshot");
        assert_eq!(footprint.compute_bytes, 30);
        assert_eq!(footprint.kv_bytes, 40);
        assert_eq!(footprint.context_length, 8192);
        assert_eq!(footprint.lane_count, 2);

        snapshot = MEASURED_PLAN_SNAPSHOT.lock().unwrap();
        *snapshot = Some(MeasuredPlanSnapshot {
            key: first_key.clone(),
            footprint: MeasuredBufferFootprint {
                compute_bytes: 30,
                kv_bytes: 40,
                context_length: 0,
                lane_count: 4,
            },
        });
        drop(snapshot);
        assert!(measured_buffers_footprint(&first_key).is_none());

        *MEASURED_PLAN_SNAPSHOT.lock().unwrap() = None;
    }

    #[test]
    fn completed_snapshot_rejects_host_offload_and_incomplete_measurements() {
        let key = MemoryPlanMeasurementKey::new("config".to_string());
        let breakdown = RuntimeResourcePlanBreakdown {
            vram_bytes: 10_000,
            model_bytes: 2_000,
            projector_bytes: 0,
            speculative_bytes: 0,
            kv_budget_bytes: 6_000,
            planned_kv_bytes: 4_000,
            kv_bytes_per_token: 4,
            compute_charge_bytes: 2_000,
            usable_post_weight_budget_bytes: 10_000 - 2_000,
            recurrent_bytes: 0,
            cost_authority: crate::runtime::context_planning::CostAuthority::StaticEstimate,
            fit: crate::runtime::context_planning::direct_load_fit(
                10_000,
                2_000,
                2_000 + 2_000,
                4,
                1_000,
            ),
            slots: 4,
            context_length: 1_000,
            slots_auto: true,
            context_auto: true,
        };
        let measured = skippy_runtime::MeasuredNativeBuffers {
            compute_mib: Some(1.0),
            kv_mib: Some(2.0),
            host_memory_observed: false,
        };
        assert!(completed_measurement_snapshot(&key, &breakdown, Some(measured), true).is_some());
        // A complete four-requested-lane device measurement remains ineligible
        // when native workload metadata is unknown or clamps the actual lanes.
        assert!(completed_measurement_snapshot(&key, &breakdown, Some(measured), false).is_none());
        assert!(
            completed_measurement_snapshot(
                &key,
                &breakdown,
                Some(skippy_runtime::MeasuredNativeBuffers {
                    host_memory_observed: true,
                    ..measured
                }),
                true
            )
            .is_none()
        );
        assert!(
            completed_measurement_snapshot(
                &key,
                &breakdown,
                Some(skippy_runtime::MeasuredNativeBuffers {
                    kv_mib: None,
                    ..measured
                }),
                true
            )
            .is_none()
        );
    }

    #[test]
    fn reconciliation_uses_actual_native_buffers_and_ignores_host_offload() {
        let breakdown = RuntimeResourcePlanBreakdown {
            vram_bytes: 16 * 1024 * 1024 * 1024,
            model_bytes: 3 * 1024 * 1024 * 1024,
            projector_bytes: 0,
            speculative_bytes: 0,
            kv_budget_bytes: 0,
            planned_kv_bytes: 0,
            kv_bytes_per_token: 0,
            compute_charge_bytes: 2 * 1024 * 1024 * 1024,
            usable_post_weight_budget_bytes: (16 - 3) * 1024 * 1024 * 1024,
            recurrent_bytes: 0,
            cost_authority: crate::runtime::context_planning::CostAuthority::StaticEstimate,
            fit: crate::runtime::context_planning::direct_load_fit(
                16 * 1024 * 1024 * 1024,
                3 * 1024 * 1024 * 1024,
                (3 + 2) * 1024 * 1024 * 1024,
                4,
                16_384,
            ),
            slots: 4,
            context_length: 16_384,
            slots_auto: true,
            context_auto: true,
        };
        let measured = skippy_runtime::MeasuredNativeBuffers {
            compute_mib: Some(512.0),
            kv_mib: Some(2048.0),
            host_memory_observed: false,
        };
        let reconciled = reconcile_memory_plan_with_measurements(&breakdown, Some(measured));
        assert_eq!(reconciled.measured_compute_bytes, Some(512 * 1024 * 1024));
        assert_eq!(reconciled.measured_kv_bytes, Some(2048 * 1024 * 1024));
        assert_eq!(
            reconciled.residual_free_bytes,
            Some(10 * 1024 * 1024 * 1024 + 512 * 1024 * 1024)
        );
        let host_offloaded = reconcile_memory_plan_with_measurements(
            &breakdown,
            Some(skippy_runtime::MeasuredNativeBuffers {
                host_memory_observed: true,
                ..measured
            }),
        );
        assert_eq!(host_offloaded.residual_free_bytes, None);
    }
}
