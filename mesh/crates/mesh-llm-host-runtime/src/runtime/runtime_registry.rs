use super::capacity::{
    RuntimeCapacityLedger, RuntimeCapacityPool, RuntimeCapacityRequest, RuntimeCapacityReservation,
    runtime_model_required_bytes,
};
use super::{
    StartupPinnedGpuTarget, add_serving_assignment, advertise_model_ready,
    remove_serving_assignment, set_advertised_model_context,
    set_runtime_verified_served_model_capabilities, withdraw_advertised_model,
};
use crate::{mesh, models};
use anyhow::Result;
use skippy_inference_api::thinking::ThinkingControls;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub(super) type RuntimeInstanceRegistry =
    Arc<tokio::sync::Mutex<HashMap<String, BTreeMap<String, RuntimeInstanceMetadata>>>>;

pub(super) struct RuntimeInstanceMetadata {
    context_length: Option<u32>,
    thinking_efforts: Option<Vec<String>>,
    /// The instance issues inference receipts.
    receipts: bool,
    owns_host_claim: bool,
}

#[derive(Clone, Copy)]
pub(super) struct RuntimeCapacityTarget<'a> {
    pub(super) compact_meta: Option<&'a models::gguf::GgufCompactMeta>,
    pub(super) pinned_gpu: Option<&'a StartupPinnedGpuTarget>,
    pub(super) device_override: Option<&'a str>,
    pub(super) cpu_onnx: bool,
    pub(super) node_capacity_bytes: u64,
    /// The Laya CPU budget: the safe system-RAM share when the global
    /// host-RAM offload setting is off.
    pub(super) host_ram_capacity_bytes: u64,
    /// The CPU task-runtime budget: the capped safe system-RAM share,
    /// independent of the offload setting. Zero where the node budget
    /// already answers for CPU execution.
    pub(super) cpu_onnx_capacity_bytes: u64,
}

pub(super) struct RuntimeModelRegistration<'a> {
    pub primary_model_name: &'a str,
    pub model_name: &'a str,
    pub instance_id: &'a str,
    pub context_length: Option<u32>,
    pub thinking: Option<&'a ThinkingControls>,
    pub backend: Option<Arc<dyn skippy_inference_api::InferenceBackend>>,
    /// The task families this instance runs outside the backend trait.
    pub task_executor:
        Option<Arc<dyn crate::mesh::native_inference::task_executor::NativeTaskExecutor>>,
    pub port: u16,
    /// Startup tasks hold their own claim across backend replacements.
    pub dynamic_api_port: Option<u16>,
    pub capabilities: models::ModelCapabilities,
    pub workload_class: mesh::ModelWorkloadClass,
    pub discovery_metadata: Option<&'a skippy_inference_api::ModelMetadata>,
    /// The instance issues inference receipts.
    pub receipts: bool,
}

pub(super) fn next_runtime_instance_id(next_sequence: &mut u64) -> String {
    let instance_id = format!("runtime-{}", *next_sequence);
    *next_sequence = next_sequence.saturating_add(1);
    instance_id
}

pub(super) fn runtime_capacity_pool(
    pinned_gpu: Option<&StartupPinnedGpuTarget>,
) -> RuntimeCapacityPool {
    pinned_gpu
        .map(|gpu| RuntimeCapacityPool::PinnedGpu(gpu.stable_id.clone()))
        .unwrap_or(RuntimeCapacityPool::Node)
}

pub(super) fn runtime_capacity_for_model(
    target: RuntimeCapacityTarget<'_>,
) -> (RuntimeCapacityPool, u64) {
    let host_ram_capacity = if target.cpu_onnx
        || super::local_clef::uses_cpu(target.compact_meta, target.device_override)
    {
        target.cpu_onnx_capacity_bytes
    } else if super::local_laya::is_laya(target.compact_meta) {
        if let Some(device) = target.device_override
            && !device.eq_ignore_ascii_case("cpu")
        {
            let pinned_gpu = target
                .pinned_gpu
                .filter(|gpu| gpu.backend_device.eq_ignore_ascii_case(device));
            return (
                runtime_capacity_pool(pinned_gpu),
                target.node_capacity_bytes,
            );
        }
        target.host_ram_capacity_bytes
    } else {
        return (
            runtime_capacity_pool(target.pinned_gpu),
            target.node_capacity_bytes,
        );
    };

    if host_ram_capacity > 0 {
        (RuntimeCapacityPool::HostRam, host_ram_capacity)
    } else {
        (RuntimeCapacityPool::Node, target.node_capacity_bytes)
    }
}

pub(super) fn runtime_capacity_request_for_model(
    instance_id: &str,
    model_name: &str,
    target: RuntimeCapacityTarget<'_>,
    model_bytes: u64,
) -> RuntimeCapacityRequest {
    let (pool, capacity_bytes) = runtime_capacity_for_model(target);
    RuntimeCapacityRequest {
        instance_id: instance_id.to_string(),
        model_name: model_name.to_string(),
        capacity_bytes,
        pool,
        required_bytes: runtime_model_required_bytes(model_bytes),
    }
}

pub(super) fn reserve_runtime_capacity_for_model(
    ledger: &RuntimeCapacityLedger,
    instance_id: &str,
    model_name: &str,
    target: RuntimeCapacityTarget<'_>,
    model_bytes: u64,
) -> Result<RuntimeCapacityReservation> {
    ledger
        .reserve(runtime_capacity_request_for_model(
            instance_id,
            model_name,
            target,
            model_bytes,
        ))
        .map_err(Into::into)
}

pub(super) async fn register_runtime_instance(
    registry: &RuntimeInstanceRegistry,
    node: &mesh::Node,
    registration: RuntimeModelRegistration<'_>,
) {
    let RuntimeModelRegistration {
        primary_model_name,
        model_name,
        instance_id,
        context_length,
        thinking,
        backend,
        task_executor,
        port,
        dynamic_api_port,
        capabilities,
        workload_class,
        discovery_metadata,
        receipts,
    } = registration;
    // Mesh advertises the effort values it observed as strings, so it maps the
    // runtime's typed efforts once and reuses the result for both the native
    // backend registration and the runtime-instance metadata below.
    let thinking_efforts = thinking.map(|controls| {
        controls
            .efforts
            .iter()
            .map(|effort| effort.as_str().to_string())
            .collect::<Vec<_>>()
    });
    node.register_native_backend(
        model_name,
        instance_id,
        port,
        backend,
        thinking_efforts.clone(),
        task_executor,
    )
    .await;
    let (claim_port, was_empty, context_changed, next_context, next_efforts, model_receipts) = {
        let mut guard = registry.lock().await;
        let instances = guard.entry(model_name.to_string()).or_default();
        let previous_context = runtime_registry_model_context(instances);
        let was_empty = instances.is_empty();
        let (owns_host_claim, claim_port) = match instances.get(instance_id) {
            Some(instance) => (instance.owns_host_claim, None),
            None => (dynamic_api_port.is_some(), dynamic_api_port),
        };
        instances.insert(
            instance_id.to_string(),
            RuntimeInstanceMetadata {
                context_length,
                thinking_efforts: thinking_efforts.clone(),
                receipts,
                owns_host_claim,
            },
        );
        let next_context = runtime_registry_model_context(instances);
        node.runtime_data_producer
            .publish_runtime_instance_registered(model_name, instance_id);
        (
            claim_port,
            was_empty,
            previous_context != next_context,
            next_context,
            model_thinking_efforts(instances),
            model_issues_receipts(instances),
        )
    };

    if let Some(api_port) = claim_port {
        node.claim_host_role(mesh::HostRoleClaim::LocalModel, api_port)
            .await;
    }
    if context_changed {
        set_advertised_model_context(node, model_name, next_context).await;
    }
    // Before the model is routable, and again for every later instance: a
    // second instance without receipts ends the model's advertisement. The
    // thinking-efforts update below gossips it.
    node.set_issues_receipts(model_name, model_receipts);
    if was_empty {
        add_serving_assignment(node, primary_model_name, model_name).await;
        set_runtime_verified_served_model_capabilities(
            node,
            primary_model_name,
            model_name,
            capabilities,
            workload_class,
            discovery_metadata,
        )
        .await;
    }
    set_advertised_thinking_efforts(node, model_name, next_efforts).await;
    if was_empty {
        advertise_model_ready(node, primary_model_name, model_name, "").await;
    }
}

pub(super) async fn unregister_runtime_instance(
    registry: &RuntimeInstanceRegistry,
    node: &mesh::Node,
    model_name: &str,
    instance_id: &str,
) -> bool {
    let (release_claim, became_empty, context_changed, next_context, next_efforts, next_receipts) = {
        let mut guard = registry.lock().await;
        let Some(instances) = guard.get_mut(model_name) else {
            return false;
        };
        let previous_context = runtime_registry_model_context(instances);
        let Some(removed) = instances.remove(instance_id) else {
            return false;
        };
        node.runtime_data_producer
            .publish_runtime_instance_unregistered(instance_id);
        let next_context = runtime_registry_model_context(instances);
        let next_efforts = model_thinking_efforts(instances);
        let next_receipts = model_issues_receipts(instances);
        let became_empty = instances.is_empty();
        if became_empty {
            guard.remove(model_name);
        }
        (
            removed.owns_host_claim,
            became_empty,
            previous_context != next_context,
            next_context,
            next_efforts,
            next_receipts,
        )
    };

    node.unregister_native_backend(model_name, instance_id)
        .await;
    // The instances that remain may all issue receipts now; none remaining
    // issues none. Either branch below gossips it.
    node.set_issues_receipts(model_name, next_receipts);
    if became_empty {
        set_advertised_model_context(node, model_name, None).await;
        withdraw_advertised_model(node, model_name, "").await;
        remove_serving_assignment(node, model_name).await;
        crate::inference::skippy::forget_local_thinking(model_name);
    } else {
        set_advertised_thinking_efforts(node, model_name, next_efforts).await;
        if context_changed {
            set_advertised_model_context(node, model_name, next_context).await;
        }
    }
    if release_claim {
        node.release_host_role(mesh::HostRoleClaim::LocalModel)
            .await;
    }
    became_empty
}

pub(super) async fn rollback_serving_assignment(
    registry: &RuntimeInstanceRegistry,
    node: &mesh::Node,
    model_name: &str,
) {
    if !runtime_registry_has_model(registry, model_name).await {
        remove_serving_assignment(node, model_name).await;
    }
}

pub(super) async fn runtime_registry_has_model(
    registry: &RuntimeInstanceRegistry,
    model_name: &str,
) -> bool {
    registry
        .lock()
        .await
        .get(model_name)
        .map(|instances| !instances.is_empty())
        .unwrap_or(false)
}

pub(super) fn runtime_registry_model_context(
    instances: &BTreeMap<String, RuntimeInstanceMetadata>,
) -> Option<u32> {
    instances
        .values()
        .filter_map(|instance| instance.context_length)
        .max()
}

/// A serving ID may select several loaded profiles. Advertise levels only when
/// the same observed list applies to every instance that can receive a request.
fn model_thinking_efforts(
    instances: &BTreeMap<String, RuntimeInstanceMetadata>,
) -> Option<Vec<String>> {
    let efforts = instances.values().next()?.thinking_efforts.as_ref()?;
    instances
        .values()
        .all(|instance| instance.thinking_efforts.as_ref() == Some(efforts))
        .then(|| efforts.clone())
}

/// Whether the model these instances serve issues inference receipts. The
/// rule is the receipts advertisement's (`runtime/local/receipts.rs`).
fn model_issues_receipts(instances: &BTreeMap<String, RuntimeInstanceMetadata>) -> bool {
    super::local::receipts::model_issues_receipts(instances.values().map(|i| i.receipts))
}

async fn set_advertised_thinking_efforts(
    node: &mesh::Node,
    model_name: &str,
    efforts: Option<Vec<String>>,
) {
    node.update_served_model_descriptor(model_name, |existing| {
        let mut descriptor = existing.unwrap_or_else(|| mesh::ServedModelDescriptor {
            identity: mesh::ServedModelIdentity {
                model_name: model_name.to_string(),
                ..Default::default()
            },
            ..Default::default()
        });
        descriptor
            .metadata
            .get_or_insert_with(Default::default)
            .thinking_efforts = efforts;
        descriptor
    })
    .await;
    node.regossip().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn register(
        registry: &RuntimeInstanceRegistry,
        node: &mesh::Node,
        instance_id: &str,
        efforts: &[&str],
    ) {
        let thinking = ThinkingControls {
            // `ReasoningEffort` is a serde enum with no `FromStr`, so the test
            // spells each effort the way the wire does.
            efforts: efforts
                .iter()
                .map(|effort| {
                    serde_json::from_value(serde_json::Value::String((*effort).to_string()))
                        .expect("named reasoning effort")
                })
                .collect(),
            ..Default::default()
        };
        register_runtime_instance(
            registry,
            node,
            RuntimeModelRegistration {
                primary_model_name: "test-model",
                model_name: "test-model",
                instance_id,
                context_length: Some(8192),
                thinking: Some(&thinking),
                backend: None,
                task_executor: None,
                port: 0,
                dynamic_api_port: Some(9447),
                capabilities: Default::default(),
                workload_class: mesh::ModelWorkloadClass::CausalGeneration,
                discovery_metadata: None,
                receipts: false,
            },
        )
        .await;
    }

    #[tokio::test]
    async fn runtime_instances_keep_the_public_http_route_until_the_last_unload() {
        let host = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .unwrap();
        let client = mesh::Node::new_for_tests(mesh::NodeRole::Client)
            .await
            .unwrap();
        let registry = Arc::default();
        let role = mesh::NodeRole::Host { http_port: 9447 };

        register(&registry, &host, "one", &[]).await;
        client.sync_from_peer_for_tests(&host).await;
        let peer = client
            .peers()
            .await
            .into_iter()
            .find(|p| p.id == host.id())
            .unwrap();
        assert_eq!(peer.role, role);
        assert!(mesh::routes_http_model(&peer, "test-model"));

        register(&registry, &host, "one", &[]).await;
        register(&registry, &host, "two", &[]).await;
        assert!(!unregister_runtime_instance(&registry, &host, "test-model", "one").await);
        assert!(!unregister_runtime_instance(&registry, &host, "test-model", "one").await);
        assert_eq!(host.role().await, role);
        assert!(unregister_runtime_instance(&registry, &host, "test-model", "two").await);
        assert_eq!(host.role().await, mesh::NodeRole::Worker);

        host.claim_host_role(mesh::HostRoleClaim::PluginInference, 9447)
            .await;
        register(&registry, &host, "three", &[]).await;
        assert!(unregister_runtime_instance(&registry, &host, "test-model", "three").await);
        assert_eq!(host.role().await, role);
        host.release_host_role(mesh::HostRoleClaim::PluginInference)
            .await;
        assert_eq!(host.role().await, mesh::NodeRole::Worker);
    }

    #[tokio::test]
    async fn failed_load_only_withdraws_an_unserved_model() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .unwrap();
        let registry = Arc::default();
        add_serving_assignment(&node, "", "test-model").await;
        rollback_serving_assignment(&registry, &node, "test-model").await;
        assert!(node.serving_models().await.is_empty());
        assert_eq!(node.role().await, mesh::NodeRole::Worker);

        register(&registry, &node, "one", &[]).await;
        rollback_serving_assignment(&registry, &node, "test-model").await;
        assert_eq!(node.serving_models().await, ["test-model"]);
        assert!(unregister_runtime_instance(&registry, &node, "test-model", "one").await);
        assert_eq!(node.role().await, mesh::NodeRole::Worker);
    }

    #[tokio::test]
    async fn registering_a_model_never_promotes_a_client() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
            .await
            .unwrap();
        let registry = Arc::default();
        register(&registry, &node, "one", &[]).await;
        assert_eq!(node.role().await, mesh::NodeRole::Client);
        assert!(unregister_runtime_instance(&registry, &node, "test-model", "one").await);
        assert_eq!(node.role().await, mesh::NodeRole::Client);
    }

    async fn advertised_efforts(node: &mesh::Node) -> Option<Vec<String>> {
        node.served_model_descriptors()
            .await
            .into_iter()
            .find(|descriptor| descriptor.identity.model_name == "test-model")
            .and_then(|descriptor| descriptor.metadata)
            .and_then(|metadata| metadata.thinking_efforts)
    }

    #[tokio::test]
    async fn advertised_efforts_follow_registration_disagreement_unload_and_reload() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .unwrap();
        let registry = Arc::default();
        register(&registry, &node, "one", &["high", "low"]).await;
        assert_eq!(
            advertised_efforts(&node).await,
            Some(vec!["high".into(), "low".into()])
        );
        register(&registry, &node, "two", &["max"]).await;
        assert_eq!(advertised_efforts(&node).await, None);
        let collector = node.runtime_data_collector();
        assert_eq!(
            collector
                .runtime_status_snapshot()
                .active_runtime_instances
                .len(),
            2
        );
        assert!(!unregister_runtime_instance(&registry, &node, "test-model", "two").await);
        assert_eq!(
            collector
                .runtime_status_snapshot()
                .active_runtime_instances
                .keys()
                .collect::<Vec<_>>(),
            vec!["one"]
        );
        assert_eq!(
            advertised_efforts(&node).await,
            Some(vec!["high".into(), "low".into()])
        );
        assert!(unregister_runtime_instance(&registry, &node, "test-model", "one").await);
        assert!(
            collector
                .runtime_status_snapshot()
                .active_runtime_instances
                .is_empty()
        );
        assert!(node.served_model_descriptors().await.is_empty());
        register(&registry, &node, "three", &[]).await;
        assert_eq!(
            collector
                .runtime_status_snapshot()
                .active_runtime_instances
                .keys()
                .collect::<Vec<_>>(),
            vec!["three"]
        );
        assert_eq!(advertised_efforts(&node).await, Some(vec![]));
    }

    fn observed(efforts: &[&str]) -> RuntimeInstanceMetadata {
        RuntimeInstanceMetadata {
            context_length: Some(8192),
            thinking_efforts: Some(efforts.iter().map(|effort| (*effort).into()).collect()),
            receipts: false,
            owns_host_claim: false,
        }
    }

    #[test]
    fn thinking_efforts_preserve_probe_order_and_unknown_presence() {
        let mut instances = BTreeMap::from([("one".into(), observed(&["high", "low"]))]);
        assert_eq!(
            model_thinking_efforts(&instances),
            Some(vec!["high".into(), "low".into()])
        );
        instances.insert("one".into(), observed(&[]));
        assert_eq!(model_thinking_efforts(&instances), Some(vec![]));
        instances.get_mut("one").unwrap().thinking_efforts = None;
        assert_eq!(model_thinking_efforts(&instances), None);
        instances.clear();
        assert_eq!(model_thinking_efforts(&instances), None);
    }

    #[test]
    fn thinking_efforts_require_agreement_across_loaded_instances() {
        let mut instances = BTreeMap::from([
            ("one".into(), observed(&["low", "high"])),
            ("two".into(), observed(&["low", "high"])),
        ]);
        assert!(model_thinking_efforts(&instances).is_some());
        instances.insert("two".into(), observed(&["max"]));
        assert_eq!(model_thinking_efforts(&instances), None);
        instances.get_mut("two").unwrap().thinking_efforts = None;
        assert_eq!(model_thinking_efforts(&instances), None);
        instances.remove("two");
        assert_eq!(
            model_thinking_efforts(&instances),
            Some(vec!["low".into(), "high".into()])
        );
    }

    fn metadata(architecture: &str) -> models::gguf::GgufCompactMeta {
        models::gguf::GgufCompactMeta {
            architecture: architecture.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn laya_pool_uses_architecture_and_resolved_device() {
        let laya = metadata("laya");
        let llama_named_laya = metadata("llama");
        let gpu = StartupPinnedGpuTarget {
            unified_memory: false,
            index: 0,
            stable_id: "gpu-a".to_string(),
            backend_device: "CUDA0".to_string(),
            vram_bytes: 1_000,
            reserved_bytes: None,
        };

        let target = RuntimeCapacityTarget {
            compact_meta: Some(&laya),
            pinned_gpu: None,
            device_override: None,
            cpu_onnx: false,
            node_capacity_bytes: 1_000,
            host_ram_capacity_bytes: 800,
            cpu_onnx_capacity_bytes: 0,
        };
        assert_eq!(
            runtime_capacity_for_model(target),
            (RuntimeCapacityPool::HostRam, 800)
        );
        assert_eq!(
            runtime_capacity_for_model(RuntimeCapacityTarget {
                device_override: Some("auto"),
                ..target
            }),
            (RuntimeCapacityPool::Node, 1_000),
            "the resolved accelerator target must use accelerator capacity"
        );
        assert_eq!(
            runtime_capacity_for_model(RuntimeCapacityTarget {
                pinned_gpu: Some(&gpu),
                device_override: Some("CUDA0"),
                ..target
            }),
            (RuntimeCapacityPool::PinnedGpu("gpu-a".to_string()), 1_000)
        );
        assert_eq!(
            runtime_capacity_for_model(RuntimeCapacityTarget {
                pinned_gpu: Some(&gpu),
                device_override: Some("CPU"),
                ..target
            }),
            (RuntimeCapacityPool::HostRam, 800)
        );
        let named_laya_request = runtime_capacity_request_for_model(
            "llama",
            "Laya-compatible display name",
            RuntimeCapacityTarget {
                compact_meta: Some(&llama_named_laya),
                ..target
            },
            700,
        );
        assert_eq!(named_laya_request.pool, RuntimeCapacityPool::Node);
        assert_eq!(named_laya_request.capacity_bytes, 1_000);
        assert_eq!(
            runtime_capacity_for_model(RuntimeCapacityTarget {
                host_ram_capacity_bytes: 0,
                ..target
            }),
            (RuntimeCapacityPool::Node, 1_000),
            "missing host-RAM capacity remains unknown"
        );
    }

    #[test]
    fn cpu_clef_uses_the_capped_host_ram_budget_with_or_without_offload() {
        let clef = metadata(super::super::local_clef::CLEF_ARCHITECTURE);
        let ledger = RuntimeCapacityLedger::default();
        for host_ram_capacity_bytes in [32_000, 0] {
            let target = RuntimeCapacityTarget {
                compact_meta: Some(&clef),
                pinned_gpu: None,
                device_override: Some("CPU"),
                cpu_onnx: false,
                node_capacity_bytes: 16_000,
                host_ram_capacity_bytes,
                cpu_onnx_capacity_bytes: 4_000,
            };
            assert_eq!(
                runtime_capacity_for_model(target),
                (RuntimeCapacityPool::HostRam, 4_000)
            );
            let request = runtime_capacity_request_for_model("clef", "clef", target, 5_000);
            let error = ledger.reserve(request).unwrap_err();
            assert_eq!(error.pool, RuntimeCapacityPool::HostRam);
            assert_eq!(error.capacity_bytes, 4_000);
        }
    }

    #[test]
    fn laya_request_uses_host_ram_capacity_for_cpu_target() {
        let laya = metadata("laya");
        let request = runtime_capacity_request_for_model(
            "laya-cpu",
            "model-with-arbitrary-name",
            RuntimeCapacityTarget {
                compact_meta: Some(&laya),
                pinned_gpu: None,
                device_override: None,
                cpu_onnx: false,
                node_capacity_bytes: 4_000,
                host_ram_capacity_bytes: 800,
                cpu_onnx_capacity_bytes: 0,
            },
            700,
        );

        assert_eq!(request.pool, RuntimeCapacityPool::HostRam);
        assert_eq!(request.capacity_bytes, 800);
    }

    #[test]
    fn cpu_task_runtime_admits_against_the_capped_host_ram_budget() {
        // Neither the node budget (device memory a CPU runtime cannot use)
        // nor an emptied Laya budget answers for CPU execution: the capped
        // host-RAM share does, whatever the offload setting.
        let request = runtime_capacity_request_for_model(
            "cpu-onnx",
            "minilm",
            RuntimeCapacityTarget {
                compact_meta: None,
                pinned_gpu: None,
                device_override: Some("CPU"),
                cpu_onnx: true,
                node_capacity_bytes: 31_000,
                host_ram_capacity_bytes: 0,
                cpu_onnx_capacity_bytes: 18_000,
            },
            700,
        );

        assert_eq!(request.pool, RuntimeCapacityPool::HostRam);
        assert_eq!(request.capacity_bytes, 18_000);
        // 700 bytes of bundle plus the 10% admission headroom.
        assert_eq!(request.required_bytes, 770);

        // Where the node budget already is the RAM budget (unified memory, or
        // no accelerator memory), CPU execution keeps using it.
        let unified = runtime_capacity_request_for_model(
            "cpu-onnx",
            "minilm",
            RuntimeCapacityTarget {
                compact_meta: None,
                pinned_gpu: None,
                device_override: Some("CPU"),
                cpu_onnx: true,
                node_capacity_bytes: 31_000,
                host_ram_capacity_bytes: 0,
                cpu_onnx_capacity_bytes: 0,
            },
            700,
        );
        assert_eq!(unified.pool, RuntimeCapacityPool::Node);
        assert_eq!(unified.capacity_bytes, 31_000);
    }
}
