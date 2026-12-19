use crate::{FfiError, MeshNodeHandle};
use mesh_llm_sdk::runtime_metrics;

#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct SharedKvPoolNative {
    pub used_cells: u64,
    pub total_cells: u64,
    pub captured_at_unix_ms: u64,
}

#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct RuntimeMetricsNative {
    pub instance_id: String,
    pub captured_at_unix_ms: u64,
    pub shared_kv_pool: Option<SharedKvPoolNative>,
    pub active_requests: Option<u64>,
    pub waiting_requests: Option<u64>,
    pub decode_tokens_per_second: Option<f64>,
    pub decode_captured_at_unix_ms: Option<u64>,
}

impl From<runtime_metrics::RuntimeMetrics> for RuntimeMetricsNative {
    fn from(value: runtime_metrics::RuntimeMetrics) -> Self {
        Self {
            instance_id: value.instance_id,
            captured_at_unix_ms: value.captured_at_unix_ms,
            shared_kv_pool: value.shared_kv_pool.map(|pool| SharedKvPoolNative {
                used_cells: pool.used_cells,
                total_cells: pool.total_cells,
                captured_at_unix_ms: pool.captured_at_unix_ms,
            }),
            active_requests: value.active_requests,
            waiting_requests: value.waiting_requests,
            decode_tokens_per_second: value.decode_tokens_per_second,
            decode_captured_at_unix_ms: value.decode_captured_at_unix_ms,
        }
    }
}

#[uniffi::export]
impl MeshNodeHandle {
    pub fn runtime_metrics(&self, model: String) -> Result<Vec<RuntimeMetricsNative>, FfiError> {
        let node = self
            .node
            .lock()
            .map_err(|error| FfiError::HostUnavailable(error.to_string()))?;
        let node = node
            .as_ref()
            .ok_or_else(|| FfiError::HostUnavailable("node is not running".into()))?;
        Ok(node
            .runtime_metrics(&model)
            .map_err(|error| FfiError::HostUnavailable(error.to_string()))?
            .into_iter()
            .map(RuntimeMetricsNative::from)
            .collect())
    }
}
