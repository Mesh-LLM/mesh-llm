use super::{Node, to_napi_error};
use napi::bindgen_prelude::*;
use napi_derive::napi;

#[napi(object)]
pub struct SharedKvPool {
    pub used_cells: BigInt,
    pub total_cells: BigInt,
    pub captured_at_unix_ms: BigInt,
}

#[napi(object)]
pub struct RuntimeMetrics {
    pub instance_id: String,
    pub captured_at_unix_ms: BigInt,
    pub shared_kv_pool: Option<SharedKvPool>,
    pub active_requests: Option<BigInt>,
    pub waiting_requests: Option<BigInt>,
    pub decode_tokens_per_second: Option<f64>,
    pub decode_captured_at_unix_ms: Option<BigInt>,
}

impl From<mesh_llm_sdk::runtime_metrics::RuntimeMetrics> for RuntimeMetrics {
    fn from(value: mesh_llm_sdk::runtime_metrics::RuntimeMetrics) -> Self {
        Self {
            instance_id: value.instance_id,
            captured_at_unix_ms: BigInt::from(value.captured_at_unix_ms),
            shared_kv_pool: value.shared_kv_pool.map(|pool| SharedKvPool {
                used_cells: BigInt::from(pool.used_cells),
                total_cells: BigInt::from(pool.total_cells),
                captured_at_unix_ms: BigInt::from(pool.captured_at_unix_ms),
            }),
            active_requests: value.active_requests.map(BigInt::from),
            waiting_requests: value.waiting_requests.map(BigInt::from),
            decode_tokens_per_second: value.decode_tokens_per_second,
            decode_captured_at_unix_ms: value.decode_captured_at_unix_ms.map(BigInt::from),
        }
    }
}

#[napi]
impl Node {
    #[napi(js_name = "runtimeMetrics")]
    pub async fn runtime_metrics(&self, model: String) -> Result<Vec<RuntimeMetrics>> {
        let node = self.node.lock().await;
        let node = node
            .as_ref()
            .ok_or_else(|| Error::from_reason("node is not running"))?;
        Ok(node
            .runtime_metrics(&model)
            .map_err(to_napi_error)?
            .into_iter()
            .map(RuntimeMetrics::from)
            .collect())
    }
}
