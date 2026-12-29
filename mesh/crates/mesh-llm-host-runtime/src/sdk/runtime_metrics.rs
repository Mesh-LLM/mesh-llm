//! Live observations for local embedded model runtimes.

use anyhow::Result;

use super::EmbeddedServeHandle;

/// One observation of the native shared attention pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedKvPool {
    pub used_cells: u64,
    pub total_cells: u64,
    pub captured_at_unix_ms: u64,
}

/// Byte gauges and cumulative activity for an enabled KV cache tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheTier {
    pub used_bytes: Option<u64>,
    pub budget_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: Option<u64>,
    pub bytes_written: Option<u64>,
}

impl From<skippy_serving::CacheTierSnapshot> for CacheTier {
    fn from(value: skippy_serving::CacheTierSnapshot) -> Self {
        Self {
            used_bytes: value.used_bytes,
            budget_bytes: value.budget_bytes,
            hits: value.hits,
            misses: value.misses,
            bytes_read: value.bytes_read,
            bytes_written: value.bytes_written,
        }
    }
}

/// Gauges for a single loaded runtime instance. Availability varies by backend.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeMetrics {
    pub instance_id: String,
    pub captured_at_unix_ms: u64,
    /// Live cell occupancy, including retained resident cells.
    pub shared_kv_pool: Option<SharedKvPool>,
    /// Optional host RAM cache owned by this instance.
    pub l2: Option<CacheTier>,
    /// Optional disk cache shared by the local node's runtimes.
    pub l3: Option<CacheTier>,
    /// Requests admitted to the model's generation scheduler.
    pub active_requests: Option<u64>,
    /// Requests queued at the model's generation admission gate.
    pub waiting_requests: Option<u64>,
    /// Aggregate generated text tokens per second in the most recent measured interval.
    pub decode_tokens_per_second: Option<f64>,
    /// End of the measured decode interval, including when the rate is cached.
    pub decode_captured_at_unix_ms: Option<u64>,
}

impl RuntimeMetrics {
    pub(crate) fn from_skippy(
        instance_id: &str,
        snapshot: skippy_serving::RuntimeMetricsSnapshot,
    ) -> Option<Self> {
        let unix_ms = crate::runtime::unix_nanos_to_unix_ms;
        Some(Self {
            instance_id: instance_id.to_owned(),
            captured_at_unix_ms: unix_ms(snapshot.captured_at_unix_nanos)?,
            shared_kv_pool: snapshot.shared_kv_pool.and_then(|pool| {
                Some(SharedKvPool {
                    used_cells: pool.used_cells,
                    total_cells: pool.total_cells,
                    captured_at_unix_ms: unix_ms(pool.captured_at_unix_nanos)?,
                })
            }),
            l2: snapshot.l2.map(CacheTier::from),
            l3: snapshot.l3.map(CacheTier::from),
            active_requests: u64::try_from(snapshot.active_requests).ok(),
            waiting_requests: u64::try_from(snapshot.waiting_requests).ok(),
            decode_tokens_per_second: snapshot.decode_tokens_per_second,
            decode_captured_at_unix_ms: snapshot.decode_captured_at_unix_nanos.and_then(unix_ms),
        })
    }
}

impl EmbeddedServeHandle {
    /// Read the latest observations for an exact serving ID in this process.
    ///
    /// # Errors
    /// Returns an error after shutdown or when the embedded node is unavailable.
    pub fn runtime_metrics(&self, model: &str) -> Result<Vec<RuntimeMetrics>> {
        let collector = self.native_node()?.runtime_data_collector();
        Ok(collector.with_runtime_status(|status| {
            status
                .active_runtime_instances
                .iter()
                .filter(|(_, serving_id)| serving_id.as_str() == model)
                .filter_map(|(instance_id, _)| status.runtime_metrics_by_instance.get(instance_id))
                .cloned()
                .collect()
        }))
    }
}
