//! Typed offline export and actual-launch ledger. Missing observations stay explicit.

use crate::command::DynResult;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct ExportManifest {
    pub schema: String,
    pub transform_version: String,
    pub raw_sha256: String,
    pub transformed_sha256: String,
    pub raw_bytes: usize,
    pub transformed_bytes: usize,
    pub entries: Vec<EntryHeader>,
    pub requested_jit: JitRequest,
    pub cuda_loaded: bool,
    /// Empty for offline export; only real probes may supply launch observations.
    pub ledger: Ledger,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EntryHeader {
    pub entry: String,
    pub header_after_parameters: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct JitOption {
    pub option: u32,
    pub name: String,
    /// Scalar value, or byte capacity for a runtime-allocated log buffer.
    pub value: u32,
    pub buffer: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct JitRequest {
    pub global_register_limit: Option<u32>,
    /// CUDA option order from Module::load_with_register_limit. No JIT was run.
    pub options: Vec<JitOption>,
}

impl JitRequest {
    pub fn new(global_register_limit: Option<u32>) -> DynResult<Self> {
        if global_register_limit.is_some_and(|limit| !(24..=256).contains(&limit) || limit % 8 != 0)
        {
            return Err("register limit must be a multiple of eight from 24 through 256".into());
        }
        let mut options = Vec::new();
        for (option, name, value, buffer) in [
            (3, "CU_JIT_INFO_LOG_BUFFER", 16 * 1024, true),
            (4, "CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES", 16 * 1024, false),
            (5, "CU_JIT_ERROR_LOG_BUFFER", 16 * 1024, true),
            (6, "CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES", 16 * 1024, false),
            (12, "CU_JIT_LOG_VERBOSE", 1, false),
        ] {
            options.push(JitOption {
                option,
                name: name.into(),
                value,
                buffer,
            });
        }
        if let Some(value) = global_register_limit {
            options.push(JitOption {
                option: 0,
                name: "CU_JIT_MAX_REGISTERS".into(),
                value,
                buffer: false,
            });
        }
        Ok(Self {
            global_register_limit,
            options,
        })
    }
}

/// Missing is different from measured zero and from not applicable.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "status", content = "value", rename_all = "snake_case")]
pub enum Observation<T> {
    Measured(T),
    Missing(String),
    NotApplicable(String),
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Ledger {
    pub rows: Vec<LedgerRow>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LedgerRow {
    pub family: String,
    pub phase: String,
    pub t: Observation<u64>,
    pub n: Observation<u64>,
    pub k: Observation<u64>,
    pub past: Observation<u64>,
    pub splits: Observation<u64>,
    pub policy: String,
    pub entry: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_dynamic: u32,
    pub resources: Observation<FunctionResources>,
    pub ptx_hash: String,
    pub binary_hash: Observation<String>,
    pub calls: u64,
    pub event_ns: Observation<u64>,
    pub request_id: String,
    /// Requested qualification requires measured driver resources and event time.
    pub eligible: bool,
}

/// Driver-JIT attributes only. Offline assembler resources belong in a separate receipt.
#[derive(Debug, Serialize, Deserialize)]
pub struct FunctionResources {
    pub registers: u32,
    pub shared_static: u64,
    pub local_bytes: u64,
    pub max_threads_per_block: u32,
}

impl Ledger {
    pub fn validate(&self) -> DynResult<()> {
        for row in &self.rows {
            if row.entry.is_empty()
                || row.request_id.is_empty()
                || row.ptx_hash.is_empty()
                || row.grid.contains(&0)
                || row.block.contains(&0)
                || row.calls == 0
            {
                return Err(
                    "diagnostic row needs actual entry, identity, launch geometry and calls".into(),
                );
            }
            if row.eligible
                && (!matches!(row.resources, Observation::Measured(_))
                    || !matches!(row.event_ns, Observation::Measured(_)))
            {
                return Err(
                    "eligible diagnostic row requires driver-JIT resources and event time".into(),
                );
            }
        }
        Ok(())
    }
}
