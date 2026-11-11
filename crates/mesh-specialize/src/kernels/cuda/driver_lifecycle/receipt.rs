//! Successful-request lifetime receipt for the C3 context-cache-ownership row.
//!
//! The receipt is built outside every CUDA owner from a retained [`Observer`] and
//! the checkpoints the request path recorded. It passes only when the request
//! succeeded, every checkpoint holds, and the post-drop ledger is balanced for
//! every exercised class with no cleanup, accounting or context-destroy failure.

use super::{Observer, ResourceKind, Snapshot};
use anyhow::{Context as _, Result, bail, ensure};
use serde_json::{Value, json};
use std::io::Write as _;
use std::path::{Path, PathBuf};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_LIFETIME_RECEIPT";
pub(crate) const SCHEMA: &str = "lifetime-receipt-v1";

/// Every class the driver owners observe. Classes with zero acquisitions are
/// reported as unexercised rather than certified.
pub(crate) const OBSERVED: [ResourceKind; 10] = [
    ResourceKind::Context,
    ResourceKind::Buffer,
    ResourceKind::Module,
    ResourceKind::Event,
    ResourceKind::Stream,
    ResourceKind::Graph,
    ResourceKind::GraphExecutable,
    ResourceKind::PhysicalAllocation,
    ResourceKind::Mapping,
    ResourceKind::VirtualReservation,
];

/// Families with no Rust-owned handle in this crate; never certified.
pub(crate) const UNOBSERVED: [&str; 3] = [
    "driver-internal JIT and graph allocations",
    "allocator rounding and opaque context memory",
    "resources created by libraries outside crates/mesh-specialize",
];

/// Parse the opt-in path: absolute, parent directory present, file not yet present.
pub(crate) fn path_from(value: Option<&str>) -> Result<Option<PathBuf>> {
    let Some(value) = value else { return Ok(None) };
    let path = PathBuf::from(value);
    ensure!(path.is_absolute(), "{ENV} must be an absolute path");
    ensure!(
        !path.exists() && path.symlink_metadata().is_err(),
        "{ENV} target already exists: {value}"
    );
    let parent = path.parent().context("receipt path has no parent")?;
    ensure!(
        parent.is_dir(),
        "{ENV} parent directory is missing: {}",
        parent.display()
    );
    Ok(Some(path))
}

pub(crate) fn configured() -> Result<Option<PathBuf>> {
    match std::env::var(ENV) {
        Ok(value) => path_from(Some(&value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => bail!("{ENV} is not valid Unicode: {error}"),
    }
}

/// Request-side facts recorded while the CUDA owners are still alive.
#[derive(Clone, Debug, Default)]
pub(crate) struct Checkpoints {
    pub before_request_live: Option<u64>,
    pub prefill_state_owner: bool,
    pub prefill_storage_bytes: u64,
    pub output_tokens: usize,
    pub expected_output_tokens: usize,
    pub cursor_ok: bool,
    pub state_owner_expired: bool,
    pub readers_retired: bool,
}

thread_local! {
    static RECORDING: std::cell::RefCell<Option<Checkpoints>> = const { std::cell::RefCell::new(None) };
}

/// Run `operation` with checkpoint recording enabled on this thread; returns what it recorded.
pub(crate) fn recording<T>(operation: impl FnOnce() -> T) -> (T, Checkpoints) {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            RECORDING.with(|slot| slot.replace(None));
        }
    }
    RECORDING.with(|slot| slot.replace(Some(Checkpoints::default())));
    let _clear = Clear;
    let value = operation();
    let recorded = RECORDING
        .with(|slot| slot.borrow().clone())
        .unwrap_or_default();
    (value, recorded)
}

/// Update the active recording, if any; a no-op outside [`recording`].
pub(crate) fn record(update: impl FnOnce(&mut Checkpoints)) {
    RECORDING.with(|slot| {
        if let Some(checkpoints) = slot.borrow_mut().as_mut() {
            update(checkpoints);
        }
    });
}

impl Checkpoints {
    fn held(&self) -> bool {
        self.before_request_live.is_some()
            && self.prefill_state_owner
            && self.prefill_storage_bytes > 0
            && self.expected_output_tokens > 1
            && self.output_tokens == self.expected_output_tokens
            && self.cursor_ok
            && self.state_owner_expired
            && self.readers_retired
    }
}

fn kind_name(kind: ResourceKind) -> &'static str {
    match kind {
        ResourceKind::Context => "context",
        ResourceKind::Buffer => "buffer",
        ResourceKind::Module => "module",
        ResourceKind::Event => "event",
        ResourceKind::Stream => "stream",
        ResourceKind::Graph => "graph",
        ResourceKind::GraphExecutable => "graph_executable",
        ResourceKind::PhysicalAllocation => "physical_allocation",
        ResourceKind::Mapping => "mapping",
        ResourceKind::VirtualReservation => "virtual_reservation",
    }
}

/// Build the receipt. `operation` is the request outcome; an error never passes.
pub(crate) fn build(
    observer: &Observer,
    checkpoints: &Checkpoints,
    operation: &Result<()>,
) -> Value {
    let snapshot: Result<Snapshot, _> = observer.snapshot();
    let operation_error = operation.as_ref().err().map(|error| format!("{error:#}"));
    let Ok(snapshot) = snapshot else {
        return json!({
            "schema": SCHEMA, "passed": false, "operation_error": operation_error,
            "ledger_error": "observer poisoned", "live_total": Value::Null, "owner_expired": false,
        });
    };
    let exercised: Vec<ResourceKind> = OBSERVED
        .into_iter()
        .filter(|kind| snapshot.counts(*kind).acquired > 0)
        .collect();
    let counts: serde_json::Map<String, Value> = OBSERVED
        .into_iter()
        .map(|kind| {
            let c = snapshot.counts(kind);
            (kind_name(kind).to_owned(), json!({
                "acquired": c.acquired, "released": c.released, "failed_releases": c.failed_releases,
            }))
        })
        .collect();
    let balanced = snapshot.releases_balanced(&exercised);
    let destroys_ok = !snapshot.context_destroy_results().is_empty()
        && snapshot
            .context_destroy_results()
            .iter()
            .all(|result| *result == 0);
    let context_exercised = snapshot.counts(ResourceKind::Context).acquired > 0;
    let owner_expired = checkpoints.state_owner_expired && checkpoints.readers_retired;
    let passed = operation_error.is_none()
        && checkpoints.held()
        && context_exercised
        && snapshot.counts(ResourceKind::Buffer).acquired > 0
        && balanced
        && destroys_ok
        && snapshot.live_total() == 0;
    json!({
        "schema": SCHEMA,
        "passed": passed,
        "operation_error": operation_error,
        "checkpoints": {
            "before_request_live": checkpoints.before_request_live,
            "prefill_state_owner": checkpoints.prefill_state_owner,
            "prefill_storage_bytes": checkpoints.prefill_storage_bytes,
            "output_tokens": checkpoints.output_tokens,
            "expected_output_tokens": checkpoints.expected_output_tokens,
            "cursor_ok": checkpoints.cursor_ok,
            "state_owner_expired": checkpoints.state_owner_expired,
            "readers_retired": checkpoints.readers_retired,
            "held": checkpoints.held(),
        },
        "post_drop": {
            "counts": counts,
            "exercised": exercised.iter().map(|kind| kind_name(*kind)).collect::<Vec<_>>(),
            "releases_balanced": balanced,
            "live_total": snapshot.live_total(),
            "cleanup_errors": snapshot.cleanup_errors(),
            "duplicate_acquisitions": snapshot.duplicate_acquisitions(),
            "duplicate_releases": snapshot.duplicate_releases(),
            "unknown_releases": snapshot.unknown_releases(),
            "overflowed": snapshot.overflowed(),
            "context_destroy_results": snapshot.context_destroy_results(),
        },
        "live_total": snapshot.live_total(),
        "owner_expired": owner_expired,
        "unobserved": UNOBSERVED,
    })
}

/// Create the receipt file exclusively; never overwrite earlier evidence.
pub(crate) fn write(path: &Path, receipt: &Value) -> Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create lifetime receipt {}", path.display()))?;
    serde_json::to_writer_pretty(&mut file, receipt)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
#[path = "receipt_tests.rs"]
mod tests;
