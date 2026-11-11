//! Context-local forwarding to the optional diagnostic lifetime observer.
//!
//! Every method is a no-op without an observer, so disabled operation issues the
//! same driver calls. Callers report only results the driver actually returned.

use super::{Context, CuResult};
use crate::kernels::driver_lifecycle::{Resource, ResourceKind};

impl Context {
    pub(super) fn observe_acquired(&self, kind: ResourceKind) -> Option<Resource> {
        self.ownership.as_ref()?.acquired(kind)
    }

    /// Record a release attempt; failure keeps the lifetime outstanding.
    pub(super) fn observe_released(&self, resource: Option<Resource>, result: CuResult) {
        if let (Some(ownership), Some(resource)) = (&self.ownership, resource) {
            ownership.released(resource, result);
        }
    }

    /// A handle returned with a failed create/capture/instantiate, then destroyed.
    pub(super) fn observe_partial(&self, kind: ResourceKind, cleanup: CuResult) {
        if let Some(ownership) = &self.ownership {
            ownership.partial(kind, cleanup);
        }
    }

    /// Live observed lifetimes in this context's ledger; 0 without an observer.
    pub(in crate::kernels::cuda) fn observed_live(&self) -> u64 {
        self.ownership
            .as_ref()
            .and_then(|ownership| ownership.live_total())
            .unwrap_or(0)
    }

    pub(super) fn observe_error(&self, operation: &str, error: impl std::fmt::Display) {
        if let Some(ownership) = &self.ownership {
            ownership.error(operation, error);
        }
    }
}
