//! `MESH_SPECIALIZE_DEVICE_PROPOSAL=on`: enqueue the draft suffix and the verify
//! back to back, then read the suffix on the host while verify executes.
use super::{DraftCache, Engines, State};
use crate::kernels::{
    cuda::{
        driver::graph::ordering::LegacyOrdering,
        native_draft_graph::DraftGraph,
        resident_native_mtp_forward::{ChainCompletion, drain_chain_context},
        stream_forward::verify_device::{DeviceRows, DeviceVerified, FIRST_DEVICE_ROW},
    },
    device_proposal::{self, Mode},
};
use anyhow::{Context as _, Result, bail};
use std::time::Instant;

use super::super::accounting::PhaseSeconds;

impl<'a, 'm, 'ctx> Engines<'a, 'm, '_, '_, 'ctx> {
    fn proposal_ordering(&self) -> Result<&LegacyOrdering<'ctx>> {
        if let Some(ordering) = self.proposal_ordering.get() {
            return Ok(ordering);
        }
        let ordering = LegacyOrdering::new(self.context)?;
        Ok(self.proposal_ordering.get_or_init(|| ordering))
    }

    /// Draft and verify one round with device-resident proposal rows, or `None` when
    /// the selector is off or the round has no device suffix (`count < 2`).
    pub(super) fn verify_device_proposals(
        &self,
        state: &mut State<'ctx>,
        count: usize,
        graph: &mut Option<DraftGraph<'m, 'a, 'ctx>>,
        phase: &mut PhaseSeconds,
    ) -> Result<Option<DeviceVerified>> {
        let mode = device_proposal::current()?;
        if mode == Mode::Off || count < FIRST_DEVICE_ROW {
            return Ok(None);
        }
        let DraftCache::HostSeedDeviceSuffix { ready, chain } = &mut state.cache else {
            if mode == Mode::Auto {
                return Ok(None);
            }
            bail!(
                "{}=on requires host-seed-device-suffix token mode",
                device_proposal::ENV
            );
        };
        let cache = ready
            .as_ref()
            .context("draft proposal cache is not initialized")?;
        let ordering = self.proposal_ordering()?;
        let start = Instant::now();
        let scratch = self.enqueue_suffix(&mut state.draft, chain, cache, count, graph.as_mut())?;
        // Declared after `scratch`, so an error drains the context before it drops.
        let completion = ChainCompletion::new(|| drain_chain_context(self.context));
        phase.draft = seconds_since(start);
        let suffix = count - 1;
        let sources = chain.id_lanes(suffix)?;
        let draft = &self.draft;
        let rows = DeviceRows::new(ordering, sources, move || draft.read_chain(chain, suffix))?;
        let mut inputs = vec![0; count + 1];
        inputs[0] = state.pending;
        inputs[1] = cache.token;
        let start = Instant::now();
        let verified = self
            .stream
            .forward_verify_device(&inputs, &mut state.target, &rows)?;
        phase.verify = seconds_since(start);
        // The resolved read completed every draft launch that used `scratch`.
        drop(rows);
        drop(scratch);
        completion.complete();
        self.device_proposal_rounds
            .set(self.device_proposal_rounds.get() + 1);
        Ok(Some(verified))
    }
}

fn seconds_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}
