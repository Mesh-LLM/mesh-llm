//! Per-device backstop for a stage which fits the advertised host total.
//! The native loader assigns whole layers by cumulative free memory. The
//! inventory gives the allocatable shares at planning time. Native load
//! remains authoritative if other processes have consumed memory since.

use anyhow::{Context, Result, ensure};
use iroh::EndpointId;
use skippy_coordinator::topology::{context_scaled_kv_bytes, default_runtime_headroom_bytes};
use std::{borrow::Cow, ops::Range, sync::Arc};

/// Original GGUF ordinals, before the topology solver folds NextN into
/// the final trunk block. These vectors are shared across all peers.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(in crate::runtime) struct DeviceState {
    pub(in crate::runtime) kv: Vec<u64>,
    pub(in crate::runtime) recurrent: Vec<u64>,
    pub(in crate::runtime) draft_weights: u64,
    pub(in crate::runtime) draft_kv: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum DraftPlacement {
    #[default]
    Gpu,
    Host,
    Partial,
}

#[derive(Clone, Copy)]
struct CacheSize {
    context: u32,
    lanes: usize,
}

impl CacheSize {
    fn kv(self, bytes: u64) -> Result<u64> {
        context_scaled_kv_bytes(bytes, self.context, self.lanes).context("split device KV overflow")
    }
}

impl DeviceState {
    fn charge(&self, range: Range<usize>, size: CacheSize) -> Result<u64> {
        let kv = if self.kv.is_empty() {
            0
        } else {
            sum(self
                .kv
                .get(range.clone())
                .context("missing split KV costs")?)?
        };
        let recurrent = sum(self
            .recurrent
            .get(range)
            .context("missing split recurrent costs")?)?;
        let state = recurrent
            .checked_mul(size.lanes as u64)
            .context("split device state overflow")?;
        add(size.kv(kv)?, state)
    }
}

/// The shared planner bundles the draft, NextN and output into one trunk
/// cost. Only copy a candidate's slice when its device placement differs.
struct DeviceCosts<'a> {
    trunk: Cow<'a, [u64]>,
    tail: Cow<'a, [u64]>,
    host: u64,
    draft: u64,
}

impl DeviceCosts<'_> {
    fn unbundle(&mut self, bytes: u64) -> Result<()> {
        if bytes > 0 {
            let last = self
                .trunk
                .to_mut()
                .last_mut()
                .context("empty final split stage")?;
            *last = last
                .checked_sub(bytes)
                .context("split tail exceeds the last layer budget")?;
        }
        Ok(())
    }

    fn place_nextn(
        &mut self,
        state: &DeviceState,
        trunk: usize,
        size: CacheSize,
        host_cache: bool,
    ) -> Result<()> {
        let blocks = state.recurrent.len();
        if blocks == trunk {
            return Ok(());
        }
        ensure!(
            blocks > trunk && trunk > 0,
            "invalid split state layer count"
        );
        // Remove exactly the folded cost. Rounding the reserve independently
        // for each block can increase their sum by a few bytes.
        let folded = state.charge(trunk - 1..blocks, size)?;
        let last = state.charge(trunk - 1..trunk, size)?;
        self.unbundle(
            folded
                .checked_sub(last)
                .context("inconsistent split cache costs")?,
        )?;
        if self.tail.is_empty() && !host_cache {
            self.tail = Cow::Owned(vec![0; blocks - trunk + 1]);
        }
        ensure!(
            host_cache || self.tail.len() == blocks - trunk + 1,
            "missing NextN block weights"
        );
        for i in trunk..blocks {
            let charge = state.charge(i..i + 1, size)?;
            if host_cache {
                self.host = add(self.host, charge)?;
            } else {
                let weight = &mut self.tail.to_mut()[i - trunk];
                *weight = add(*weight, charge)?;
            }
        }
        Ok(())
    }

    fn place_host_cache(
        &mut self,
        state: &DeviceState,
        start: usize,
        size: CacheSize,
    ) -> Result<()> {
        for (offset, bytes) in self.trunk.to_mut().iter_mut().enumerate() {
            let block = start + offset;
            let cache = state.charge(block..block + 1, size)?;
            *bytes = bytes
                .checked_sub(cache)
                .context("cache exceeds split block budget")?;
            self.host = add(self.host, cache)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(in crate::runtime) struct StageDevices {
    cards: Vec<u64>,
    gpu_start: u32,
    host: Option<(u32, u64)>,
    trunk_layers: u32,
    tail: Vec<u64>,
    state: Option<Arc<DeviceState>>,
    host_cache: bool,
    draft_placement: DraftPlacement,
    draft_limit: Option<u64>,
}

impl StageDevices {
    pub(in crate::runtime) fn new(
        mut cards: Vec<u64>,
        layer_split: bool,
        gpu_start: u32,
        host: Option<(u32, u64)>,
    ) -> Self {
        if cards.contains(&0)
            || cards
                .iter()
                .try_fold(0_u64, |sum, &size| sum.checked_add(size))
                .is_none()
        {
            // Never sum or normalize malformed inventories.
            cards = vec![0];
        } else if !layer_split && let Some(&smallest) = cards.iter().min() {
            // A tensor split or a mixed inventory gives no reliable
            // mapping of layers to cards. Keep the single-device limit.
            cards = vec![smallest];
        }
        Self {
            cards,
            gpu_start,
            host,
            ..Self::default()
        }
    }

    pub(super) fn capacity(&self, advertised: u64) -> u64 {
        if self.cards.is_empty() {
            return advertised;
        }
        advertised.min(self.cards.iter().sum())
    }

    pub(in crate::runtime) fn is_multi_gpu(&self) -> bool {
        self.cards.len() > 1
    }

    pub(in crate::runtime) fn needs_ranges(&self) -> bool {
        self.is_multi_gpu()
            || self.host.is_some()
            || self.cards.first() == Some(&0)
            || self.draft_limit.is_some()
    }

    pub(in crate::runtime) fn needs_tail_weights(&self) -> bool {
        self.is_multi_gpu() || self.host.is_some_and(|(end, _)| end > 0)
    }

    pub(super) fn with_cache_placement(
        mut self,
        host_cache: bool,
        draft_placement: DraftPlacement,
        draft_limit: Option<u64>,
    ) -> Self {
        self.host_cache = host_cache;
        self.draft_placement = draft_placement;
        self.draft_limit = draft_limit;
        self
    }

    pub(in crate::runtime) fn set_state(&mut self, state: Arc<DeviceState>) {
        self.state = Some(state);
    }

    /// The aggregate plan charges NextN and output weights to the last trunk
    /// layer. The loader assigns each of those tensors by global layer index.
    pub(in crate::runtime) fn with_tail(&self, trunk_layers: u32, tail: &[u64]) -> Self {
        Self {
            trunk_layers,
            tail: tail.to_vec(),
            ..self.clone()
        }
    }

    #[cfg(test)]
    pub(in crate::runtime) fn validate(
        &self,
        node: EndpointId,
        start: usize,
        costs: &[u64],
    ) -> Result<()> {
        self.validate_at(node, start, costs, 1, 1)
    }

    fn price<'a>(
        &'a self,
        start: usize,
        costs: &'a [u64],
        size: CacheSize,
    ) -> Result<DeviceCosts<'a>> {
        ensure!(
            self.cards.first() != Some(&0),
            "invalid split device capacity"
        );
        let end = start
            .checked_add(costs.len())
            .context("split stage range overflow")?;
        let trunk = self.trunk_layers as usize;
        ensure!(
            (self.tail.is_empty() && self.state.is_none()) || end <= trunk,
            "split stage exceeds trunk"
        );
        let tail = if end == trunk {
            self.tail.as_slice()
        } else {
            &[]
        };
        let mut placed = DeviceCosts {
            trunk: Cow::Borrowed(costs),
            tail: Cow::Borrowed(tail),
            host: 0,
            draft: 0,
        };
        placed.unbundle(sum(tail)?)?;
        if let Some(state) = self.state.as_deref() {
            if end == trunk {
                placed.place_nextn(state, trunk, size, self.host_cache)?;
                let draft = add(state.draft_weights, size.kv(state.draft_kv)?)?;
                placed.unbundle(draft)?;
                if self.draft_placement != DraftPlacement::Gpu {
                    placed.host = add(placed.host, draft)?;
                }
                if self.draft_placement != DraftPlacement::Host {
                    placed.draft = draft;
                }
            }
            if self.host_cache {
                placed.place_host_cache(state, start, size)?;
            }
        }
        Ok(placed)
    }

    pub(in crate::runtime) fn validate_at(
        &self,
        node: EndpointId,
        start: usize,
        costs: &[u64],
        context: u32,
        lanes: usize,
    ) -> Result<()> {
        self.visit_costs(
            start,
            costs,
            CacheSize { context, lanes },
            |name, capacity, required| check(node, name, capacity, required),
        )
    }

    /// Stage zero is loaded twice during a live swap. The native layer
    /// boundaries on each card can move with the length of the prefix.
    pub(in crate::runtime) fn validate_overlap(
        &self,
        node: EndpointId,
        active: &[u64],
        next: &[u64],
        context: u32,
        lanes: usize,
    ) -> Result<()> {
        let size = CacheSize { context, lanes };
        let mut resident = Vec::new();
        self.visit_costs(0, active, size, |_, capacity, required| {
            resident.push((capacity, required));
            Ok(())
        })?;
        // The loader uses current free memory as the layer split. Leave
        // capacity checks against the original budgets, but calculate the
        // new boundaries with the live prefix already resident.
        let mut remaining = self.clone();
        if self.is_multi_gpu() {
            let offset = resident
                .len()
                .checked_sub(self.cards.len())
                .context("missing GPU costs")?;
            for (card, (_, used)) in remaining.cards.iter_mut().zip(&resident[offset..]) {
                *card = card
                    .checked_sub(*used)
                    .context("active GPU budget exceeded")?;
                ensure!(*card > 0, "no GPU memory left for replacement");
            }
        }
        let mut resident = resident.into_iter();
        remaining.visit_costs(0, next, size, |name, _, required| {
            let (capacity, previous) = resident.next().context("missing active device cost")?;
            check(node, name, capacity, add(previous, required)?)
        })?;
        ensure!(resident.next().is_none(), "missing candidate device cost");
        Ok(())
    }

    fn visit_costs(
        &self,
        start: usize,
        costs: &[u64],
        size: CacheSize,
        mut visit: impl FnMut(&'static str, u64, u64) -> Result<()>,
    ) -> Result<()> {
        let placed = self.price(start, costs, size)?;
        let costs = placed.trunk.as_ref();
        let tail = placed.tail.as_ref();
        let trunk = self.trunk_layers as usize;
        let gpu_start = self.gpu_start as usize;
        let host_tail = gpu_start.saturating_sub(trunk).min(tail.len());
        if let Some((host_end, bytes)) = self.host {
            // Both the offload boundary and n_cpu_moe count from block 0.
            // For host experts charge the whole affected block as an upper
            // bound. Stages outside the prefix retain their GPU budget.
            let count = (host_end as usize).saturating_sub(start).min(costs.len());
            visit(
                "host RAM",
                bytes,
                add(
                    add(sum(&costs[..count])?, placed.host)?,
                    sum(&tail[..host_tail])?,
                )?,
            )?;
        }
        if let Some(limit) = self.draft_limit {
            visit("draft GPU memory", limit, placed.draft)?;
        }
        if !self.is_multi_gpu() {
            return Ok(());
        }

        let gpu = costs
            .get(gpu_start.saturating_sub(start)..)
            .unwrap_or_default();
        let gpu_tail = &tail[host_tail..];
        let tail_offset = trunk.saturating_sub(gpu_start);
        // Match the loader's float prefix sums and strict upper_bound. An
        // item exactly on the boundary belongs to the following device.
        let total = self.cards.iter().map(|&bytes| bytes as f32).sum::<f32>();
        let mut cumulative = 0.0;
        let mut first = 0;
        let mut tail_first = 0;
        for &capacity in &self.cards {
            cumulative += capacity as f32;
            let split = cumulative / total;
            let last = boundary(first, gpu.len(), 0, split);
            let tail_last = boundary(tail_first, gpu_tail.len(), tail_offset, split);
            // The draft is loaded independently. Worker inventories do not
            // map backend names to slots and a missing name falls back to
            // the target. Each possible destination must fit the draft.
            visit(
                "GPU memory",
                capacity,
                add(
                    add(sum(&gpu[first..last])?, placed.draft)?,
                    sum(&gpu_tail[tail_first..tail_last])?,
                )?,
            )?;
            first = last;
            tail_first = tail_last;
        }
        Ok(())
    }
}

// Trunk positions begin at zero within the stage. NextN and output
// positions count all offloaded blocks, including those on other hosts.
fn boundary(mut index: usize, count: usize, offset: usize, split: f32) -> usize {
    while index < count && (offset + index) as f32 / ((offset + count) as f32) < split {
        index += 1;
    }
    index
}

fn sum(costs: &[u64]) -> Result<u64> {
    costs
        .iter()
        .try_fold(0_u64, |sum, &cost| sum.checked_add(cost))
        .context("split device cost overflow")
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).context("split device cost overflow")
}

fn check(node: EndpointId, resource: &'static str, capacity: u64, required: u64) -> Result<()> {
    let usable = capacity - default_runtime_headroom_bytes(capacity);
    ensure!(
        required <= usable,
        "split stage on {node} needs {required} bytes of {resource} against a usable {usable}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    fn node() -> EndpointId {
        iroh::SecretKey::from_bytes(&[1; 32]).public()
    }

    #[test]
    fn a_second_load_splits_layers_by_the_remaining_memory() {
        let gb = 1_000_000_000;
        let cards = StageDevices::new(vec![12 * gb; 2], true, 0, None);
        let active = [12 * gb / 10, 5 * gb];
        let next = [active[0], active[1], 55 * gb / 10, 2 * gb / 10];
        cards.validate(node(), 0, &active).unwrap();
        cards.validate(node(), 0, &next).unwrap();
        // 10.8 / (10.8 + 7.0) now places the third block on GPU 0.
        assert!(
            cards
                .validate_overlap(node(), &active, &next, 1, 1)
                .is_err()
        );
    }

    #[test]
    fn live_swap_checks_each_card_and_host_across_both_prefixes() {
        let cards = StageDevices::new(vec![8 * GIB, 8 * GIB], true, 0, None);
        for stage in [&[4 * GIB, GIB][..], &[4 * GIB, GIB, GIB]] {
            cards.validate_at(node(), 0, stage, 1, 1).unwrap();
        }
        assert!(
            cards
                .validate_overlap(node(), &[4 * GIB, GIB], &[4 * GIB, GIB, GIB], 1, 1)
                .is_err()
        );
        cards
            .validate_overlap(node(), &[GIB, GIB], &[GIB, GIB, GIB], 1, 1)
            .unwrap();
        let host = StageDevices::new(vec![], false, 0, Some((1, 8 * GIB)));
        assert!(
            host.validate_overlap(node(), &[4 * GIB], &[4 * GIB], 1, 1)
                .is_err()
        );
    }

    #[test]
    fn global_output_head_can_overfill_a_card_with_no_local_blocks() {
        let cards = StageDevices::new(vec![24 * GIB, 4 * GIB], true, 0, None);
        let costs = [GIB, GIB, GIB, 6 * GIB];
        // The stage fractions [0, 1/4, 2/4, 3/4] all fit below 24/28.
        // Output belongs to the other card at global fraction 40/41.
        assert!(cards.validate(node(), 36, &costs).is_ok());
        let final_stage = cards.with_tail(40, &[5 * GIB]);
        let error = final_stage.validate(node(), 36, &costs).unwrap_err();
        assert!(error.to_string().contains("GPU memory"));
        assert!(final_stage.validate(node(), 32, &costs).is_ok());
        // Moving the head off GPU 0 must remove its cost there, too.
        cards
            .with_tail(40, &[2 * GIB])
            .validate(node(), 36, &[5 * GIB, 5 * GIB, 5 * GIB, 7 * GIB])
            .unwrap();
    }

    #[test]
    fn nextn_and_output_can_land_on_different_cards() {
        // 40/42 < 30/31 < 41/42. Only output goes to the small card.
        let cards = StageDevices::new(vec![30 * GIB, GIB], true, 0, None);
        let tail = [GIB, GIB / 4];
        let costs = [GIB, GIB, GIB, 9 * GIB / 4];
        cards
            .with_tail(40, &tail)
            .validate(node(), 36, &costs)
            .unwrap();
        assert!(
            cards
                .with_tail(40, &[GIB / 4, GIB])
                .validate(node(), 36, &costs)
                .is_err()
        );
    }

    #[test]
    fn partial_offload_counts_from_the_first_global_gpu_layer() {
        // All trunk layers on CPU. The two GPU layers are NextN and
        // output, on opposite sides of the 1/2 boundary.
        let cards = StageDevices::new(vec![3 * GIB; 2], true, 40, Some((40, 6 * GIB)));
        let costs = [GIB, GIB, GIB, 4 * GIB];
        cards
            .with_tail(40, &[3 * GIB / 2; 2])
            .validate(node(), 36, &costs)
            .unwrap();
        assert!(
            cards
                .with_tail(40, &[GIB / 2, 5 * GIB / 2])
                .validate(node(), 36, &costs)
                .is_err()
        );
    }

    #[test]
    fn nextn_uses_its_own_card_at_each_candidate_context_and_lane_count() {
        // Four local trunk blocks fit on card 0. Block 40 and output use
        // the global fractions 40/42 and 41/42, both on card 1.
        let mut cards = StageDevices::new(vec![24 * GIB, 4 * GIB], true, 0, None)
            .with_tail(40, &[GIB, 7 * GIB / 4]);
        let mut kv = vec![0; 41];
        kv[39] = 4096;
        kv[40] = 8192;
        cards.set_state(Arc::new(DeviceState {
            kv,
            recurrent: vec![0; 41],
            ..Default::default()
        }));
        let validate = |context, lanes| {
            let combined = context_scaled_kv_bytes(4096 + 8192, context, lanes).unwrap();
            let costs = [GIB, GIB, GIB, GIB + 11 * GIB / 4 + combined];
            cards.validate_at(node(), 36, &costs, context, lanes)
        };
        validate(16_384, 1).unwrap();
        assert!(validate(16_384, 2).is_err());
        let error = validate(262_144, 1).unwrap_err();
        assert!(error.to_string().contains("GPU memory"));
    }

    #[test]
    fn nextn_recurrent_state_moves_even_when_the_whole_trunk_is_on_cpu() {
        let mut cards = StageDevices::new(vec![4 * GIB; 2], true, 40, Some((40, 6 * GIB)))
            .with_tail(40, &[2 * GIB, GIB]);
        let mut recurrent = vec![0; 41];
        recurrent[40] = GIB;
        cards.set_state(Arc::new(DeviceState {
            recurrent,
            ..Default::default()
        }));
        cards
            .validate_at(node(), 36, &[GIB, GIB, GIB, 5 * GIB], 2048, 1)
            .unwrap();
        let error = cards
            .validate_at(node(), 36, &[GIB, GIB, GIB, 6 * GIB], 2048, 2)
            .unwrap_err();
        assert!(error.to_string().contains("GPU memory"));
    }

    #[test]
    fn host_cache_counts_the_cpu_prefix_once_and_keeps_nextn_on_host() {
        let mut cards = StageDevices::new(vec![24 * GIB, 4 * GIB], true, 39, Some((39, 4 * GIB)))
            .with_tail(40, &[GIB, 2 * GIB])
            .with_cache_placement(true, DraftPlacement::Gpu, None);
        let mut kv = vec![0; 41];
        kv[38] = 4096;
        kv[40] = 4096;
        let mut recurrent = vec![0; 41];
        recurrent[39] = GIB / 2;
        cards.set_state(Arc::new(DeviceState {
            kv,
            recurrent,
            ..Default::default()
        }));
        let validate = |lanes| {
            let cache = context_scaled_kv_bytes(4096, 131_072, lanes).unwrap();
            let costs = [GIB + cache, 4 * GIB + cache + (GIB / 2) * lanes as u64];
            cards.validate_at(node(), 38, &costs, 131_072, lanes)
        };
        validate(1).unwrap();
        assert!(validate(2).unwrap_err().to_string().contains("host RAM"));
    }

    #[test]
    fn a_separate_draft_must_fit_beside_the_global_output_head() {
        let mut cards =
            StageDevices::new(vec![24 * GIB, 4 * GIB], true, 0, None).with_tail(40, &[5 * GIB / 2]);
        let state = Arc::new(DeviceState {
            recurrent: vec![0; 40],
            draft_weights: 2 * GIB,
            draft_kv: 8192,
            ..Default::default()
        });
        cards.set_state(state);
        let draft = 2 * GIB + context_scaled_kv_bytes(8192, 16_384, 1).unwrap();
        let costs = [GIB, GIB, GIB, 7 * GIB / 2 + draft];
        assert!(cards.validate_at(node(), 36, &costs, 16_384, 1).is_err());
        cards.validate_at(node(), 32, &[GIB; 4], 16_384, 1).unwrap();
        cards.host = Some((0, 4 * GIB));
        cards.draft_placement = DraftPlacement::Host;
        cards.validate_at(node(), 36, &costs, 16_384, 1).unwrap();
        cards.host = Some((0, 3 * GIB));
        let error = cards
            .validate_at(node(), 36, &costs, 16_384, 1)
            .unwrap_err();
        assert!(error.to_string().contains("host RAM"));
    }

    #[test]
    fn inconsistent_tail_costs_fail_closed() {
        let cards = StageDevices::new(vec![8 * GIB; 2], true, 0, None);
        for tail in [vec![u64::MAX, 1], vec![2 * GIB]] {
            assert!(
                cards
                    .with_tail(40, &tail)
                    .validate(node(), 36, &[GIB; 4])
                    .is_err()
            );
        }
    }
}
