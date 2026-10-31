//! Verify forward whose proposal rows come from the device token chain
//! (`MESH_SPECIALIZE_DEVICE_PROPOSAL=on`).
//!
//! Rows 0 (pending) and 1 (host seed) are uploaded as usual. Rows `2..` hold
//! placeholders on the host; after the upload, the target stream waits on an event
//! recorded on the legacy stream after the last draft launch, and one 4-byte device
//! copy per row moves the chain's target-id lane into the token slot (eager) or the
//! graph ingress (replay). The host then reads the chain while verify executes, and
//! the decision is computed from the resolved IDs. The captured graph is unchanged.

use super::{
    ActiveStream, Head, StreamForward, gdn_record::Recorded, program::VERIFY_ROWS,
    verify::MIN_VERIFY_ROWS,
};
use crate::kernels::{
    cuda::{
        driver::graph::ordering::LegacyOrdering, resident_model::Session, resident_speculation,
    },
    kv_dtype::KvDtype,
};
use anyhow::{Context as _, Result, ensure};
use std::cell::RefCell;

/// Rows 0 (pending) and 1 (host seed) come from the host.
pub(in crate::kernels::cuda) const FIRST_DEVICE_ROW: usize = 2;

type Read<'a> = Box<dyn FnOnce() -> Result<Vec<u32>> + 'a>;

/// The host read of the device rows: run once, after the verify is enqueued.
struct Deferred<'a> {
    rows: usize,
    read: RefCell<Option<Read<'a>>>,
    resolved: RefCell<Option<Vec<u32>>>,
}

impl<'a> Deferred<'a> {
    fn new(rows: usize, read: Read<'a>) -> Self {
        Self {
            rows,
            read: RefCell::new(Some(read)),
            resolved: RefCell::new(None),
        }
    }

    fn resolve(&self) -> Result<()> {
        let read = self
            .read
            .borrow_mut()
            .take()
            .context("device proposal rows were already resolved")?;
        let ids = read()?;
        ensure!(
            ids.len() == self.rows,
            "device proposal read returned {} rows, expected {}",
            ids.len(),
            self.rows
        );
        *self.resolved.borrow_mut() = Some(ids);
        Ok(())
    }

    fn tokens(&self, host: &[u32]) -> Result<Vec<u32>> {
        let resolved = self.resolved.borrow();
        let ids = resolved
            .as_ref()
            .context("device proposal rows are not resolved")?;
        merge_rows(host, ids)
    }
}

/// `host` with rows `FIRST_DEVICE_ROW..` replaced by the device-produced `ids`.
fn merge_rows(host: &[u32], ids: &[u32]) -> Result<Vec<u32>> {
    ensure!(
        host.len() == FIRST_DEVICE_ROW + ids.len(),
        "device proposal rows do not complete the verify input"
    );
    let mut tokens = host[..FIRST_DEVICE_ROW].to_vec();
    tokens.extend_from_slice(ids);
    Ok(tokens)
}

/// Byte offsets of the device rows in a `rows`-row token buffer.
fn row_offsets(rows: usize, device_rows: usize) -> Result<Vec<u64>> {
    ensure!(
        device_rows > 0 && rows == FIRST_DEVICE_ROW + device_rows && rows <= VERIFY_ROWS,
        "device proposal rows {device_rows} do not fit a {rows}-row verify"
    );
    (FIRST_DEVICE_ROW..rows)
        .map(|row| Ok(u64::try_from(row * 4)?))
        .collect()
}

/// Device sources and deferred host read of a verify's proposal rows.
pub(in crate::kernels::cuda) struct DeviceRows<'a, 'ctx> {
    ordering: &'a LegacyOrdering<'ctx>,
    sources: Vec<u64>,
    deferred: Deferred<'a>,
}

impl<'a, 'ctx> DeviceRows<'a, 'ctx> {
    /// `sources` are the 4-byte target-id lanes for rows `FIRST_DEVICE_ROW..`, in row
    /// order, written by legacy-stream work enqueued before this call. `read` returns
    /// the same IDs on the host and completes that work.
    pub(in crate::kernels::cuda) fn new(
        ordering: &'a LegacyOrdering<'ctx>,
        sources: Vec<u64>,
        read: impl FnOnce() -> Result<Vec<u32>> + 'a,
    ) -> Result<Self> {
        row_offsets(FIRST_DEVICE_ROW + sources.len(), sources.len())?;
        Ok(Self {
            ordering,
            deferred: Deferred::new(sources.len(), Box::new(read)),
            sources,
        })
    }

    pub(super) fn resolve(&self) -> Result<()> {
        self.deferred.resolve()
    }
}

/// One verify forward fed by device rows: resolved proposals and the decision.
pub(in crate::kernels::cuda) struct DeviceVerified {
    pub(in crate::kernels::cuda) proposals: Vec<u32>,
    pub(in crate::kernels::cuda) chain: Vec<u32>,
    pub(in crate::kernels::cuda) accepted: usize,
    pub(in crate::kernels::cuda) correction: u32,
    pub(in crate::kernels::cuda) past: usize,
}

impl<'ctx> StreamForward<'_, '_, 'ctx> {
    /// Order the draft before this stream, then copy each device row into the
    /// `rows`-row token buffer at `destination`.
    pub(super) fn enqueue_device_rows(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        destination: u64,
        rows: usize,
        device: &DeviceRows<'_, 'ctx>,
    ) -> Result<()> {
        let offsets = row_offsets(rows, device.sources.len())?;
        device.ordering.wait_for_legacy(&self.stream)?;
        for (offset, &source) in offsets.iter().zip(&device.sources) {
            let target = destination
                .checked_add(*offset)
                .context("device proposal row address overflows")?;
            // SAFETY: `source` is a 4-byte id lane of the live request token chain,
            // ordered by the event wait above; `target` lies in the arena token slot or
            // the graph ingress (both planned for VERIFY_ROWS words, checked above). The
            // chain outlives the stream synchronize that ends this forward.
            unsafe { active.copy_device(target, source, 4)? };
        }
        Ok(())
    }

    /// Recorded verify of `tokens` (`[pending, seed, placeholders..]`) whose rows
    /// `FIRST_DEVICE_ROW..` are written on the device. Uses the device round decision
    /// when it is enabled, otherwise the host longest-prefix rule, as the host path does.
    pub(in crate::kernels::cuda) fn forward_verify_device(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        device: &DeviceRows<'_, 'ctx>,
    ) -> Result<DeviceVerified> {
        let rows = tokens.len();
        ensure!(
            (MIN_VERIFY_ROWS..=VERIFY_ROWS).contains(&rows),
            "verify forward rows must be in {MIN_VERIFY_ROWS}..={VERIFY_ROWS}"
        );
        ensure!(
            self.kv_dtype == KvDtype::Bf16 || self.kv_direct.is_some(),
            "verify forward requires BF16 KV storage (found {})",
            self.kv_dtype.name()
        );
        ensure!(
            self.record.is_some(),
            "recorded verify requires enable_gdn_record"
        );
        let decided = self.device_round_enabled();
        let base_past = session.cursor.past();
        let state = session.state.extent().0;
        self.recorded.set(None);
        self.recording.set(true);
        let result = self.execute_checked(
            tokens,
            session,
            Head::EveryRow,
            None,
            Some(device),
            |forward| {
                let tokens = device.deferred.tokens(tokens)?;
                let proposals = tokens[1..].to_vec();
                let (accepted, correction, chain) = if decided {
                    let (decision, chain) = forward.read_decision(&tokens)?;
                    (decision.accepted, decision.correction, chain)
                } else {
                    let selected = forward.read_selections(rows)?;
                    let accepted =
                        resident_speculation::longest_accepted_prefix(&proposals, &selected)?;
                    (accepted, selected[accepted], selected)
                };
                Ok(DeviceVerified {
                    proposals,
                    chain,
                    accepted,
                    correction,
                    past: 0,
                })
            },
        );
        self.recording.set(false);
        let (mut verified, past) = result?;
        self.recorded.set(Some(Recorded {
            rows,
            base_past,
            state,
        }));
        verified.past = past;
        Ok(verified)
    }
}

#[cfg(test)]
mod tests {
    use super::{Deferred, FIRST_DEVICE_ROW, merge_rows, row_offsets};
    use anyhow::bail;
    use std::cell::Cell;

    #[test]
    fn device_rows_follow_the_pending_token_and_host_seed() {
        assert_eq!(FIRST_DEVICE_ROW, 2);
        assert_eq!(row_offsets(3, 1).unwrap(), [8]);
        assert_eq!(row_offsets(5, 3).unwrap(), [8, 12, 16]);
        for (rows, device) in [(2, 0), (3, 2), (5, 2), (6, 4), (1, 0)] {
            assert!(row_offsets(rows, device).is_err(), "{rows} {device}");
        }
    }

    #[test]
    fn merged_rows_keep_host_rows_and_replace_placeholders() {
        assert_eq!(merge_rows(&[7, 87, 0, 0], &[5, 6]).unwrap(), [7, 87, 5, 6]);
        assert!(merge_rows(&[7, 87, 0], &[5, 6]).is_err());
        assert!(merge_rows(&[7], &[]).is_err());
    }

    #[test]
    fn host_read_runs_once_and_only_when_resolved() {
        let reads = Cell::new(0);
        let deferred = Deferred::new(
            2,
            Box::new(|| {
                reads.set(reads.get() + 1);
                Ok(vec![5, 6])
            }),
        );
        assert!(deferred.tokens(&[7, 87, 0, 0]).is_err());
        assert_eq!(reads.get(), 0);
        deferred.resolve().unwrap();
        assert_eq!(deferred.tokens(&[7, 87, 0, 0]).unwrap(), [7, 87, 5, 6]);
        assert!(deferred.resolve().is_err());
        assert_eq!(reads.get(), 1);
    }

    #[test]
    fn failed_or_short_reads_never_resolve() {
        let failed = Deferred::new(2, Box::new(|| bail!("chain decode failed")));
        assert!(failed.resolve().is_err());
        assert!(failed.tokens(&[7, 87, 0, 0]).is_err());
        let short = Deferred::new(2, Box::new(|| Ok(vec![5])));
        assert!(short.resolve().is_err());
        assert!(short.tokens(&[7, 87, 0, 0]).is_err());
    }
}
