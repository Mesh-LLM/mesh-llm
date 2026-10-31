//! Device-side greedy decision of a recorded verify forward (`MESH_SPECIALIZE_MTP_DEVICE_ROUND`).
//!
//! `mtp_round_control` runs as the last launch of a recorded `Head::EveryRow` forward,
//! eager or captured in the verify graph: the pending token and proposals are read from
//! the arena token slot, the per-row greedy records from the arena result slot, and the
//! decision lands in a persistent 16-byte control block. Its address, the stop table's
//! address and every scalar argument are fixed for the life of the `StreamForward`, so
//! per-row-count verify graphs replay across positions and sessions unchanged. Enabling
//! (first call, or a new stop table) drains the stream and destroys the verify
//! executables, because a graph captured earlier has no control launch.
//!
//! Hook points outside this module (see KNOWLEDGE/findings/stream-mtp-device-round-20261011.md):
//! `verify.rs::enqueue_verify_export` calls `enqueue_device_round`, and the speculative
//! loop calls `enable_device_round` once and `forward_verify_decided` per round.

use super::super::{
    Head, StreamForward,
    gdn_record::Recorded,
    ops::{Args, Enqueue, to_u32},
    parse_selection,
    program::{SELECTION_BYTES, VERIFY_ROWS},
    verify::MIN_VERIFY_ROWS,
};
use crate::kernels::{
    cuda::{
        driver::{Buffer, Context, Function, Module, graph::ActiveStream},
        resident_model::Session,
        resident_speculation::device_round::{
            self, CONTROL_BYTES, Control, Decision, MAX_STOPS, Mode,
        },
    },
    kv_dtype::KvDtype,
};
use anyhow::{Context as _, Result, anyhow, bail, ensure};

const KERNEL: &str = "mtp_round_control";

/// Persistent device state of the control launch.
pub(in crate::kernels::cuda::stream_forward) struct RoundControl<'m, 'ctx> {
    function: Function<'m, 'ctx>,
    control: Buffer<'ctx>,
    stops: Buffer<'ctx>,
    stops_host: Vec<u32>,
}

/// One decided verify forward: the committed cursor, the device decision, and the
/// emitted argmax chain (`accepted` proposals, then the correction).
pub(in crate::kernels::cuda) struct Decided {
    pub(in crate::kernels::cuda) decision: Decision,
    pub(in crate::kernels::cuda) chain: Vec<u32>,
    pub(in crate::kernels::cuda) past: usize,
}

fn stop_table(stops: &[u32]) -> Result<(Vec<u8>, Vec<u32>)> {
    ensure!(
        stops.len() <= MAX_STOPS,
        "device round supports at most {MAX_STOPS} stop tokens (found {})",
        stops.len()
    );
    let mut table = [u32::MAX; MAX_STOPS];
    table[..stops.len()].copy_from_slice(stops);
    Ok((
        table.iter().flat_map(|word| word.to_le_bytes()).collect(),
        stops.to_vec(),
    ))
}

impl<'m, 'ctx> RoundControl<'m, 'ctx> {
    fn new(context: &'ctx Context, module: &'m Module<'ctx>, table: &[u8]) -> Result<Self> {
        let function = module
            .function(KERNEL)
            .with_context(|| format!("resolve {KERNEL}; rebuild the NVPTX module"))?;
        let control = Buffer::new(context, CONTROL_BYTES)?;
        let stops = Buffer::new(context, MAX_STOPS * 4)?;
        stops.upload_at(0, table)?;
        Ok(Self {
            function,
            control,
            stops,
            stops_host: Vec::new(),
        })
    }
}

impl<'m, 'ctx> StreamForward<'m, '_, 'ctx> {
    /// Switch the device decision on for this stream's recorded verify forwards, with
    /// `stops` as the stop-token table. Returns the process mode; `Off` changes nothing.
    /// Call before the first verify forward of a decode, with no forward in flight.
    pub(in crate::kernels::cuda) fn enable_device_round(&self, stops: &[u32]) -> Result<Mode> {
        let mode = device_round::current()?;
        if mode == Mode::Off {
            return Ok(mode);
        }
        ensure!(
            self.record.is_some() && self.verify_export.is_some(),
            "device round requires enable_gdn_record"
        );
        let (table, host) = stop_table(stops)?;
        self.stream.synchronize()?;
        let mut slot = self
            .kernels
            .verify
            .round
            .try_borrow_mut()
            .map_err(|_| anyhow!("device round state is in use"))?;
        match slot.as_mut() {
            Some(round) => {
                round.stops.upload_at(0, &table)?;
                round.stops_host = host;
            }
            None => {
                let mut round = RoundControl::new(self.context, self.module, &table)?;
                round.stops_host = host;
                *slot = Some(round);
                // Executables captured without the control launch must not replay.
                if let Some(graph) = &self.verify_graph {
                    graph
                        .try_borrow_mut()
                        .map_err(|_| anyhow!("verify graph is already in use"))?
                        .invalidate();
                }
            }
        }
        Ok(mode)
    }

    pub(in crate::kernels::cuda::stream_forward) fn device_round_enabled(&self) -> bool {
        self.kernels
            .verify
            .round
            .try_borrow()
            .is_ok_and(|slot| slot.is_some())
    }

    /// Enqueue `mtp_round_control` after the head of a `Head::EveryRow` forward; a
    /// no-op for every other forward and while the device round is not enabled.
    pub(in crate::kernels::cuda::stream_forward) fn enqueue_device_round(
        &self,
        active: &ActiveStream<'_, 'ctx>,
        head: Head,
        rows: usize,
    ) -> Result<()> {
        if head != Head::EveryRow {
            return Ok(());
        }
        let slot = self
            .kernels
            .verify
            .round
            .try_borrow()
            .map_err(|_| anyhow!("device round state is in use"))?;
        let Some(round) = slot.as_ref() else {
            return Ok(());
        };
        ensure!(
            (MIN_VERIFY_ROWS..=VERIFY_ROWS).contains(&rows),
            "device round rows must be in {MIN_VERIFY_ROWS}..={VERIFY_ROWS}"
        );
        // SAFETY: Token slot, result slot, stop table and control block are live
        // allocations of this context (arena slots planned for max_rows >= rows, buffers
        // owned by `Verify`); the launch is stream-ordered after the head and export, and
        // the caller synchronizes the stream (or captures it) before anything is released.
        let e = unsafe { Enqueue::new(active, &self.kernels) };
        let args = Args::new()
            .ptrs(&[
                self.slots.tokens,
                self.slots.result,
                round.stops.pointer(),
                round.control.pointer(),
            ])
            .u32(to_u32(rows)?)
            .u32(to_u32(self.shapes.vocabulary)?)
            .u32(to_u32(MAX_STOPS)?);
        e.launch(&round.function, [1, 1, 1], [1, 1, 1], args)
    }

    /// `forward_verify_recorded` that reads the 16-byte control block instead of every
    /// row's greedy record. `tokens` is `[pending, proposals..]`. In `check` mode the
    /// records are downloaded too and must reproduce the device decision on the host.
    pub(in crate::kernels::cuda) fn forward_verify_decided(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<Decided> {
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
        ensure!(self.device_round_enabled(), "device round is not enabled");
        let base_past = session.cursor.past();
        let state = session.state.extent().0;
        self.recorded.set(None);
        self.recording.set(true);
        let result = self.execute(tokens, session, Head::EveryRow, |forward| {
            forward.read_decision(tokens)
        });
        self.recording.set(false);
        let ((decision, chain), past) = result?;
        self.recorded.set(Some(Recorded {
            rows,
            base_past,
            state,
        }));
        Ok(Decided {
            decision,
            chain,
            past,
        })
    }

    pub(in crate::kernels::cuda::stream_forward) fn read_decision(
        &self,
        tokens: &[u32],
    ) -> Result<(Decision, Vec<u32>)> {
        let rows = tokens.len();
        let slot = self
            .kernels
            .verify
            .round
            .try_borrow()
            .map_err(|_| anyhow!("device round state is in use"))?;
        let round = slot.as_ref().context("device round is not enabled")?;
        let mut bytes = [0_u8; CONTROL_BYTES];
        round.control.download_at(0, &mut bytes)?;
        let control = device_round::parse_control(&bytes, rows, self.shapes.vocabulary)?;
        let decision = match control {
            Control::Decided(decision) => decision,
            Control::Rejected { row } => {
                self.read_selected(rows)?;
                bail!("device round rejected greedy record {row} that the host parses");
            }
        };
        let proposals = &tokens[1..];
        let mut chain = device_round::implied_chain(proposals, &decision);
        if device_round::current()? == Mode::Check {
            let selected = self.read_selected(rows)?;
            let oracle = device_round::decide(proposals, &selected, &round.stops_host)?;
            ensure!(
                oracle == decision && selected[..=decision.accepted] == chain[..],
                "device round decision {decision:?} differs from host oracle {oracle:?}"
            );
            chain = selected;
        }
        Ok((decision, chain))
    }

    fn read_selected(&self, rows: usize) -> Result<Vec<u32>> {
        let mut bytes = vec![0_u8; rows * SELECTION_BYTES];
        self.arena
            .download_at(self.slots.result_offset, &mut bytes)?;
        bytes
            .as_chunks::<SELECTION_BYTES>()
            .0
            .iter()
            .map(|record| parse_selection(record, self.shapes.vocabulary))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_STOPS, stop_table};

    #[test]
    fn stop_table_pads_with_a_value_no_token_equals() {
        let (bytes, host) = stop_table(&[7, 9]).unwrap();
        assert_eq!(bytes.len(), MAX_STOPS * 4);
        assert_eq!(&bytes[..8], [7, 0, 0, 0, 9, 0, 0, 0]);
        assert!(bytes[8..].iter().all(|&byte| byte == 0xff));
        assert_eq!(host, [7, 9]);
        assert!(stop_table(&[0; MAX_STOPS + 1]).is_err());
        assert!(stop_table(&[]).is_ok());
    }
}
