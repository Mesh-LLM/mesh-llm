//! `MESH_SPECIALIZE_GDN_VERIFY_V2=on`: the fused-record verify round without its
//! five per-layer device copies and without the legacy conv's FP32 diagnostics.
//!
//! Per GDN layer the unchanged Fused path enqueues the history copy, the `k`, `decay`
//! and raw-QKV record copies, `causal_conv4_bf16_ninfer_silu`, the history copy back
//! and `gdn_recurrent_ninfer_record`. v2 enqueues `gdn_verify_conv_v2` (conv, history
//! rebuild, pre-history and raw-QKV records) and `gdn_recurrent_ninfer_record_v2`
//! (the record plus `k` and `decay` records): two launches, no copies. Both launches
//! have fixed grids per graph shape and no host interaction.

use super::{GdnRecord, Mode};
use crate::kernels::{
    cuda::{
        driver::{Function, Module},
        resident_state::ResidentState,
        stream_forward::ops::{Args, Enqueue, to_u32},
    },
    decode_codegen::{Silu, current_silu},
    gdn_verify_v2::{CONV_BLOCK, CONV_KERNEL, ENV, RECORD_KERNEL, admits, enabled},
};
use anyhow::{Result, bail, ensure};

#[path = "fp32_window.rs"]
mod fp32_window;

pub(in super::super) const SPLIT_STATE_ENV: &str = "MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE";
const SPLIT_RECORD_KERNEL: &str = "gdn_recurrent_ninfer_record_v2_split";

/// The v2 kernels, resolved only when the switch is on.
pub(super) struct V2<'m, 'ctx> {
    conv: Function<'m, 'ctx>,
    record: Function<'m, 'ctx>,
    split_record: Option<Function<'m, 'ctx>>,
    fp32_window: Option<Function<'m, 'ctx>>,
}

impl<'m, 'ctx> V2<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        if !enabled()? {
            ensure!(
                crate::kernels::verify_gdn_conv_arithmetic::current()?
                    == crate::kernels::verify_gdn_conv_arithmetic::Arithmetic::Rounded,
                "FP32-window convolution requires MESH_SPECIALIZE_GDN_VERIFY_V2=on"
            );
            return Ok(None);
        }
        ensure!(
            current_silu()? == Silu::Ninfer,
            "{ENV}=on requires MESH_SPECIALIZE_DECODE_SILU=ninfer (the default)"
        );
        let split_record = match std::env::var_os(SPLIT_STATE_ENV) {
            None => Some(module.function(SPLIT_RECORD_KERNEL)?),
            Some(value) if value == "on" => Some(module.function(SPLIT_RECORD_KERNEL)?),
            Some(value) if value == "off" => None,
            Some(value) => bail!("{SPLIT_STATE_ENV} must be off or on (found {value:?})"),
        };
        Ok(Some(Self {
            conv: module.function(CONV_KERNEL)?,
            record: module.function(RECORD_KERNEL)?,
            split_record,
            fp32_window: fp32_window::resolve(module)?,
        }))
    }

    pub(super) fn has_split_record(&self) -> bool {
        self.split_record.is_some()
    }
}

impl GdnRecord<'_, '_> {
    pub(in super::super) fn has_split_record(&self) -> bool {
        self.v2.as_ref().is_some_and(V2::has_split_record)
    }

    pub(in super::super) fn split_applies(&self, live_ninfer: bool, rows: usize) -> bool {
        self.has_split_record() && self.v2_applies(self.mode(live_ninfer), rows)
    }

    /// Whether this layer's verify forward of `rows` rows uses the v2 launches. Recovery
    /// capture observes the legacy copies, so it keeps the legacy path.
    pub(in super::super) fn v2_applies(&self, mode: Mode, rows: usize) -> bool {
        self.v2.is_some()
            && mode == Mode::Fused
            && self.capture.borrow().is_none()
            && admits(rows, self.dims.channels(), self.dims.width)
    }

    /// `gdn_verify_conv_v2`: writes `output` (`g.conv[1]`), the rebuilt persistent
    /// `history`, and this layer's `pre_history` and raw-QKV records.
    pub(in super::super) fn conv_v2(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        ordinal: usize,
        [input, weight, history, output]: [u64; 4],
        rows: usize,
    ) -> Result<()> {
        let v2 = self
            .v2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("v2 not resolved"))?;
        let a = self.addrs(ordinal)?;
        self.mode.set(Mode::Fused);
        let channels = self.dims.channels();
        let args = Args::new()
            .ptrs(&[input, weight, history, a.pre_history, a.qkv, output])
            .u32(to_u32(rows)?)
            .u32(to_u32(channels)?);
        e.launch(
            &v2.conv,
            [to_u32(channels / CONV_BLOCK)?, 1, 1],
            [to_u32(CONV_BLOCK)?, 1, 1],
            args,
        )
    }

    /// `gdn_recurrent_ninfer_record_v2`: `launch_fused` plus the `k` and `decay` records.
    pub(in super::super) fn launch_fused_v2(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        ordinal: usize,
        recurrence: Args,
        (shape, state, recurrent): ([[u32; 3]; 2], &ResidentState<'_>, &str),
    ) -> Result<()> {
        let v2 = self
            .v2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("v2 not resolved"))?;
        let a = self.addrs(ordinal)?;
        let [grid, block] = shape;
        let (function, bank) = if let Some(split) = &v2.split_record
            && state.gdn_binding().is_some()
        {
            (split, state.other_gdn_state(recurrent)?)
        } else {
            (&v2.record, a.pre_state)
        };
        let args = recurrence.ptrs(&[bank, a.delta, a.k, a.decay]);
        e.launch(function, grid, block, args)
    }
}
