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
        stream_forward::ops::{Args, Enqueue, to_u32},
    },
    decode_codegen::{Silu, current_silu},
    gdn_verify_v2::{CONV_BLOCK, CONV_KERNEL, ENV, RECORD_KERNEL, admits, enabled},
};
use anyhow::{Result, ensure};

#[path = "fp32_window.rs"]
mod fp32_window;

/// The v2 kernels, resolved only when the switch is on.
pub(super) struct V2<'m, 'ctx> {
    conv: Function<'m, 'ctx>,
    record: Function<'m, 'ctx>,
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
        Ok(Some(Self {
            conv: module.function(CONV_KERNEL)?,
            record: module.function(RECORD_KERNEL)?,
            fp32_window: fp32_window::resolve(module)?,
        }))
    }
}

impl GdnRecord<'_, '_> {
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
        shape: [[u32; 3]; 2],
    ) -> Result<()> {
        let v2 = self
            .v2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("v2 not resolved"))?;
        let a = self.addrs(ordinal)?;
        let [grid, block] = shape;
        let args = recurrence.ptrs(&[a.pre_state, a.delta, a.k, a.decay]);
        e.launch(&v2.record, grid, block, args)
    }
}
