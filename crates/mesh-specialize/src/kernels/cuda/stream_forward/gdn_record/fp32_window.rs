//! Narrow dispatch for the CHANGED convolution. Recurrence and record layout stay v2.
use super::super::{GdnRecord, Mode};
use crate::kernels::{
    cuda::{
        driver::{Function, Module},
        stream_forward::{
            ops::{Args, Enqueue, to_u32},
            program::GdnSlots,
            verify_schedule::Pointers,
            weights::{Arithmetic as ProjectionArithmetic, GdnWeights},
        },
    },
    decode_codegen::{Silu, current_silu},
    verify_gdn_conv_arithmetic::{self as selection, Arithmetic, BLOCK, ENV, KERNEL},
};
use anyhow::{Result, ensure};

pub(super) fn resolve<'m, 'ctx>(module: &'m Module<'ctx>) -> Result<Option<Function<'m, 'ctx>>> {
    match selection::current()? {
        Arithmetic::Rounded => Ok(None),
        Arithmetic::Fp32Window => {
            ensure!(
                current_silu()? == Silu::Ninfer,
                "{ENV}=fp32-window requires ninfer SiLU"
            );
            module.function(KERNEL).map(Some)
        }
    }
}

impl GdnRecord<'_, '_> {
    pub(in crate::kernels::cuda::stream_forward) fn conv_selected(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        w: &GdnWeights,
        g: &GdnSlots,
        record: (usize, Mode),
        history: u64,
        rows: usize,
    ) -> Result<()> {
        let (ordinal, mode) = record;
        if self.fp32_window_applies(e, w, g, rows, mode)? {
            self.conv_fp32_window(e, ordinal, [g.qkv.raw, w.conv, history, g.conv[1]], rows)
        } else {
            self.conv_v2(e, ordinal, [g.qkv.values, w.conv, history, g.conv[1]], rows)
        }
    }

    /// Called after the actual projections. Reuse their exact admission predicate,
    /// including pointers, rather than trusting a profile name or a BF16 mirror.
    pub(in crate::kernels::cuda::stream_forward) fn fp32_window_applies(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        w: &GdnWeights,
        g: &GdnSlots,
        rows: usize,
        mode: Mode,
    ) -> Result<bool> {
        if selection::current()? == Arithmetic::Rounded
            || !selection::candidate_rows(rows)
            || self.capture.borrow().is_some()
        {
            return Ok(false);
        }
        let pointers = Pointers {
            input: g.norm.out,
            weight: w.qkv.weight,
            scale: w.qkv.scale,
            values: g.qkv.values,
            raw: g.qkv.raw,
        };
        let a16 = matches!(w.qkv.arithmetic, ProjectionArithmetic::Fp8)
            && e.kernels
                .verify
                .schedule()
                .admit_fp8(rows, [w.qkv.width, w.qkv.channels], &pointers)
                .is_some();
        selection::validate(
            rows,
            self.dims.channels(),
            self.dims.width,
            self.v2_applies(mode, rows),
            current_silu()? == Silu::Ninfer,
            a16,
        )?;
        Ok(true)
    }

    pub(in crate::kernels::cuda::stream_forward) fn conv_fp32_window(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        ordinal: usize,
        [input, weight, history, output]: [u64; 4],
        rows: usize,
    ) -> Result<()> {
        let function = self
            .v2
            .as_ref()
            .and_then(|v| v.fp32_window.as_ref())
            .ok_or_else(|| anyhow::anyhow!("FP32-window kernel not resolved"))?;
        let a = self.addrs(ordinal)?;
        self.mode.set(Mode::Fused);
        e.launch(
            function,
            [to_u32(self.dims.channels() / BLOCK)?, 1, 1],
            [to_u32(BLOCK)?, 1, 1],
            Args::new()
                .ptrs(&[input, weight, history, a.pre_history, a.qkv, output, 0, 0])
                .u32(to_u32(rows)?)
                .u32(to_u32(self.dims.channels())?),
        )?;
        selection::record_applied(rows);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::kernels::cuda::stream_forward::{
        gdn_gating_ninfer::Schedule as Gating,
        plan::ArenaPlan,
        program::{Shapes, forward_program_selected},
    };
    use crate::kernels::{
        gdn_prefill_schedule::Schedule as Prefill, verify_gdn_conv_arithmetic::Arithmetic,
    };

    #[test]
    fn raw_qkv_remains_live_through_convolution_and_cannot_alias_intervening_outputs() {
        let shapes = Shapes {
            hidden: 5120,
            intermediate: 17408,
            vocabulary: 248320,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_head_width: 128,
            query_heads: 24,
            kv_heads: 4,
            attention_width: 256,
            rotary_dim: 64,
        };
        for rows in [1, 2, 3, 4, 5, 2048] {
            for reuse in [false, true] {
                let plan_for = |arithmetic| {
                    forward_program_selected(
                        &shapes,
                        rows,
                        reuse,
                        Prefill::Recurrent,
                        Gating::Split,
                        arithmetic,
                    )
                    .unwrap()
                };
                let rounded = plan_for(Arithmetic::Rounded);
                let specs = plan_for(Arithmetic::Fp32Window);
                let raw = specs.iter().find(|s| s.name == "gdn.qkv.raw").unwrap();
                let conv = specs.iter().find(|s| s.name == "gdn.conv.values").unwrap();
                let rounded_raw = rounded.iter().find(|s| s.name == "gdn.qkv.raw").unwrap();
                assert_eq!(rounded_raw.first, rounded_raw.last);
                // Exact full-spec comparison: selection may change only raw's
                // last-use, and a one-row capacity has no candidate use at all.
                let mut expected = rounded.clone();
                if rows >= 2 {
                    expected
                        .iter_mut()
                        .find(|s| s.name == "gdn.qkv.raw")
                        .unwrap()
                        .last = conv.first;
                }
                assert_eq!(specs, expected);
                if rows == 1 {
                    continue;
                }
                assert_eq!(raw.last, conv.first);
                assert_eq!(raw.bytes, rows * shapes.gdn_qkv() * 4);
                let plan = ArenaPlan::place(&specs).unwrap();
                plan.validate(&specs).unwrap();
                let raw_slot = plan.get("gdn.qkv.raw").unwrap();
                for other in specs
                    .iter()
                    .filter(|s| s.name != raw.name && s.first <= raw.last && raw.first <= s.last)
                {
                    let slot = plan.get(&other.name).unwrap();
                    assert!(
                        raw_slot.offset + raw_slot.bytes <= slot.offset
                            || slot.offset + slot.bytes <= raw_slot.offset,
                        "{}",
                        other.name
                    );
                }
            }
        }
    }
}
