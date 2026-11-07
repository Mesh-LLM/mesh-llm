//! Default-off ordinary-arithmetic multirow target handles and projection enqueues.
use super::{
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::ProjectionSlots,
    weights::{Arithmetic, ProjectionWeights},
};
use crate::kernels::{
    canonical_target,
    cuda::driver::{Function, Module},
};
use anyhow::{Context as _, Result, ensure};
use std::cell::Cell;
#[path = "gdn_canonical_input.rs"]
pub(super) mod gdn_input;
mod mlp;

pub(super) struct Kernels<'m, 'ctx> {
    pub(super) projection: Function<'m, 'ctx>,
    projection_shared: Option<[Function<'m, 'ctx>; 2]>,
    pub(super) projection_shared_selections: Cell<usize>,
    pub(super) add: [Function<'m, 'ctx>; 2],
    pub(super) swiglu: Function<'m, 'ctx>,
    swiglu_shared: Option<[Function<'m, 'ctx>; 5]>,
    pub(super) swiglu_shared_selections: Cell<usize>,
    pub(super) down: Function<'m, 'ctx>,
    down_shared: Option<[Function<'m, 'ctx>; 5]>,
    pub(super) down_shared_selections: Cell<usize>,
    pub(super) conv: Function<'m, 'ctx>,
    pub(super) selections: Cell<usize>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        let shared_down = canonical_target::shared_down_enabled()?;
        let shared_swiglu = canonical_target::shared_swiglu_enabled()?;
        let shared_fp8 = canonical_target::shared_fp8_enabled()?;
        if !canonical_target::enabled()? {
            return Ok(None);
        }
        let symbols = crate::kernels::decode_load_schedule::Symbols::current()?;
        ensure!(
            symbols.gdn_conv == "fp8_a16_gdn_conv_decode_ninfer_silu"
                && symbols.nvfp4_swiglu == "nvfp4_swiglu_a16_act_ninfer_silu_loads_first"
                && symbols.add_k17408 == "fp8_a16_linear_add_decode_k17408",
            "canonical target requires qualified ordinary decode symbols"
        );
        ensure!(
            crate::kernels::fp8_decode_schedule::current()?
                == crate::kernels::fp8_decode_schedule::Schedule::A16,
            "canonical target requires ordinary A16 projection arithmetic"
        );
        ensure!(
            super::fp8_a16::add_decode()? == super::fp8_a16::AddDecode::Static
                && super::gdn_fusion_schedule::current()?.is_ninfer()
                && crate::kernels::gdn_decode_schedule::current()?
                    == crate::kernels::gdn_decode_schedule::Schedule::Ninfer
                && crate::kernels::nvfp4_swiglu_schedule::current()?
                    == crate::kernels::nvfp4_swiglu_schedule::Schedule::A16,
            "canonical target requires the qualified static-add, fused GDN and NVFP4 A16 ordinary policy"
        );
        ensure!(
            crate::kernels::attention_profile::current()?
                == crate::kernels::attention_profile::Profile::SplitDecode,
            "canonical target requires ordinary split-decode attention"
        );
        ensure!(
            super::gdn_fusion_schedule::verify_rows(2)?
                && crate::kernels::nvfp4_down_decode_schedule::current()?
                    .kernel()
                    .is_some()
                && super::head_schedule::current()?.is_batched(),
            "canonical target requires fused verify gating, ordinary A16 down, and the batched head"
        );
        Ok(Some(Self {
            projection: module.function("fp8_a16_token_rows")?,
            projection_shared: shared_fp8
                .then(|| -> Result<_> {
                    Ok([
                        module.function(crate::kernels::canonical_fp8_rows::SHARED_KERNEL)?,
                        module.function(crate::kernels::canonical_fp8_rows::SHARED_KERNEL_R80)?,
                    ])
                })
                .transpose()?,
            projection_shared_selections: Cell::new(0),
            add: [
                module.function("fp8_a16_add_token_rows_k6144")?,
                module.function("fp8_a16_add_token_rows_k17408")?,
            ],
            swiglu: module.function("nvfp4_swiglu_a16_token_rows_k5120")?,
            swiglu_shared: Self::resolve_shared(
                module,
                shared_swiglu,
                crate::kernels::canonical_nvfp4_rows::SHARED_SWIGLU,
            )?,
            swiglu_shared_selections: Cell::new(0),
            down: module.function("nvfp4_a16_linear_add_token_rows_k17408")?,
            down_shared: Self::resolve_shared(
                module,
                shared_down,
                crate::kernels::canonical_nvfp4_rows::SHARED_DOWN,
            )?,
            down_shared_selections: Cell::new(0),
            conv: module.function("gdn_canonical_conv")?,
            selections: Cell::new(0),
        }))
    }

    fn resolve_shared(
        module: &'m Module<'ctx>,
        enabled: bool,
        symbols: [&str; 5],
    ) -> Result<Option<[Function<'m, 'ctx>; 5]>> {
        if !enabled {
            return Ok(None);
        }
        let mut handles = Vec::with_capacity(5);
        for symbol in symbols {
            handles.push(module.function(symbol)?);
        }
        Ok(Some(handles.try_into().map_err(|_| {
            anyhow::anyhow!("wrong shared canonical handle count")
        })?))
    }
}

/// Shared FP8 build measured fastest at each width, 4-5 verify rows only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SharedFp8 {
    Uncapped = 0,
    Capped80 = 1,
}

/// Unmeasured widths, and every 1-3 row verify, keep the per-token kernel.
fn shared_fp8_build(channels: usize, rows: usize) -> Option<SharedFp8> {
    if !(4..=5).contains(&rows) {
        return None;
    }
    match channels {
        6144 => Some(SharedFp8::Capped80),
        5120 | 10240 | 17408 => Some(SharedFp8::Uncapped),
        _ => None,
    }
}

pub(super) fn prepare(specs: &mut [BufferSpec]) -> Result<()> {
    let full = canonical_target::enabled()?;
    let input = canonical_target::gdn_input_enabled()?;
    prepare_selected(full || input, specs)?;
    let verify_mlp = canonical_target::verify_mlp_enabled()?;
    if (canonical_target::layer0_mlp_enabled()? || verify_mlp) && !full {
        mlp::prepare_layer0(specs)?;
    }
    if verify_mlp && !full {
        mlp::prepare_verify_fp8(specs)?;
    }
    Ok(())
}

fn prepare_selected(enabled: bool, specs: &mut [BufferSpec]) -> Result<()> {
    if !enabled {
        return Ok(());
    }
    let end = specs
        .iter()
        .find(|s| s.name == "gdn.conv.values")
        .context("canonical GDN convolution slot missing")?
        .last;
    let raw = specs
        .iter_mut()
        .find(|s| s.name == "gdn.qkv.raw")
        .context("canonical GDN raw projection slot missing")?;
    raw.last = raw.last.max(end);
    Ok(())
}

impl Enqueue<'_, '_, '_, '_> {
    pub(super) fn canonical_conv(
        &self,
        pointers: [u64; 6],
        rows: usize,
        channels: usize,
        recorded: bool,
    ) -> Result<()> {
        let function = if self.canonical {
            &self
                .kernels
                .canonical
                .as_ref()
                .context("canonical GDN handle missing")?
                .conv
        } else {
            &self
                .kernels
                .gdn_input
                .as_ref()
                .context("GDN input handle missing")?
                .conv
        };
        let (grid, args) = gdn_input::conv_launch(pointers, rows, channels)?;
        self.launch(function, grid, [64, 1, 1], args)?;
        if let Some(k) = self.kernels.canonical.as_ref().filter(|_| self.canonical) {
            k.selections.set(k.selections.get() + 1);
        } else if let Some(k) = &self.kernels.gdn_input {
            let count = if recorded {
                &k.recorded_conv
            } else {
                &k.conv_enqueues
            };
            count.set(count.get() + 1);
        }
        Ok(())
    }

    pub(super) fn canonical_projection(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<bool> {
        if !self.canonical {
            return Ok(false);
        }
        ensure!(
            matches!(w.arithmetic, Arithmetic::Fp8),
            "canonical plain projection must be FP8"
        );
        let k = self
            .kernels
            .canonical
            .as_ref()
            .context("canonical kernels missing")?;
        let shared = k
            .projection_shared
            .as_ref()
            .zip(shared_fp8_build(w.channels, rows))
            .map(|(builds, build)| &builds[build as usize]);
        let (function, grid_y) = match shared {
            Some(function) => (function, 1),
            None => (&k.projection, to_u32(rows)?),
        };
        self.launch(
            function,
            [to_u32(w.channels.div_ceil(16))?, grid_y, 1],
            [256, 1, 1],
            Args::new()
                .ptrs(&[input, w.weight, w.scale, s.values, s.raw])
                .u32(to_u32(w.channels)?)
                .u32(to_u32(w.width)?)
                .u32(to_u32(rows)?),
        )?;
        k.selections.set(k.selections.get() + 1);
        if shared.is_some() {
            k.projection_shared_selections
                .set(k.projection_shared_selections.get() + 1);
        }
        Ok(true)
    }

    pub(super) fn canonical_add(
        &self,
        w: &ProjectionWeights,
        input: u64,
        output: [u64; 2],
        rows: usize,
    ) -> Result<bool> {
        if !self.canonical {
            return Ok(false);
        }
        let k = self
            .kernels
            .canonical
            .as_ref()
            .context("canonical kernels missing")?;
        let index = match w.width {
            6144 => 0,
            17408 => 1,
            _ => anyhow::bail!("unsupported canonical FP8 residual width"),
        };
        ensure!(
            w.channels.is_multiple_of(16),
            "canonical residual channels must fill CTAs"
        );
        self.launch(
            &k.add[index],
            [to_u32(w.channels / 16)?, to_u32(rows)?, 1],
            [256, 1, 1],
            Args::new()
                .ptrs(&[input, w.weight, w.scale, output[0], output[1]])
                .u32(to_u32(w.channels)?)
                .u32(to_u32(w.width)?)
                .u32(to_u32(rows)?),
        )?;
        k.selections.set(k.selections.get() + 1);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_fp8_selector_takes_only_measured_builds() {
        for rows in 1..=5 {
            for channels in [1024, 5120, 6144, 10240, 12288, 17408] {
                let expected = match ((4..=5).contains(&rows), channels) {
                    (true, 6144) => Some(SharedFp8::Capped80),
                    (true, 5120 | 10240 | 17408) => Some(SharedFp8::Uncapped),
                    _ => None,
                };
                assert_eq!(shared_fp8_build(channels, rows), expected);
            }
        }
    }

    #[test]
    fn canonical_raw_projection_survives_intervening_z_and_gating_slots() {
        let spec = |name: &str, first, last| BufferSpec {
            name: name.into(),
            bytes: 256,
            first,
            last,
        };
        let original = vec![
            spec("gdn.qkv.raw", 1, 1),
            spec("gdn.z.values", 2, 4),
            spec("gdn.conv.values", 5, 8),
        ];
        let mut off = original.clone();
        prepare_selected(false, &mut off).unwrap();
        assert_eq!(off, original);
        let mut on = original;
        prepare_selected(true, &mut on).unwrap();
        assert_eq!(on[0].last, 8);
        let plan = super::super::plan::ArenaPlan::place(&on).unwrap();
        let raw = plan.offset("gdn.qkv.raw").unwrap();
        assert_ne!(raw, plan.offset("gdn.z.values").unwrap());
        assert_ne!(raw, plan.offset("gdn.conv.values").unwrap());
    }

    #[test]
    fn gdn_input_raw_lifetime_covers_large_prompt_arenas_and_tiny_verify() {
        use super::super::{
            gdn_gating_ninfer::Schedule as Gating,
            plan::ArenaPlan,
            program::{Shapes, forward_program_selected},
        };
        use crate::kernels::{
            gdn_prefill_schedule::Schedule as Prefill, verify_gdn_conv_arithmetic::Arithmetic,
        };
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
        for capacity in [2, 3, 4, 5, 2048] {
            for reuse in [false, true] {
                let original = forward_program_selected(
                    &shapes,
                    capacity,
                    reuse,
                    Prefill::Recurrent,
                    Gating::Split,
                    Arithmetic::Rounded,
                )
                .unwrap();
                let mut off = original.clone();
                prepare_selected(false, &mut off).unwrap();
                assert_eq!(off, original);
                let mut on = original.clone();
                prepare_selected(true, &mut on).unwrap();
                let end = original
                    .iter()
                    .find(|s| s.name == "gdn.conv.values")
                    .unwrap()
                    .last;
                let mut expected = original;
                let raw = expected
                    .iter_mut()
                    .find(|s| s.name == "gdn.qkv.raw")
                    .unwrap();
                raw.last = raw.last.max(end);
                assert_eq!(on, expected);
                let plan = ArenaPlan::place(&on).unwrap();
                plan.validate(&on).unwrap();
                let raw = on.iter().find(|s| s.name == "gdn.qkv.raw").unwrap();
                let placed = plan.get(&raw.name).unwrap();
                assert_eq!(raw.bytes, capacity * shapes.gdn_qkv() * 4);
                for other in on
                    .iter()
                    .filter(|s| s.name != raw.name && s.first <= raw.last && raw.first <= s.last)
                {
                    let slot = plan.get(&other.name).unwrap();
                    assert!(
                        placed.offset + placed.bytes <= slot.offset
                            || slot.offset + slot.bytes <= placed.offset,
                        "{}",
                        other.name
                    );
                }
            }
        }
    }
}
