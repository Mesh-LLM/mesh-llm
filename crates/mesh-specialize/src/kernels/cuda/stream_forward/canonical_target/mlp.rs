//! Ordinary-arithmetic canonical NVFP4 MLP dispatch and default-off shared experiments.
use super::super::{
    ops::{Args, Enqueue, to_u32},
    program::MlpSlots,
    weights::{Arithmetic, MlpWeights, ProjectionWeights},
};
use anyhow::{Context as _, Result, ensure};

pub(super) fn prepare_layer0(specs: &mut [super::BufferSpec]) -> Result<()> {
    super::super::nvfp4_swiglu_a16::extend_lifetimes(specs)?;
    let at = |name: &str| {
        specs
            .iter()
            .position(|s| s.name == name)
            .with_context(|| format!("layer0 MLP slot missing: {name}"))
    };
    let (activation, down) = (at("mlp4.act.values")?, at("mlp4.down.values")?);
    specs[activation].last = specs[activation].last.max(specs[down].first);
    Ok(())
}

pub(super) fn prepare_verify_fp8(specs: &mut [super::BufferSpec]) -> Result<()> {
    let at = |name: &str| {
        specs
            .iter()
            .position(|s| s.name == name)
            .with_context(|| format!("verify FP8 MLP slot missing: {name}"))
    };
    let step = specs[at("mlp8.down.values")?].first;
    let indices = [at("mlp8.act.values")?, at("post.sum")?, at("hidden")?];
    for index in indices {
        specs[index].first = specs[index].first.min(step);
        specs[index].last = specs[index].last.max(step);
    }
    Ok(())
}

fn verify_applies(enabled: bool, full: bool, verify: bool, rows: usize) -> bool {
    !full && crate::kernels::canonical_target::applies(enabled, verify, rows)
}

fn fp8_gate_launch(
    w: &ProjectionWeights,
    input: u64,
    slots: &super::super::program::ProjectionSlots,
    rows: usize,
) -> Result<([u32; 3], Args)> {
    ensure!(
        matches!(w.arithmetic, Arithmetic::Fp8) && w.width == 5120 && w.channels == 17408,
        "verify FP8 gate/up requires 5120/17408 geometry"
    );
    Ok((
        [1088, to_u32(rows)?, 1],
        Args::new()
            .ptrs(&[input, w.weight, w.scale, slots.values, slots.raw])
            .u32(17408)
            .u32(5120)
            .u32(to_u32(rows)?),
    ))
}

fn fp8_down_launch(
    w: &ProjectionWeights,
    pointers: [u64; 3],
    rows: usize,
) -> Result<([u32; 3], Args)> {
    ensure!(
        matches!(w.arithmetic, Arithmetic::Fp8) && w.width == 17408 && w.channels == 5120,
        "verify FP8 down/add requires 17408/5120 geometry"
    );
    let [input, residual, output] = pointers;
    Ok((
        [320, to_u32(rows)?, 1],
        Args::new()
            .ptrs(&[input, w.weight, w.scale, residual, output])
            .u32(5120)
            .u32(17408)
            .u32(to_u32(rows)?),
    ))
}

fn layer0_applies(
    enabled: bool,
    full: bool,
    verify: bool,
    rows: usize,
    site: (usize, bool),
) -> bool {
    !full && site == (0, true) && crate::kernels::canonical_target::applies(enabled, verify, rows)
}

fn layer0_args(w: &MlpWeights, pointers: [u64; 4], rows: usize) -> Result<[Args; 2]> {
    let inverse = |p: &ProjectionWeights| match p.arithmetic {
        Arithmetic::Nvfp4 {
            inverse_weight_divisor,
            ..
        } => Ok(inverse_weight_divisor),
        Arithmetic::Fp8 => anyhow::bail!("layer0 MLP requires NVFP4"),
    };
    ensure!(
        w.nvfp4
            && w.gate.width == 5120
            && w.up.width == 5120
            && w.gate.channels == 17408
            && w.up.channels == 17408
            && w.down.width == 17408
            && w.down.channels == 5120,
        "layer0 MLP requires NVFP4 5120/17408/5120 geometry"
    );
    let [input, activation, residual, output] = pointers;
    Ok([
        Args::new()
            .ptrs(&[
                input,
                w.gate.weight,
                w.gate.scale,
                w.up.weight,
                w.up.scale,
                activation,
            ])
            .u32(17408)
            .u32(to_u32(rows)?)
            .f32(inverse(&w.gate)?)
            .f32(inverse(&w.up)?),
        Args::new()
            .ptrs(&[activation, w.down.weight, w.down.scale, residual, output])
            .u32(5120)
            .u32(to_u32(rows)?)
            .f32(inverse(&w.down)?),
    ])
}

/// The split entry replaces a selected shared T5 only at 4-5 rows.
fn split_selection(resolved: bool, shared: [bool; 2], rows: usize) -> [bool; 2] {
    let wide = resolved && crate::kernels::canonical_target::verify_shared::wide_rows(rows);
    shared.map(|on| on && wide)
}

fn verify_nvfp4_grids(rows: usize, shared: [bool; 2], split: [bool; 2]) -> Result<[[u32; 3]; 2]> {
    use crate::kernels::canonical_nvfp4_rows::{Operator, shared_split_geometry};
    ensure!((2..=5).contains(&rows), "verify MLP requires rows2..5");
    let tokens = to_u32(rows)?;
    let [swiglu, down] = shared;
    Ok([
        if split[0] {
            shared_split_geometry(Operator::SwiGlu, 17408, rows)?
        } else if swiglu {
            crate::kernels::canonical_nvfp4_rows::shared_swiglu_geometry(17408, rows)?
        } else {
            [2176, tokens, 1]
        },
        if split[1] {
            shared_split_geometry(Operator::DownAdd, 5120, rows)?
        } else if down {
            crate::kernels::canonical_nvfp4_rows::shared_down_geometry(5120, rows)?
        } else {
            [320, tokens, 1]
        },
    ])
}

impl Enqueue<'_, '_, '_, '_> {
    pub(in crate::kernels::cuda::stream_forward) fn verify_mlp(
        &self,
        w: &MlpWeights,
        s: &super::super::program::Slots,
        rows: usize,
    ) -> Result<bool> {
        let k = self.kernels.gdn_input.as_ref();
        if !verify_applies(
            k.is_some_and(|k| k.verify_mlp_add.is_some()),
            self.canonical,
            self.verify,
            rows,
        ) {
            return Ok(false);
        }
        let k = k.context("verify MLP kernels missing")?;
        if w.nvfp4 {
            let functions = k
                .layer0_mlp
                .as_ref()
                .context("ordinary NVFP4 handles missing")?;
            let args = layer0_args(
                w,
                [s.post_x, s.mlp_nvfp4.activation[0], s.post_sum, s.hidden],
                rows,
            )?;
            let shared = [
                (&k.verify_shared_swiglu, &k.verify_shared_swiglu_enqueues),
                (&k.verify_shared_down, &k.verify_shared_down_enqueues),
            ];
            let present = shared.map(|(handles, _)| handles.is_some());
            let split = split_selection(k.verify_shared_split.is_some(), present, rows);
            let grids = verify_nvfp4_grids(rows, present, split)?;
            for (index, args) in args.into_iter().enumerate() {
                let (handles, count) = shared[index];
                let function = match (handles, &k.verify_shared_split) {
                    (Some(_), Some(wide)) if split[index] => {
                        let count = &k.verify_shared_split_enqueues;
                        count.set(count.get() + 1);
                        &wide[index]
                    }
                    (Some(handles), _) => &handles[rows - 1],
                    (None, _) => &functions[index],
                };
                self.launch(function, grids[index], [256, 1, 1], args)?;
                if handles.is_some() {
                    count.set(count.get() + 1);
                }
                k.verify_mlp_enqueues[index].set(k.verify_mlp_enqueues[index].get() + 1);
            }
        } else {
            self.verify_fp8_mlp(w, s, rows)?;
        }
        Ok(true)
    }

    fn verify_fp8_mlp(
        &self,
        w: &MlpWeights,
        s: &super::super::program::Slots,
        rows: usize,
    ) -> Result<()> {
        let k = self
            .kernels
            .gdn_input
            .as_ref()
            .context("verify MLP kernels missing")?;
        let m = &s.mlp_fp8;
        for (index, (w, slots)) in [(&w.gate, &m.gate), (&w.up, &m.up)].into_iter().enumerate() {
            let (grid, args) = fp8_gate_launch(w, s.post_x, slots, rows)?;
            self.ordinary_fp8_projection(w.channels, rows, grid, args)?;
            let count = &k.verify_mlp_enqueues[index + 2];
            count.set(count.get() + 1);
        }
        self.silu_product(m.gate.values, m.up.values, m.activation, rows * 17408)?;
        k.verify_mlp_enqueues[4].set(k.verify_mlp_enqueues[4].get() + 1);
        let (grid, args) = fp8_down_launch(&w.down, [m.activation[0], s.post_sum, s.hidden], rows)?;
        self.ordinary_fp8_add(1, rows, grid, args)?;
        k.verify_mlp_enqueues[5].set(k.verify_mlp_enqueues[5].get() + 1);
        Ok(())
    }

    pub(in crate::kernels::cuda::stream_forward) fn layer0_mlp(
        &self,
        site: (usize, bool),
        w: &MlpWeights,
        s: &super::super::program::Slots,
        rows: usize,
    ) -> Result<bool> {
        let k = self.kernels.gdn_input.as_ref();
        if !layer0_applies(
            k.is_some_and(|k| k.layer0_mlp.is_some()),
            self.canonical,
            self.verify,
            rows,
            site,
        ) {
            return Ok(false);
        }
        let k = k.context("layer0 MLP kernels missing")?;
        let functions = k
            .layer0_mlp
            .as_ref()
            .context("layer0 MLP handles missing")?;
        let args = layer0_args(
            w,
            [s.post_x, s.mlp_nvfp4.activation[0], s.post_sum, s.hidden],
            rows,
        )?;
        for (index, args) in args.into_iter().enumerate() {
            let channels = if index == 0 { 2176 } else { 320 };
            self.launch(
                &functions[index],
                [channels, to_u32(rows)?, 1],
                [256, 1, 1],
                args,
            )?;
            k.layer0_enqueues[index].set(k.layer0_enqueues[index].get() + 1);
        }
        Ok(true)
    }

    pub(in crate::kernels::cuda::stream_forward) fn canonical_swiglu(
        &self,
        w: &MlpWeights,
        input: u64,
        s: &MlpSlots,
        rows: usize,
    ) -> Result<bool> {
        let (
            Arithmetic::Nvfp4 {
                inverse_weight_divisor: gate,
                ..
            },
            Arithmetic::Nvfp4 {
                inverse_weight_divisor: up,
                ..
            },
        ) = (w.gate.arithmetic, w.up.arithmetic)
        else {
            anyhow::bail!("canonical SwiGLU requires NVFP4")
        };
        ensure!(
            w.gate.width == 5120 && w.up.width == 5120 && w.gate.channels == w.up.channels,
            "unsupported canonical SwiGLU shape"
        );
        let k = self
            .kernels
            .canonical
            .as_ref()
            .context("canonical kernels missing")?;
        let (function, grid) = match &k.swiglu_shared {
            Some(handles) => (
                handles
                    .get(rows.checked_sub(1).context("empty shared SwiGLU rows")?)
                    .context("shared SwiGLU requires at most five rows")?,
                crate::kernels::canonical_nvfp4_rows::shared_swiglu_geometry(
                    w.gate.channels,
                    rows,
                )?,
            ),
            None => (&k.swiglu, [to_u32(w.gate.channels / 8)?, to_u32(rows)?, 1]),
        };
        self.launch(
            function,
            grid,
            [256, 1, 1],
            Args::new()
                .ptrs(&[
                    input,
                    w.gate.weight,
                    w.gate.scale,
                    w.up.weight,
                    w.up.scale,
                    s.activation[0],
                ])
                .u32(to_u32(w.gate.channels)?)
                .u32(to_u32(rows)?)
                .f32(gate)
                .f32(up),
        )?;
        if k.swiglu_shared.is_some() {
            k.swiglu_shared_selections
                .set(k.swiglu_shared_selections.get() + 1);
        }
        k.selections.set(k.selections.get() + 1);
        Ok(true)
    }

    pub(in crate::kernels::cuda::stream_forward) fn canonical_down(
        &self,
        w: &ProjectionWeights,
        input: u64,
        output: [u64; 2],
        rows: usize,
    ) -> Result<bool> {
        let Arithmetic::Nvfp4 {
            inverse_weight_divisor: alpha,
            ..
        } = w.arithmetic
        else {
            anyhow::bail!("canonical down requires NVFP4")
        };
        ensure!(
            w.width == 17408 && w.channels.is_multiple_of(16),
            "unsupported canonical down shape"
        );
        let k = self
            .kernels
            .canonical
            .as_ref()
            .context("canonical kernels missing")?;
        let (function, grid) = match &k.down_shared {
            Some(handles) => (
                handles
                    .get(rows.checked_sub(1).context("empty shared down rows")?)
                    .context("shared down requires at most five rows")?,
                crate::kernels::canonical_nvfp4_rows::shared_down_geometry(w.channels, rows)?,
            ),
            None => (&k.down, [to_u32(w.channels / 16)?, to_u32(rows)?, 1]),
        };
        self.launch(
            function,
            grid,
            [256, 1, 1],
            Args::new()
                .ptrs(&[input, w.weight, w.scale, output[0], output[1]])
                .u32(to_u32(w.channels)?)
                .u32(to_u32(rows)?)
                .f32(alpha),
        )?;
        if k.down_shared.is_some() {
            k.down_shared_selections
                .set(k.down_shared_selections.get() + 1);
        }
        k.selections.set(k.selections.get() + 1);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{
        plan::ArenaPlan,
        program::{Shapes, forward_program},
    };
    use super::*;

    #[test]
    fn layer0_dispatch_excludes_other_layers_roles_and_full_canonical() {
        for enabled in [false, true] {
            for full in [false, true] {
                for verify in [false, true] {
                    for rows in 0..=6 {
                        for site in [(0, true), (0, false), (1, true), (3, false)] {
                            assert_eq!(
                                layer0_applies(enabled, full, verify, rows, site),
                                enabled
                                    && !full
                                    && verify
                                    && (2..=5).contains(&rows)
                                    && site == (0, true)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn verify_mlp_role_is_independent_of_layer_index_and_kind() {
        for enabled in [false, true] {
            for full in [false, true] {
                for verify in [false, true] {
                    for rows in 0..=8 {
                        assert_eq!(
                            verify_applies(enabled, full, verify, rows),
                            enabled && !full && verify && (2..=5).contains(&rows)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn verify_fp8_abi_uses_bf16_gate_up_then_fused_down_add() {
        use super::super::super::program::ProjectionSlots;
        let slots = ProjectionSlots {
            codes: 1,
            scales: 2,
            effective: 0,
            values: 5,
            raw: 6,
        };
        let mut w = ProjectionWeights {
            weight: 3,
            scale: 4,
            width: 5120,
            channels: 17408,
            arithmetic: Arithmetic::Fp8,
        };
        for rows in 2..=5 {
            let (grid, args) = fp8_gate_launch(&w, 10, &slots, rows).unwrap();
            assert_eq!(grid, [1088, u32::try_from(rows).unwrap(), 1]);
            assert_eq!(
                args.words(),
                [10, 3, 4, 5, 6, 17408, 5120, u64::try_from(rows).unwrap()]
            );
        }
        w.width = 17408;
        w.channels = 5120;
        for rows in 2..=5 {
            let (grid, args) = fp8_down_launch(&w, [10, 11, 12], rows).unwrap();
            assert_eq!(grid, [320, u32::try_from(rows).unwrap(), 1]);
            assert_eq!(
                args.words(),
                [10, 3, 4, 11, 12, 5120, 17408, u64::try_from(rows).unwrap()]
            );
        }
        assert!(fp8_gate_launch(&w, 10, &slots, 2).is_err());
        w.channels = 5121;
        assert!(fp8_down_launch(&w, [10, 11, 12], 2).is_err());
    }

    #[test]
    fn verify_mlp_plans_cover_both_kinds_at_large_and_tiny_capacities() {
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
        for rows in [2, 3, 4, 5, 2048] {
            let mut specs = forward_program(&shapes, rows, false).unwrap();
            prepare_layer0(&mut specs).unwrap();
            prepare_verify_fp8(&mut specs).unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            for (left, right) in [
                ("post.x", "mlp4.act.values"),
                ("mlp4.act.values", "hidden"),
                ("mlp8.act.values", "hidden"),
                ("post.sum", "hidden"),
                ("mlp8.gate.values", "mlp8.up.values"),
            ] {
                let (a, b) = (plan.get(left).unwrap(), plan.get(right).unwrap());
                assert!(a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset);
            }
        }
    }

    #[test]
    fn layer0_abi_keeps_ordinary_divisors_and_fused_residual() {
        let projection = |weight, scale, width, channels, divisor| ProjectionWeights {
            weight,
            scale,
            width,
            channels,
            arithmetic: Arithmetic::Nvfp4 {
                input_scale: 1.0,
                factor: 1.0,
                inverse_weight_divisor: divisor,
            },
        };
        let mut w = MlpWeights {
            gate: projection(2, 3, 5120, 17408, 0.5),
            up: projection(4, 5, 5120, 17408, 0.25),
            down: projection(7, 8, 17408, 5120, 0.125),
            nvfp4: true,
        };
        for rows in 2..=5 {
            let tokens = u32::try_from(rows).unwrap();
            for swiglu in [false, true] {
                for down in [false, true] {
                    assert_eq!(
                        verify_nvfp4_grids(rows, [swiglu, down], [false; 2]).unwrap(),
                        [
                            [2176, if swiglu { 1 } else { tokens }, 1],
                            [320, if down { 1 } else { tokens }, 1],
                        ]
                    );
                }
            }
            let [front, down] = layer0_args(&w, [1, 6, 9, 10], rows).unwrap();
            assert_eq!(
                front.words(),
                [
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    17408,
                    u64::try_from(rows).unwrap(),
                    u64::from(0.5_f32.to_bits()),
                    u64::from(0.25_f32.to_bits())
                ]
            );
            assert_eq!(
                down.words(),
                [
                    6,
                    7,
                    8,
                    9,
                    10,
                    5120,
                    u64::try_from(rows).unwrap(),
                    u64::from(0.125_f32.to_bits())
                ]
            );
        }
        w.down.width = 5120;
        assert!(layer0_args(&w, [1, 6, 9, 10], 2).is_err());
        w.down.width = 17408;
        w.gate.width = 6144;
        assert!(layer0_args(&w, [1, 6, 9, 10], 2).is_err());
        w.gate.width = 5120;
        w.up.channels = 17409;
        assert!(layer0_args(&w, [1, 6, 9, 10], 2).is_err());
        w.up.channels = 17408;
        w.nvfp4 = false;
        assert!(layer0_args(&w, [1, 6, 9, 10], 2).is_err());
        for rows in [0, 1, 6, 2048] {
            for shared in [[false; 2], [true, false], [false, true], [true; 2]] {
                assert!(verify_nvfp4_grids(rows, shared, shared).is_err());
            }
        }
    }

    #[test]
    fn split_replaces_only_selected_shared_entries_at_four_or_five_rows() {
        for rows in 2..=5 {
            for shared in [[false; 2], [true, false], [false, true], [true; 2]] {
                for resolved in [false, true] {
                    let split = split_selection(resolved, shared, rows);
                    let wide = resolved && rows >= 4;
                    assert_eq!(split, shared.map(|on| on && wide));
                    let grids = verify_nvfp4_grids(rows, shared, split).unwrap();
                    assert_eq!(grids[0][0], if split[0] { 4352 } else { 2176 });
                    assert_eq!(grids[1][0], if split[1] { 640 } else { 320 });
                    for (index, grid) in grids.iter().enumerate() {
                        let rows = u32::try_from(rows).unwrap();
                        assert_eq!(grid[1], if shared[index] { 1 } else { rows });
                    }
                }
            }
        }
    }

    #[test]
    fn layer0_plan_keeps_front_input_activation_and_down_output_disjoint() {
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
        for rows in [2, 3, 4, 5, 2048] {
            let mut specs = forward_program(&shapes, rows, false).unwrap();
            prepare_layer0(&mut specs).unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            for (left, right) in [
                ("post.x", "mlp4.act.values"),
                ("mlp4.act.values", "hidden"),
                ("post.sum", "hidden"),
                ("mlp4.act.values", "mlp4.down.values"),
            ] {
                let (a, b) = (plan.get(left).unwrap(), plan.get(right).unwrap());
                assert!(a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset);
            }
        }
    }
}
