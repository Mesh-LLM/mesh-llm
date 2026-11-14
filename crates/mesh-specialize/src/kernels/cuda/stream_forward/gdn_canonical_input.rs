//! Verify-only ordinary QKV/Z and serial-persistence convolution, independent of full canonical.
use super::super::{
    ops::{Args, Enqueue, to_u32},
    program::{GdnSlots, ProjectionSlots},
    weights::{Arithmetic, GdnWeights, ProjectionWeights},
};
use crate::kernels::{
    canonical_target as policy,
    cuda::driver::{Function, Module},
};
use anyhow::{Context as _, Result, ensure};
use std::cell::Cell;

const PROJECTION: &str = "fp8_a16_token_rows";
const CONV: &str = "gdn_canonical_conv";
const OUTPUT: &str = "fp8_a16_add_token_rows_k6144";

pub(in crate::kernels::cuda::stream_forward) struct Kernels<F> {
    pub(in crate::kernels::cuda::stream_forward) projection: F,
    pub(in crate::kernels::cuda::stream_forward) verify_mlp_add: Option<F>,
    pub(in crate::kernels::cuda::stream_forward) verify_mlp_enqueues: [Cell<usize>; 6],
    pub(in crate::kernels::cuda::stream_forward) verify_shared_swiglu: Option<[F; 5]>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_swiglu_enqueues: Cell<usize>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_down: Option<[F; 5]>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_down_enqueues: Cell<usize>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_fp8: Option<[F; 2]>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_fp8_enqueues: Cell<usize>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_split: Option<[F; 2]>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_split_enqueues: Cell<usize>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_fp8_add: Option<[F; 2]>,
    pub(in crate::kernels::cuda::stream_forward) verify_shared_fp8_add_enqueues: Cell<usize>,
    pub(in crate::kernels::cuda::stream_forward) output: Option<F>,
    pub(in crate::kernels::cuda::stream_forward) attention: bool,
    pub(in crate::kernels::cuda::stream_forward) attention_enqueues: [Cell<usize>; 5],
    output_enqueues: Cell<usize>,
    pub(in crate::kernels::cuda::stream_forward) layer0_mlp: Option<[F; 2]>,
    pub(in crate::kernels::cuda::stream_forward) layer0_enqueues: [Cell<usize>; 2],
    pub(in crate::kernels::cuda::stream_forward) conv: F,
    qkv: Cell<usize>,
    z: Cell<usize>,
    pub(in crate::kernels::cuda::stream_forward) conv_enqueues: Cell<usize>,
    pub(in crate::kernels::cuda::stream_forward) recorded_conv: Cell<usize>,
}

impl<F> Kernels<F> {
    pub(super) fn resolve_selected(
        enabled: bool,
        output: bool,
        layer0_mlp: bool,
        mut get: impl FnMut(&str) -> Result<F>,
    ) -> Result<Option<Self>> {
        if !enabled {
            return Ok(None);
        }
        Ok(Some(Self {
            projection: get(PROJECTION)?,
            verify_mlp_add: None,
            verify_mlp_enqueues: Default::default(),
            verify_shared_swiglu: None,
            verify_shared_swiglu_enqueues: Cell::new(0),
            verify_shared_down: None,
            verify_shared_down_enqueues: Cell::new(0),
            verify_shared_fp8: None,
            verify_shared_fp8_enqueues: Cell::new(0),
            verify_shared_split: None,
            verify_shared_split_enqueues: Cell::new(0),
            verify_shared_fp8_add: None,
            verify_shared_fp8_add_enqueues: Cell::new(0),
            conv: get(CONV)?,
            output: output.then(|| get(OUTPUT)).transpose()?,
            output_enqueues: Cell::new(0),
            attention: false,
            attention_enqueues: Default::default(),
            layer0_mlp: layer0_mlp
                .then(|| -> Result<_> {
                    Ok([
                        get(crate::kernels::canonical_nvfp4_rows::SWIGLU)?,
                        get(crate::kernels::canonical_nvfp4_rows::DOWN)?,
                    ])
                })
                .transpose()?,
            layer0_enqueues: [Cell::new(0), Cell::new(0)],
            qkv: Cell::new(0),
            z: Cell::new(0),
            conv_enqueues: Cell::new(0),
            recorded_conv: Cell::new(0),
        }))
    }
    fn resolve_verify_shared_swiglu(
        &mut self,
        enabled: bool,
        mut get: impl FnMut(&str) -> Result<F>,
    ) -> Result<()> {
        if !enabled {
            return Ok(());
        }
        ensure!(
            self.output.is_some() && self.layer0_mlp.is_some() && self.verify_mlp_add.is_some(),
            "verify shared SwiGLU requires coherent verify MLP handles"
        );
        let symbols = crate::kernels::canonical_nvfp4_rows::SHARED_SWIGLU;
        self.verify_shared_swiglu = Some([
            get(symbols[0])?,
            get(symbols[1])?,
            get(symbols[2])?,
            get(symbols[3])?,
            get(symbols[4])?,
        ]);
        Ok(())
    }
}

fn validate_policy(
    a16: bool,
    fused: bool,
    ordinary_conv: &str,
    legacy: bool,
    rounded: bool,
) -> Result<()> {
    ensure!(
        a16 && fused,
        "{}=on requires ordinary A16 FP8 and fused GDN input arithmetic",
        policy::GDN_INPUT_ENV
    );
    ensure!(
        matches!(
            ordinary_conv,
            "fp8_a16_gdn_conv_decode_ninfer_silu"
                | "fp8_a16_gdn_conv_decode_ninfer_silu_loads_first"
        ),
        "{}=on requires ordinary NInfer SiLU convolution",
        policy::GDN_INPUT_ENV
    );
    ensure!(
        legacy && rounded,
        "{}=on conflicts with ninfer-t16 projection or fp32-window convolution",
        policy::GDN_INPUT_ENV
    );
    Ok(())
}

pub(in crate::kernels::cuda::stream_forward) fn resolve<'m, 'ctx>(
    module: &'m Module<'ctx>,
) -> Result<Option<Kernels<Function<'m, 'ctx>>>> {
    let output = policy::gdn_output_enabled()?;
    let layer0_mlp = policy::layer0_mlp_enabled()?;
    let verify_mlp = policy::verify_mlp_enabled()?;
    let shared_swiglu = policy::verify_shared_swiglu_enabled()?;
    let shared_down = policy::verify_shared_down_enabled()?;
    let shared_fp8 = policy::verify_shared_fp8_enabled()?;
    let shared_split = policy::verify_shared::nvfp4_split()?.enabled;
    let shared_fp8_add = policy::verify_shared::fp8_add()?.enabled;
    let attention = policy::verify_attention_enabled()?;
    let selected = policy::gdn_input_enabled()? && !policy::enabled()?;
    if selected {
        validate_policy(
            crate::kernels::fp8_decode_schedule::current()?
                == crate::kernels::fp8_decode_schedule::Schedule::A16,
            super::super::gdn_fusion_schedule::current()?.is_ninfer(),
            crate::kernels::decode_load_schedule::Symbols::current()?.gdn_conv,
            crate::kernels::verify_gdn_projection::current()?
                == crate::kernels::verify_gdn_projection::Schedule::Legacy,
            crate::kernels::verify_gdn_conv_arithmetic::current()?
                == crate::kernels::verify_gdn_conv_arithmetic::Arithmetic::Rounded,
        )?;
    }
    if selected && output {
        validate_output_policy(super::super::fp8_residual_schedule::current()?.is_fused())?;
    }
    if selected && (layer0_mlp || verify_mlp) {
        ensure!(
            crate::kernels::nvfp4_swiglu_schedule::current()?
                == crate::kernels::nvfp4_swiglu_schedule::Schedule::A16
                && crate::kernels::decode_load_schedule::Symbols::current()?.nvfp4_swiglu
                    == crate::kernels::canonical_nvfp4_rows::SWIGLU_CONTROL
                && crate::kernels::nvfp4_down_decode_schedule::current()?.kernel()
                    == Some(crate::kernels::canonical_nvfp4_rows::DOWN_CONTROL),
            "{}=on requires ordinary loads-first NInfer SwiGLU and A16 down/add",
            policy::GDN_LAYER0_MLP_ENV
        );
    }
    let mut kernels =
        Kernels::resolve_selected(selected, output, layer0_mlp || verify_mlp, |symbol| {
            module.function(symbol)
        })?;
    if let Some(k) = kernels.as_mut().filter(|_| verify_mlp) {
        ensure!(
            super::super::fp8_a16::add_decode()? == super::super::fp8_a16::AddDecode::Static
                && crate::kernels::decode_load_schedule::Symbols::current()?.add_k17408
                    == "fp8_a16_linear_add_decode_k17408",
            "{}=on requires ordinary static FP8 K17408 add arithmetic",
            policy::GDN_VERIFY_MLP_ENV
        );
        k.verify_mlp_add = Some(module.function("fp8_a16_add_token_rows_k17408")?);
        k.resolve_verify_shared_swiglu(shared_swiglu, |symbol| module.function(symbol))?;
        k.resolve_verify_shared_children(shared_down, shared_fp8, |symbol| {
            module.function(symbol)
        })?;
        k.resolve_verify_shared_wide(shared_split, shared_fp8_add, |symbol| {
            module.function(symbol)
        })?;
    }
    if let Some(k) = kernels.as_mut().filter(|_| attention) {
        ensure!(
            crate::kernels::attention_profile::current()?
                == crate::kernels::attention_profile::Profile::SplitDecode,
            "{}=on requires split-decode attention",
            policy::GDN_VERIFY_ATTENTION_ENV
        );
        if crate::kernels::kv_dtype::current()? == crate::kernels::kv_dtype::KvDtype::Fp8 {
            ensure!(
                crate::kernels::kv_dtype::direct_requested()?
                    && crate::kernels::kv_dtype::grouped::from_env()?
                        == crate::kernels::kv_dtype::grouped::Mode::On,
                "{}=on with FP8 KV requires direct grouped ordinary FP8 decode",
                policy::GDN_VERIFY_ATTENTION_ENV
            );
        }
        k.attention = true;
    }
    Ok(kernels)
}

fn validate_output_policy(fused: bool) -> Result<()> {
    ensure!(
        fused,
        "{}=on requires the ordinary fused FP8 residual schedule",
        policy::GDN_OUTPUT_ENV
    );
    // The existing fp8_a16 planner extends gated input/residual/post.sum lifetimes
    // at the projection step under this same fused policy. Dynamic/static ordinary
    // decode entries share arithmetic; this discriminator uses the static K6144 lift.
    Ok(())
}

pub(in crate::kernels::cuda::stream_forward) fn report<F>(
    k: Option<&Kernels<F>>,
    full: bool,
) -> Result<serde_json::Value> {
    let requested = policy::gdn_input_enabled()?;
    let mut value = serde_json::json!({
        "env": policy::GDN_INPUT_ENV,
        "requested": requested,
        "handles_resolved": k.is_some(),
        "full_canonical_precedence": full,
        "kernels": [PROJECTION, CONV],
        "qkv_enqueues": k.map_or(0, |k| k.qkv.get()),
        "z_enqueues": k.map_or(0, |k| k.z.get()),
        "conv_enqueues": k.map_or(0, |k| k.conv_enqueues.get()),
        "recorded_conv_enqueues": k.map_or(0, |k| k.recorded_conv.get()),
        "output": {
            "env": policy::GDN_OUTPUT_ENV,
            "requested": policy::gdn_output_enabled()?,
            "kernel": OUTPUT,
            "handle_resolved": k.is_some_and(|k| k.output.is_some()),
            "enqueues": k.map_or(0, |k| k.output_enqueues.get()),
        },
        "counts_are": "successful host kernel enqueues, including capture, excluding graph replays",
        "layer0_mlp": {
            "env": policy::GDN_LAYER0_MLP_ENV,
            "requested": policy::layer0_mlp_enabled()?,
            "handles_resolved": k.is_some_and(|k| k.layer0_mlp.is_some()),
            "kernels": [crate::kernels::canonical_nvfp4_rows::SWIGLU,
                crate::kernels::canonical_nvfp4_rows::DOWN],
            "swiglu_enqueues": k.map_or(0, |k| k.layer0_enqueues[0].get()),
            "down_add_enqueues": k.map_or(0, |k| k.layer0_enqueues[1].get()),
        },
        "scope": "actual target verify rows 2..5; GDN QKV/Z and serial ordinary convolution only",
        "verify_mlp": {
            "env": policy::GDN_VERIFY_MLP_ENV,
            "requested": policy::verify_mlp_enabled()?,
            "handles_resolved": k.is_some_and(|k| k.verify_mlp_add.is_some()),
            "precedence": "full canonical, verify MLP, layer0-only MLP, default",
            "nvfp4_swiglu_enqueues": k.map_or(0, |k| k.verify_mlp_enqueues[0].get()),
            "nvfp4_down_add_enqueues": k.map_or(0, |k| k.verify_mlp_enqueues[1].get()),
            "fp8_gate_enqueues": k.map_or(0, |k| k.verify_mlp_enqueues[2].get()),
            "fp8_up_enqueues": k.map_or(0, |k| k.verify_mlp_enqueues[3].get()),
            "fp8_silu_enqueues": k.map_or(0, |k| k.verify_mlp_enqueues[4].get()),
            "fp8_down_add_enqueues": k.map_or(0, |k| k.verify_mlp_enqueues[5].get()),
            "shared_swiglu": super::verify_shared::child_report(
                policy::VERIFY_SHARED_SWIGLU_ENV,
                policy::verify_shared::swiglu()?,
                k.is_some_and(|k| k.verify_shared_swiglu.is_some()),
                &crate::kernels::canonical_nvfp4_rows::SHARED_SWIGLU,
                k.map_or(0, |k| k.verify_shared_swiglu_enqueues.get()),
            ),
            "shared_down": super::verify_shared::child_report(
                policy::VERIFY_SHARED_DOWN_ENV,
                policy::verify_shared::down()?,
                k.is_some_and(|k| k.verify_shared_down.is_some()),
                &crate::kernels::canonical_nvfp4_rows::SHARED_DOWN,
                k.map_or(0, |k| k.verify_shared_down_enqueues.get()),
            ),
            "shared_nvfp4_split": super::verify_shared::child_report(
                policy::VERIFY_SHARED_NVFP4_SPLIT_ENV,
                policy::verify_shared::nvfp4_split()?,
                k.is_some_and(|k| k.verify_shared_split.is_some()),
                &crate::kernels::canonical_nvfp4_rows::SHARED_SPLIT,
                k.map_or(0, |k| k.verify_shared_split_enqueues.get()),
            ),
        },
        "shared_fp8_add": super::verify_shared::child_report(
            policy::VERIFY_SHARED_FP8_ADD_ENV,
            policy::verify_shared::fp8_add()?,
            k.is_some_and(|k| k.verify_shared_fp8_add.is_some()),
            &crate::kernels::canonical_fp8_add_rows::SHARED,
            k.map_or(0, |k| k.verify_shared_fp8_add_enqueues.get()),
        ),
        "shared_fp8": super::verify_shared::child_report(
            policy::VERIFY_SHARED_FP8_ENV,
            policy::verify_shared::fp8()?,
            k.is_some_and(|k| k.verify_shared_fp8.is_some()),
            &super::verify_shared::FP8_KERNELS,
            k.map_or(0, |k| k.verify_shared_fp8_enqueues.get()),
        ),
        "status": "unqualified ordinary-verify policy",
        "verify_attention": {
            "env": policy::GDN_VERIFY_ATTENTION_ENV,
            "requested": policy::verify_attention_enabled()?,
            "handles_resolved": k.is_some_and(|k| k.attention),
            "q_with_gate_enqueues": k.map_or(0, |k| k.attention_enqueues[0].get()),
            "k_enqueues": k.map_or(0, |k| k.attention_enqueues[1].get()),
            "v_enqueues": k.map_or(0, |k| k.attention_enqueues[2].get()),
            "output_add_enqueues": k.map_or(0, |k| k.attention_enqueues[3].get()),
            "split_reduce_enqueues": k.map_or(0, |k| k.attention_enqueues[4].get()),
            "counts_are": "successful host enqueues including capture, excluding graph replays; split count requires partial and reduce success",
        },
    });
    // The fast binary default carries no marker, so score dispatch keeps its
    // unmarked branch; any explicit policy key adds the diagnostic marker.
    if let Some(marker) = policy::ordinary_verify_policy_report()? {
        value["ordinary_verify_policy"] = marker;
    }
    Ok(value)
}

pub(in crate::kernels::cuda::stream_forward) fn projection_launch(
    w: &ProjectionWeights,
    input: u64,
    s: &ProjectionSlots,
    rows: usize,
) -> Result<([u32; 3], Args)> {
    ensure!(
        matches!(w.arithmetic, Arithmetic::Fp8),
        "GDN canonical input projection must be FP8"
    );
    Ok((
        [to_u32(w.channels.div_ceil(16))?, to_u32(rows)?, 1],
        Args::new()
            .ptrs(&[input, w.weight, w.scale, s.values, s.raw])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .u32(to_u32(rows)?),
    ))
}

pub(super) fn conv_launch(
    pointers: [u64; 6],
    rows: usize,
    channels: usize,
) -> Result<([u32; 3], Args)> {
    Ok((
        [to_u32(channels.div_ceil(64))?, 1, 1],
        Args::new()
            .ptrs(&pointers)
            .ptrs(&[0, 0])
            .u32(to_u32(rows)?)
            .u32(to_u32(channels)?),
    ))
}

fn input_applies(enabled: bool, full: bool, verify: bool, rows: usize) -> bool {
    !full && policy::applies(enabled, verify, rows)
}

pub(in crate::kernels::cuda::stream_forward) fn output_launch(
    w: &ProjectionWeights,
    input: u64,
    [residual, output]: [u64; 2],
    rows: usize,
) -> Result<([u32; 3], Args)> {
    ensure!(
        matches!(w.arithmetic, Arithmetic::Fp8)
            && w.width == 6144
            && w.channels > 0
            && w.channels.is_multiple_of(16)
            && (2..=5).contains(&rows),
        "GDN canonical output requires FP8 K6144, whole channel CTAs and verify rows2..5"
    );
    Ok((
        [to_u32(w.channels / 16)?, to_u32(rows)?, 1],
        Args::new()
            .ptrs(&[input, w.weight, w.scale, residual, output])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .u32(to_u32(rows)?),
    ))
}

impl Enqueue<'_, '_, '_, '_> {
    pub(in crate::kernels::cuda::stream_forward) fn verify_attention(&self, rows: usize) -> bool {
        input_applies(
            self.kernels.gdn_input.as_ref().is_some_and(|k| k.attention),
            self.canonical,
            self.verify,
            rows,
        )
    }

    /// Called only at the GDN output site, never by generic FP8 add dispatch.
    pub(in crate::kernels::cuda::stream_forward) fn gdn_output_add(
        &self,
        w: &ProjectionWeights,
        input: u64,
        output: [u64; 2],
        rows: usize,
    ) -> Result<bool> {
        let k = self.kernels.gdn_input.as_ref();
        if !input_applies(
            k.is_some_and(|k| k.output.is_some()),
            self.canonical,
            self.verify,
            rows,
        ) {
            return Ok(false);
        }
        let k = k.context("GDN output kernels missing")?;
        let (grid, args) = output_launch(w, input, output, rows)?;
        self.ordinary_fp8_add(0, rows, grid, args)?;
        k.output_enqueues.set(k.output_enqueues.get() + 1);
        Ok(true)
    }

    pub(in crate::kernels::cuda::stream_forward) fn canonical_gdn_input(
        &self,
        rows: usize,
    ) -> bool {
        self.canonical
            || input_applies(
                self.kernels.gdn_input.is_some(),
                self.canonical,
                self.verify,
                rows,
            )
    }

    pub(in crate::kernels::cuda::stream_forward) fn gdn_input_projections(
        &self,
        w: &GdnWeights,
        g: &GdnSlots,
        rows: usize,
    ) -> Result<bool> {
        if !input_applies(
            self.kernels.gdn_input.is_some(),
            self.canonical,
            self.verify,
            rows,
        ) {
            return Ok(false);
        }
        let k = self
            .kernels
            .gdn_input
            .as_ref()
            .context("GDN input kernels missing")?;
        for (w, slots, count) in [(&w.qkv, &g.qkv, &k.qkv), (&w.z, &g.z, &k.z)] {
            let (grid, args) = projection_launch(w, g.norm.out, slots, rows)?;
            self.ordinary_fp8_projection(w.channels, rows, grid, args)?;
            count.set(count.get() + 1);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_shared_swiglu_resolves_only_its_five_symbols_when_enabled() {
        let mut k = Kernels::resolve_selected(true, true, true, |symbol| Ok(symbol.to_owned()))
            .unwrap()
            .unwrap();
        k.verify_mlp_add = Some("fp8_a16_add_token_rows_k17408".to_owned());
        let mut symbols = Vec::new();
        k.resolve_verify_shared_swiglu(false, |symbol| {
            symbols.push(symbol.to_owned());
            Ok(symbol.to_owned())
        })
        .unwrap();
        assert!(symbols.is_empty());
        assert!(k.verify_shared_swiglu.is_none());
        k.resolve_verify_shared_swiglu(true, |symbol| {
            symbols.push(symbol.to_owned());
            Ok(symbol.to_owned())
        })
        .unwrap();
        let expected = crate::kernels::canonical_nvfp4_rows::SHARED_SWIGLU;
        assert_eq!(symbols, expected);
        assert_eq!(
            k.verify_shared_swiglu.as_ref().unwrap(),
            &expected.map(str::to_owned)
        );
        assert_eq!(
            k.layer0_mlp.as_ref().unwrap()[1],
            crate::kernels::canonical_nvfp4_rows::DOWN
        );
        assert_eq!(k.projection, PROJECTION);
        assert_eq!(k.verify_shared_swiglu_enqueues.get(), 0);
    }

    #[test]
    fn verify_shared_swiglu_rejects_missing_coherent_handles_and_missing_symbols() {
        for missing in 0..3 {
            let mut k = Kernels::resolve_selected(true, true, true, |_| Ok(()))
                .unwrap()
                .unwrap();
            k.verify_mlp_add = Some(());
            match missing {
                0 => k.output = None,
                1 => k.layer0_mlp = None,
                _ => k.verify_mlp_add = None,
            }
            let mut calls = 0;
            assert!(
                k.resolve_verify_shared_swiglu(true, |_| {
                    calls += 1;
                    Ok(())
                })
                .is_err()
            );
            assert_eq!(calls, 0);
            assert!(k.verify_shared_swiglu.is_none());
        }
        for missing in crate::kernels::canonical_nvfp4_rows::SHARED_SWIGLU {
            let mut k = Kernels::resolve_selected(true, true, true, |_| Ok(()))
                .unwrap()
                .unwrap();
            k.verify_mlp_add = Some(());
            assert!(
                k.resolve_verify_shared_swiglu(true, |symbol| {
                    ensure!(symbol != missing, "missing entry");
                    Ok(())
                })
                .is_err()
            );
            assert!(k.verify_shared_swiglu.is_none());
            assert_eq!(k.verify_shared_swiglu_enqueues.get(), 0);
        }
    }

    #[test]
    fn verify_shared_swiglu_report_keeps_resolution_and_application_separate() {
        let mut k = Kernels::resolve_selected(true, true, true, |_| Ok(()))
            .unwrap()
            .unwrap();
        k.verify_mlp_add = Some(());
        let unresolved = report(Some(&k), false).unwrap();
        assert_eq!(
            unresolved["verify_mlp"]["shared_swiglu"]["handles_resolved"],
            false
        );
        assert_eq!(unresolved["verify_mlp"]["shared_swiglu"]["enqueues"], 0);
        k.resolve_verify_shared_swiglu(true, |_| Ok(())).unwrap();
        let resolved = report(Some(&k), false).unwrap();
        assert_eq!(
            resolved["verify_mlp"]["shared_swiglu"]["handles_resolved"],
            true
        );
        assert_eq!(resolved["verify_mlp"]["shared_swiglu"]["enqueues"], 0);
        assert_eq!(
            resolved["verify_mlp"]["shared_swiglu"]["kernels"],
            serde_json::json!(crate::kernels::canonical_nvfp4_rows::SHARED_SWIGLU)
        );
        k.verify_shared_swiglu_enqueues.set(3);
        let applied = report(Some(&k), false).unwrap();
        assert_eq!(applied["verify_mlp"]["shared_swiglu"]["enqueues"], 3);
        assert_eq!(applied["verify_mlp"]["nvfp4_down_add_enqueues"], 0);
        assert_eq!(applied["verify_mlp"]["fp8_gate_enqueues"], 0);
        assert_eq!(applied["layer0_mlp"]["swiglu_enqueues"], 0);
        assert_eq!(applied["verify_attention"]["q_with_gate_enqueues"], 0);
        let full = report::<()>(None, true).unwrap();
        assert_eq!(
            full["verify_mlp"]["shared_swiglu"]["handles_resolved"],
            false
        );
        assert_eq!(full["verify_mlp"]["shared_swiglu"]["enqueues"], 0);
    }

    #[test]
    fn actual_input_dispatch_excludes_nonverify_off_and_full_canonical() {
        for enabled in [false, true] {
            for full in [false, true] {
                for verify in [false, true] {
                    for rows in 0..=2048 {
                        assert_eq!(
                            input_applies(enabled, full, verify, rows),
                            enabled && !full && verify && (2..=5).contains(&rows)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn attention_counts_are_independent_success_receipts_not_request() {
        let mut k = Kernels::resolve_selected(true, true, false, |_| Ok(()))
            .unwrap()
            .unwrap();
        assert!(!k.attention);
        k.attention = true;
        let before = report(Some(&k), false).unwrap();
        assert_eq!(before["verify_attention"]["q_with_gate_enqueues"], 0);
        for (index, counter) in k.attention_enqueues.iter().enumerate() {
            counter.set(index + 1);
        }
        let value = report(Some(&k), false).unwrap();
        for (index, field) in [
            "q_with_gate_enqueues",
            "k_enqueues",
            "v_enqueues",
            "output_add_enqueues",
            "split_reduce_enqueues",
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                value["verify_attention"][field],
                serde_json::json!(index + 1)
            );
        }
        assert_eq!(value["output"]["enqueues"], 0);
        assert_eq!(value["qkv_enqueues"], 0);
        assert_eq!(
            report::<()>(None, true).unwrap()["verify_attention"]["handles_resolved"],
            false
        );
        for enabled in [false, true] {
            for full in [false, true] {
                for verify in [false, true] {
                    for rows in 0..=8 {
                        assert_eq!(
                            input_applies(enabled, full, verify, rows),
                            enabled && !full && verify && (2..=5).contains(&rows)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn resolves_only_the_two_input_handles_and_none_when_off() {
        let mut symbols = Vec::new();
        let mut get = |name: &str| {
            symbols.push(name.to_owned());
            Ok(())
        };
        assert!(
            Kernels::resolve_selected(false, false, false, &mut get)
                .unwrap()
                .is_none()
        );
        assert!(
            Kernels::resolve_selected(true, false, false, &mut get)
                .unwrap()
                .is_some()
        );
        assert_eq!(symbols, [PROJECTION, CONV]);
    }

    #[test]
    fn ordinary_input_contract_rejects_conflicting_policies_only() {
        for symbol in [
            "fp8_a16_gdn_conv_decode_ninfer_silu",
            "fp8_a16_gdn_conv_decode_ninfer_silu_loads_first",
        ] {
            assert!(validate_policy(true, true, symbol, true, true).is_ok());
        }
        for (a16, fused, symbol, legacy, rounded) in [
            (
                false,
                true,
                "fp8_a16_gdn_conv_decode_ninfer_silu",
                true,
                true,
            ),
            (
                true,
                false,
                "fp8_a16_gdn_conv_decode_ninfer_silu",
                true,
                true,
            ),
            (true, true, "fp8_a16_gdn_conv_decode", true, true),
            (
                true,
                true,
                "fp8_a16_gdn_conv_decode_ninfer_silu",
                false,
                true,
            ),
            (
                true,
                true,
                "fp8_a16_gdn_conv_decode_ninfer_silu",
                true,
                false,
            ),
        ] {
            assert!(validate_policy(a16, fused, symbol, legacy, rounded).is_err());
        }
    }

    #[test]
    fn coherent_projection_and_record_conv_use_actual_raw_and_disjoint_publication() {
        let slots = ProjectionSlots {
            codes: 1,
            scales: 2,
            effective: 0,
            values: 0x5000,
            raw: 0x6000,
        };
        for rows in 2..=5 {
            for channels in [10240, 6144] {
                let w = ProjectionWeights {
                    weight: 0x2000,
                    scale: 0x3000,
                    width: 5120,
                    channels,
                    arithmetic: Arithmetic::Fp8,
                };
                let (grid, args) = projection_launch(&w, 0x1000, &slots, rows).unwrap();
                assert_eq!(
                    grid,
                    [
                        u32::try_from(channels / 16).unwrap(),
                        u32::try_from(rows).unwrap(),
                        1
                    ]
                );
                assert_eq!(
                    args.words(),
                    [
                        0x1000,
                        0x2000,
                        0x3000,
                        0x5000,
                        0x6000,
                        u64::try_from(channels).unwrap(),
                        5120,
                        u64::try_from(rows).unwrap()
                    ]
                );
            }
            // raw, taps, persistent history, saved prehistory, rounded QKV record, output.
            // Both v2 records and the unrecorded arena use this exact canonical ABI.
            for publication in [[0x9000, 0xa000], [0xb000, slots.values]] {
                let pointers = [
                    slots.raw,
                    0x7000,
                    0x8000,
                    publication[0],
                    publication[1],
                    0xc000,
                ];
                let (grid, args) = conv_launch(pointers, rows, 10240).unwrap();
                assert_eq!(grid, [160, 1, 1]);
                assert_eq!(&args.words()[..6], &pointers);
                assert_eq!(
                    &args.words()[6..],
                    &[0, 0, u64::try_from(rows).unwrap(), 10240]
                );
            }
        }
    }

    #[test]
    fn report_counts_application_not_request_and_keeps_full_canonical_separate() {
        let k = Kernels::resolve_selected(true, false, false, |_| Ok(()))
            .unwrap()
            .unwrap();
        k.qkv.set(2);
        k.z.set(2);
        k.conv_enqueues.set(1);
        k.recorded_conv.set(1);
        let value = report(Some(&k), false).unwrap();
        assert_eq!(value["qkv_enqueues"], 2);
        match policy::ordinary_verify_policy_report().unwrap() {
            Some(marker) => {
                assert_eq!(value["ordinary_verify_policy"], marker);
                assert_eq!(marker["effective"]["input"], value["requested"]);
            }
            None => {
                assert!(value.get("ordinary_verify_policy").is_none());
                assert_eq!(value["requested"], false);
            }
        }
        assert_eq!(value["z_enqueues"], 2);
        assert_eq!(value["conv_enqueues"], 1);
        assert_eq!(value["recorded_conv_enqueues"], 1);
        let full = report::<()>(None, true).unwrap();
        assert_eq!(full["handles_resolved"], false);
        assert_eq!(full["full_canonical_precedence"], true);
        assert_eq!(full["qkv_enqueues"], 0);
    }

    #[test]
    fn output_resolves_only_its_handle_and_reports_actual_application() {
        let mut symbols = Vec::new();
        let k = Kernels::resolve_selected(true, true, false, |symbol| {
            symbols.push(symbol.to_owned());
            Ok(())
        })
        .unwrap()
        .unwrap();
        assert_eq!(symbols, [PROJECTION, CONV, OUTPUT]);
        assert_eq!(report(Some(&k), false).unwrap()["output"]["enqueues"], 0);
        k.output_enqueues.set(3);
        let value = report(Some(&k), false).unwrap();
        assert_eq!(value["output"]["handle_resolved"], true);
        assert_eq!(value["output"]["enqueues"], 3);
        assert_eq!(report::<()>(None, true).unwrap()["output"]["enqueues"], 0);
        assert!(validate_output_policy(true).is_ok());
        assert!(validate_output_policy(false).is_err());
        for enabled in [false, true] {
            for full in [false, true] {
                for verify in [false, true] {
                    for rows in 0..=8 {
                        assert_eq!(
                            input_applies(enabled, full, verify, rows),
                            enabled && !full && verify && (2..=5).contains(&rows)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn output_abi_is_fused_residual_not_rounded_projection_or_raw_scratch() {
        let mut w = ProjectionWeights {
            weight: 0x2000,
            scale: 0x3000,
            width: 6144,
            channels: 5120,
            arithmetic: Arithmetic::Fp8,
        };
        for rows in 2..=5 {
            let (grid, args) = output_launch(&w, 0x1000, [0x4000, 0x5000], rows).unwrap();
            assert_eq!(grid, [320, u32::try_from(rows).unwrap(), 1]);
            assert_eq!(
                args.words(),
                [
                    0x1000,
                    0x2000,
                    0x3000,
                    0x4000,
                    0x5000,
                    5120,
                    6144,
                    u64::try_from(rows).unwrap(),
                ]
            );
        }
        for rows in [0, 1, 6] {
            assert!(output_launch(&w, 0x1000, [0x4000, 0x5000], rows).is_err());
        }
        for channels in [0, 5121] {
            w.channels = channels;
            assert!(output_launch(&w, 0x1000, [0x4000, 0x5000], 2).is_err());
        }
        w.channels = 5120;
        w.width = 17408;
        assert!(output_launch(&w, 0x1000, [0x4000, 0x5000], 2).is_err());
    }

    #[test]
    fn layer0_handles_are_independent_of_output_and_count_actual_enqueues() {
        let mut symbols = Vec::new();
        let k = Kernels::resolve_selected(true, false, true, |symbol| {
            symbols.push(symbol.to_owned());
            Ok(())
        })
        .unwrap()
        .unwrap();
        assert_eq!(
            symbols,
            [
                PROJECTION,
                CONV,
                crate::kernels::canonical_nvfp4_rows::SWIGLU,
                crate::kernels::canonical_nvfp4_rows::DOWN
            ]
        );
        let before = report(Some(&k), false).unwrap();
        assert_eq!(before["layer0_mlp"]["swiglu_enqueues"], 0);
        assert_eq!(before["output"]["handle_resolved"], false);
        k.layer0_enqueues[0].set(1);
        k.layer0_enqueues[1].set(1);
        let after = report(Some(&k), false).unwrap();
        assert_eq!(after["layer0_mlp"]["swiglu_enqueues"], 1);
        assert_eq!(after["layer0_mlp"]["down_add_enqueues"], 1);
    }

    #[test]
    fn verify_mlp_counters_are_separate_from_layer0_and_output() {
        let mut k = Kernels::resolve_selected(true, true, true, |_| Ok(()))
            .unwrap()
            .unwrap();
        assert!(k.verify_mlp_add.is_none());
        k.verify_mlp_add = Some(());
        for (index, counter) in k.verify_mlp_enqueues.iter().enumerate() {
            counter.set(index + 1);
        }
        let value = report(Some(&k), false).unwrap();
        for (index, field) in [
            "nvfp4_swiglu_enqueues",
            "nvfp4_down_add_enqueues",
            "fp8_gate_enqueues",
            "fp8_up_enqueues",
            "fp8_silu_enqueues",
            "fp8_down_add_enqueues",
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(value["verify_mlp"][field], serde_json::json!(index + 1));
        }
        assert_eq!(value["layer0_mlp"]["swiglu_enqueues"], 0);
        assert_eq!(value["output"]["enqueues"], 0);
        assert_eq!(
            report::<()>(None, true).unwrap()["verify_mlp"]["handles_resolved"],
            false
        );
    }
}
