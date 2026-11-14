//! Exact shared-weight children under the ordinary verify policy: handle
//! resolution, the FP8 projection choice and their additive report fields.
use super::super::ops::{Args, Enqueue};
use super::gdn_input::Kernels;
use crate::kernels::canonical_target::verify_shared::{Selection, fp8_build, wide_rows};
use anyhow::{Context as _, Result, ensure};

/// Index 0 is uncapped, index 1 the `.maxnreg 80` build (`Fp8Build` discriminants).
pub(super) const FP8_KERNELS: [&str; 2] = [
    crate::kernels::canonical_fp8_rows::SHARED_KERNEL,
    crate::kernels::canonical_fp8_rows::SHARED_KERNEL_R80,
];

impl<F> Kernels<F> {
    /// A selected child without its handles is a startup error, never a fallback.
    pub(super) fn resolve_verify_shared_children(
        &mut self,
        down: bool,
        fp8: bool,
        mut get: impl FnMut(&str) -> Result<F>,
    ) -> Result<()> {
        if !(down || fp8) {
            return Ok(());
        }
        ensure!(
            self.output.is_some() && self.layer0_mlp.is_some() && self.verify_mlp_add.is_some(),
            "verify shared down/FP8 require coherent verify MLP handles"
        );
        if down {
            let symbols = crate::kernels::canonical_nvfp4_rows::SHARED_DOWN;
            self.verify_shared_down = Some([
                get(symbols[0])?,
                get(symbols[1])?,
                get(symbols[2])?,
                get(symbols[3])?,
                get(symbols[4])?,
            ]);
        }
        if fp8 {
            self.verify_shared_fp8 = Some([get(FP8_KERNELS[0])?, get(FP8_KERNELS[1])?]);
        }
        Ok(())
    }

    /// Default-off NVFP4 split and shared FP8 add. The split replaces a selected
    /// shared SwiGLU/down, so it needs at least one of them already resolved.
    pub(super) fn resolve_verify_shared_wide(
        &mut self,
        split: bool,
        fp8_add: bool,
        mut get: impl FnMut(&str) -> Result<F>,
    ) -> Result<()> {
        if !(split || fp8_add) {
            return Ok(());
        }
        ensure!(
            self.output.is_some() && self.layer0_mlp.is_some() && self.verify_mlp_add.is_some(),
            "verify shared split/FP8 add require coherent verify MLP handles"
        );
        ensure!(
            !split || self.verify_shared_swiglu.is_some() || self.verify_shared_down.is_some(),
            "verify NVFP4 split requires shared SwiGLU or shared down"
        );
        if split {
            let symbols = crate::kernels::canonical_nvfp4_rows::SHARED_SPLIT;
            self.verify_shared_split = Some([get(symbols[0])?, get(symbols[1])?]);
        }
        if fp8_add {
            let symbols = crate::kernels::canonical_fp8_add_rows::SHARED;
            self.verify_shared_fp8_add = Some([get(symbols[0])?, get(symbols[1])?]);
        }
        Ok(())
    }
}

/// Index 0 is the K6144 add (GDN and attention output), 1 the K17408 FP8 down.
fn shared_fp8_add(enabled: bool, index: usize, rows: usize) -> Option<usize> {
    (enabled && index < 2 && wide_rows(rows)).then_some(index)
}

/// The ordinary token-row grid `[ceil(N/16), rows, 1]` collapses to one token CTA
/// row when the shared build applies; the eight-word ABI is identical.
fn shared_fp8_build(enabled: bool, channels: usize, rows: usize) -> Option<usize> {
    fp8_build(channels, rows)
        .filter(|_| enabled)
        .map(|build| build as usize)
}

impl Enqueue<'_, '_, '_, '_> {
    /// Every ordinary-verify FP8 projection call site (GDN QKV/Z, attention Q/K/V,
    /// FP8-MLP gate/up) launches through here.
    pub(in crate::kernels::cuda::stream_forward) fn ordinary_fp8_projection(
        &self,
        channels: usize,
        rows: usize,
        grid: [u32; 3],
        args: Args,
    ) -> Result<()> {
        let k = self
            .kernels
            .gdn_input
            .as_ref()
            .context("ordinary verify projection kernels missing")?;
        let shared = shared_fp8_build(k.verify_shared_fp8.is_some(), channels, rows);
        match shared.zip(k.verify_shared_fp8.as_ref()) {
            Some((build, handles)) => {
                self.launch(&handles[build], [grid[0], 1, 1], [256, 1, 1], args)?;
                let count = &k.verify_shared_fp8_enqueues;
                count.set(count.get() + 1);
            }
            None => self.launch(&k.projection, grid, [256, 1, 1], args)?,
        }
        Ok(())
    }
}

impl Enqueue<'_, '_, '_, '_> {
    /// Every ordinary-verify FP8 fused residual add launches through here.
    pub(in crate::kernels::cuda::stream_forward) fn ordinary_fp8_add(
        &self,
        index: usize,
        rows: usize,
        grid: [u32; 3],
        args: Args,
    ) -> Result<()> {
        let k = self
            .kernels
            .gdn_input
            .as_ref()
            .context("ordinary verify add kernels missing")?;
        let shared = shared_fp8_add(k.verify_shared_fp8_add.is_some(), index, rows);
        match shared.zip(k.verify_shared_fp8_add.as_ref()) {
            Some((build, handles)) => {
                self.launch(&handles[build], [grid[0], 1, 1], [256, 1, 1], args)?;
                let count = &k.verify_shared_fp8_add_enqueues;
                count.set(count.get() + 1);
            }
            None => {
                let function = match index {
                    0 => k.output.as_ref(),
                    _ => k.verify_mlp_add.as_ref(),
                };
                let function = function.context("ordinary verify add handle missing")?;
                self.launch(function, grid, [256, 1, 1], args)?;
            }
        }
        Ok(())
    }
}

/// Existing `env`/`requested`/`handles_resolved`/`kernels`/`enqueues` fields plus
/// the additive `selection` and `source`.
pub(super) fn child_report(
    env: &str,
    selection: Selection,
    handles_resolved: bool,
    kernels: &[&str],
    enqueues: usize,
) -> serde_json::Value {
    let mut value = selection.report();
    value["env"] = serde_json::json!(env);
    value["handles_resolved"] = serde_json::json!(handles_resolved);
    value["kernels"] = serde_json::json!(kernels);
    value["enqueues"] = serde_json::json!(enqueues);
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::canonical_nvfp4_rows::SHARED_DOWN;

    fn coherent() -> Kernels<String> {
        let mut k = Kernels::resolve_selected(true, true, true, |symbol| Ok(symbol.to_owned()))
            .unwrap()
            .unwrap();
        k.verify_mlp_add = Some("fp8_a16_add_token_rows_k17408".to_owned());
        k
    }

    impl Kernels<String> {
        fn resolve_verify_shared_swiglu_for_test(&mut self) {
            self.verify_shared_swiglu =
                Some(crate::kernels::canonical_nvfp4_rows::SHARED_SWIGLU.map(str::to_owned));
        }
    }

    #[test]
    fn children_resolve_only_their_own_symbols_when_selected() {
        for (down, fp8) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut k = coherent();
            let mut symbols = Vec::new();
            k.resolve_verify_shared_children(down, fp8, |symbol| {
                symbols.push(symbol.to_owned());
                Ok(symbol.to_owned())
            })
            .unwrap();
            let mut expected = Vec::new();
            if down {
                expected.extend(SHARED_DOWN.map(str::to_owned));
            }
            if fp8 {
                expected.extend(FP8_KERNELS.map(str::to_owned));
            }
            assert_eq!(symbols, expected);
            assert_eq!(k.verify_shared_down.is_some(), down);
            assert_eq!(k.verify_shared_fp8.is_some(), fp8);
            assert!(k.verify_shared_swiglu.is_none());
            assert_eq!(k.verify_shared_down_enqueues.get(), 0);
            assert_eq!(k.verify_shared_fp8_enqueues.get(), 0);
        }
    }

    #[test]
    fn children_reject_incoherent_handles_and_missing_symbols() {
        for missing in 0..3 {
            for (down, fp8) in [(true, false), (false, true)] {
                let mut k = coherent();
                match missing {
                    0 => k.output = None,
                    1 => k.layer0_mlp = None,
                    _ => k.verify_mlp_add = None,
                }
                let mut calls = 0;
                let result = k.resolve_verify_shared_children(down, fp8, |symbol| {
                    calls += 1;
                    Ok(symbol.to_owned())
                });
                assert!(result.is_err());
                assert_eq!(calls, 0);
                assert!(k.verify_shared_down.is_none() && k.verify_shared_fp8.is_none());
            }
        }
        for (down, fp8, symbols) in [
            (true, false, &SHARED_DOWN[..]),
            (false, true, &FP8_KERNELS[..]),
        ] {
            for &missing in symbols {
                let mut k = coherent();
                let result = k.resolve_verify_shared_children(down, fp8, |symbol| {
                    ensure!(symbol != missing, "missing entry");
                    Ok(symbol.to_owned())
                });
                assert!(result.is_err());
                assert!(k.verify_shared_down.is_none() && k.verify_shared_fp8.is_none());
            }
        }
    }

    #[test]
    fn shared_fp8_dispatch_takes_measured_widths_at_four_or_five_rows_only() {
        for enabled in [false, true] {
            for rows in 2..=5 {
                for channels in [1024, 6144, 10240, 12288, 17408] {
                    let expected = match (enabled && rows >= 4, channels) {
                        (true, 6144) => Some(1),
                        (true, 10240 | 17408) => Some(0),
                        _ => None,
                    };
                    assert_eq!(shared_fp8_build(enabled, channels, rows), expected);
                    if let Some(build) = expected {
                        assert_eq!(
                            FP8_KERNELS[build],
                            if channels == 6144 {
                                "fp8_a16_shared_tokens_r80"
                            } else {
                                "fp8_a16_shared_tokens"
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn shared_fp8_abi_keeps_the_token_row_words_with_one_grid_row() {
        use super::super::super::{
            program::ProjectionSlots,
            weights::{Arithmetic, ProjectionWeights},
        };
        let slots = ProjectionSlots {
            codes: 1,
            scales: 2,
            effective: 0,
            values: 5,
            raw: 6,
        };
        for channels in [6144, 10240, 17408] {
            let w = ProjectionWeights {
                weight: 3,
                scale: 4,
                width: 5120,
                channels,
                arithmetic: Arithmetic::Fp8,
            };
            for rows in 4..=5 {
                let (grid, args) =
                    super::super::gdn_input::projection_launch(&w, 10, &slots, rows).unwrap();
                assert_eq!(grid, [grid[0], u32::try_from(rows).unwrap(), 1]);
                assert!(shared_fp8_build(true, channels, rows).is_some());
                let shared = [grid[0], 1, 1];
                let expected_x = u32::try_from(channels / 16).unwrap();
                assert_eq!(shared, [expected_x, 1, 1]);
                assert_eq!(
                    shared,
                    crate::kernels::canonical_fp8_shared::geometry(channels, 5120, rows).unwrap()
                );
                assert_eq!(
                    args.words(),
                    [10, 3, 4, 5, 6, channels as u64, 5120, rows as u64]
                );
            }
        }
    }

    #[test]
    fn verify_report_counts_each_child_separately_and_keeps_the_marker() {
        let mut k = coherent();
        k.resolve_verify_shared_children(true, true, |symbol| Ok(symbol.to_owned()))
            .unwrap();
        k.verify_shared_down_enqueues.set(2);
        k.verify_shared_fp8_enqueues.set(5);
        let value = super::super::gdn_input::report(Some(&k), false).unwrap();
        let (down, fp8) = (&value["verify_mlp"]["shared_down"], &value["shared_fp8"]);
        assert_eq!(down["handles_resolved"], true);
        assert_eq!(down["enqueues"], 2);
        assert_eq!(down["kernels"], serde_json::json!(SHARED_DOWN));
        assert_eq!(fp8["handles_resolved"], true);
        assert_eq!(fp8["enqueues"], 5);
        assert_eq!(fp8["kernels"], serde_json::json!(FP8_KERNELS));
        assert_eq!(value["verify_mlp"]["shared_swiglu"]["enqueues"], 0);
        assert_eq!(value["verify_mlp"]["nvfp4_down_add_enqueues"], 0);
        assert_eq!(
            value.get("ordinary_verify_policy").cloned(),
            crate::kernels::canonical_target::ordinary_verify_policy_report().unwrap()
        );
        for child in [down, fp8, &value["verify_mlp"]["shared_swiglu"]] {
            for field in ["env", "requested", "selection", "source"] {
                assert!(child.get(field).is_some(), "{field}");
            }
        }
        for (child, kernels) in [
            (
                &value["verify_mlp"]["shared_nvfp4_split"],
                &crate::kernels::canonical_nvfp4_rows::SHARED_SPLIT,
            ),
            (
                &value["shared_fp8_add"],
                &crate::kernels::canonical_fp8_add_rows::SHARED,
            ),
        ] {
            assert_eq!(child["handles_resolved"], false);
            assert_eq!(child["enqueues"], 0);
            assert_eq!(child["kernels"], serde_json::json!(kernels));
            assert!(child.get("requested").is_some() && child.get("source").is_some());
        }
        let full = super::super::gdn_input::report::<String>(None, true).unwrap();
        assert_eq!(full["shared_fp8"]["handles_resolved"], false);
        assert_eq!(full["verify_mlp"]["shared_down"]["enqueues"], 0);
    }

    #[test]
    fn wide_children_resolve_their_symbols_and_require_a_shared_nvfp4_parent() {
        use crate::kernels::{canonical_fp8_add_rows::SHARED, canonical_nvfp4_rows::SHARED_SPLIT};
        for (split, add) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut k = coherent();
            k.resolve_verify_shared_swiglu_for_test();
            let mut symbols = Vec::new();
            k.resolve_verify_shared_wide(split, add, |symbol| {
                symbols.push(symbol.to_owned());
                Ok(symbol.to_owned())
            })
            .unwrap();
            let mut expected = Vec::new();
            if split {
                expected.extend(SHARED_SPLIT.map(str::to_owned));
            }
            if add {
                expected.extend(SHARED.map(str::to_owned));
            }
            assert_eq!(symbols, expected);
            assert_eq!(k.verify_shared_split.is_some(), split);
            assert_eq!(k.verify_shared_fp8_add.is_some(), add);
        }
        // No shared SwiGLU/down resolved: the split has nothing to replace.
        let mut k = coherent();
        assert!(
            k.resolve_verify_shared_wide(true, false, |s| Ok(s.to_owned()))
                .is_err()
        );
        assert!(k.verify_shared_split.is_none());
        let mut k = coherent();
        k.output = None;
        assert!(
            k.resolve_verify_shared_wide(false, true, |s| Ok(s.to_owned()))
                .is_err()
        );
        for missing in SHARED_SPLIT.into_iter().chain(SHARED) {
            let mut k = coherent();
            k.resolve_verify_shared_swiglu_for_test();
            let result = k.resolve_verify_shared_wide(true, true, |symbol| {
                ensure!(symbol != missing, "missing entry");
                Ok(symbol.to_owned())
            });
            assert!(result.is_err());
        }
    }

    #[test]
    fn shared_fp8_add_takes_both_static_widths_at_four_or_five_rows_only() {
        use crate::kernels::canonical_fp8_add_rows::SHARED;
        for enabled in [false, true] {
            for index in 0..2 {
                for rows in 1..=6 {
                    let expected = (enabled && (4..=5).contains(&rows)).then_some(index);
                    assert_eq!(shared_fp8_add(enabled, index, rows), expected);
                }
            }
        }
        assert_eq!(SHARED[0], "fp8_a16_add_shared_tokens_k6144");
        assert_eq!(SHARED[1], "fp8_a16_add_shared_tokens_k17408");
        assert_eq!(shared_fp8_add(true, 2, 5), None);
    }

    #[test]
    fn child_report_keeps_existing_fields_and_adds_selection() {
        use crate::kernels::canonical_target::verify_shared::Source;
        let value = child_report(
            "E",
            Selection {
                enabled: true,
                source: Source::BinaryDefault,
            },
            true,
            &FP8_KERNELS,
            7,
        );
        assert_eq!(
            value,
            serde_json::json!({"env": "E", "requested": true, "handles_resolved": true,
                "kernels": FP8_KERNELS, "enqueues": 7,
                "selection": "shared-tokens", "source": "binary-default"})
        );
    }
}
