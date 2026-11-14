//! Shared, driver-independent PTX preparation. No device or environment access.

use anyhow::Result;

/// Identifies the ordered launch-bound transformation, not the PTX build pipeline.
pub const TRANSFORM_VERSION: &str = "grouped-promptv2-promptv3-promptvio-promptsplit-verifyv2-fp8mainloop2-nvfp4ws2-nvfp4ws-swigluw16-downua-fp8bounds-prefillbounds-downfold-v1";

/// Apply exactly the loader's existing transformations, in its existing order.
///
/// This deliberately preserves each family's accepted directives and errors.
/// Interior NUL validation remains at the CString boundary after preparation.
pub fn prepare_ptx(raw: &str) -> Result<String> {
    prepare_ptx_with(raw, false)
}

/// [`prepare_ptx`] plus, when `fp8_prefill_bounds` (`MESH_SPECIALIZE_FP8_PREFILL_BOUNDS=on`, read
/// by the module loader), the default FP8 prefill TMA entries' opt-in launch bounds.
pub fn prepare_ptx_with(raw: &str, fp8_prefill_bounds: bool) -> Result<String> {
    prepare_ptx_bounded(raw, fp8_prefill_bounds, false)
}

/// [`prepare_ptx_with`] plus, when `prefill_launch_bounds`
/// (`MESH_SPECIALIZE_PREFILL_LAUNCH_BOUNDS=on`, read by the module loader), the default NVFP4
/// down and FP8 SwiGLU prefill entries' opt-in launch bounds.
pub fn prepare_ptx_bounded(
    raw: &str,
    fp8_prefill_bounds: bool,
    prefill_launch_bounds: bool,
) -> Result<String> {
    let ptx = super::ptx_launch_bounds::grouped::launch_bounds(raw)?;
    let ptx = super::ptx_launch_bounds::prompt_v2::launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::prompt_v3::launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::prompt_v3::vector_io_launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::prompt_v3::split_loop_launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::verify_v2::launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::fp8_mainloop::launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::nvfp4_down_ws2::launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::nvfp4_tma_ws::launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::nvfp4_swiglu_w16::launch_bounds(&ptx)?;
    let ptx = super::ptx_launch_bounds::nvfp4_down_ninfer::launch_bounds(&ptx)?;
    let ptx =
        super::ptx_launch_bounds::fp8_prefill_bounds::launch_bounds(&ptx, fp8_prefill_bounds)?;
    let ptx = super::ptx_launch_bounds::prefill_launch_bounds::launch_bounds(
        &ptx,
        prefill_launch_bounds,
    )?;
    Ok(ptx.into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    const ENTRIES: [&str; 14] = [
        "fp8_kv_grouped_mma_kernel",
        "fp8_kv_grouped_mma_kernel_position",
        "fp8_kv_grouped_mma_decode",
        "fp8_kv_grouped_mma_decode_position",
        "attention_prompt_fp8_mma_v2_k_rotated",
        "attention_prompt_fp8_mma_v3_k_rotated",
        "attention_prompt_fp8_mma_v3_k_rotated_vio",
        "attention_prompt_fp8_mma_v3_k_rotated_vio_split",
        "fp8_kv_verify_v2_kernel",
        "fp8_kv_verify_v2_kernel_position",
        "nvfp4_a4_linear_add_prefill_tma_ws2",
        "nvfp4_a4_swiglu_prefill_t128ldm_r128_w16",
        "nvfp4_a4_swiglu_prefill_tma_ws",
        "nvfp4_a4_linear_add_prefill_tma_ws_hint",
    ];

    // Independent call sequence retained from Module::load_with_register_limit.
    fn current_composition(raw: &str) -> Result<String> {
        let grouped = super::super::kv_dtype::grouped::launch_bounds(raw)?;
        let prompt_v2 = super::super::kv_fp8_prompt_mma_v2::launch_bounds(&grouped)?;
        let prompt_v3 = super::super::kv_fp8_prompt_mma_v3::launch_bounds(&prompt_v2)?;
        let vio = super::super::ptx_launch_bounds::prompt_v3::vector_io_launch_bounds(&prompt_v3)?;
        let split = super::super::ptx_launch_bounds::prompt_v3::split_loop_launch_bounds(&vio)?;
        let verify = super::super::kv_fp8_verify_v2::launch_bounds(&split)?;
        let fp8 = super::super::ptx_launch_bounds::fp8_mainloop::launch_bounds(&verify)?;
        let ws2 = super::super::ptx_launch_bounds::nvfp4_down_ws2::launch_bounds(&fp8)?;
        let ws = super::super::ptx_launch_bounds::nvfp4_tma_ws::launch_bounds(&ws2)?;
        let w16 = super::super::ptx_launch_bounds::nvfp4_swiglu_w16::launch_bounds(&ws)?;
        Ok(super::super::ptx_launch_bounds::nvfp4_down_ninfer::launch_bounds(&w16)?.into_owned())
    }

    fn combined() -> String {
        let mut raw = ".version 8.8\n.target sm_120a\n.address_size 64\n".to_owned();
        for entry in ENTRIES {
            raw.push_str(&format!(
                ".visible .entry {entry}(\n.param .u64 q\n) // entry\n{{ ret; }}\n"
            ));
        }
        raw.push_str(".entry control() .maxntid 32, 1, 1 { ret; }\n");
        raw
    }

    #[test]
    fn combined_families_match_current_composition_byte_for_byte() {
        // Given all four families and a control, when prepared, then preserve composition bytes.
        let raw = combined();
        let actual = prepare_ptx(&raw).unwrap();
        assert_eq!(
            actual.as_bytes(),
            current_composition(&raw).unwrap().as_bytes()
        );
        assert_ne!(actual, raw);
        assert!(actual.ends_with(".entry control() .maxntid 32, 1, 1 { ret; }\n"));
    }

    #[test]
    fn extracted_families_retain_original_entry_directives() {
        // Given each original entry, when composed, then retain its exact local bounds.
        for (entry, bounds) in ENTRIES.into_iter().zip([
            ".maxntid 256, 1, 1\n.minnctapersm 1",
            ".maxntid 256, 1, 1\n.minnctapersm 1",
            ".maxntid 256, 1, 1\n.minnctapersm 2",
            ".maxntid 256, 1, 1\n.minnctapersm 2",
            ".maxntid 256, 1, 1\n.maxnreg 249",
            ".maxntid 256, 1, 1\n.maxnreg 255",
            ".maxntid 256, 1, 1\n.maxnreg 255",
            ".maxntid 256, 1, 1\n.maxnreg 255",
            ".maxntid 256, 1, 1\n.maxnreg 232",
            ".maxntid 256, 1, 1\n.maxnreg 232",
            ".maxntid 384, 1, 1\n.maxnreg 168",
            ".maxntid 512, 1, 1\n.maxnreg 128",
            ".maxntid 384, 1, 1\n.maxnreg 168",
            ".maxntid 384, 1, 1\n.maxnreg 168",
        ]) {
            let raw = format!(".entry {entry}() {{ ret; }}");
            let actual = prepare_ptx(&raw).unwrap();
            assert_eq!(actual, format!(".entry {entry}()\n{bounds}\n {{ ret; }}"));
            assert_eq!(actual, current_composition(&raw).unwrap());
        }
    }

    #[test]
    fn prepared_combined_input_is_idempotent() {
        // Given independently prepared input, when prepared again, then retain every byte.
        let bounded = current_composition(&combined()).unwrap();
        assert_eq!(prepare_ptx(&bounded).unwrap(), bounded);
    }

    #[test]
    fn fp8_prefill_bounds_are_opt_in() {
        // Given the combined module plus the default FP8 prefill entries and their producer.
        let mut raw = combined();
        for entry in super::super::ptx_launch_bounds::fp8_prefill_bounds::KERNELS
            .iter()
            .chain(&["fp8_a8_prefill_tma_mxf8_pair_producer"])
        {
            raw.push_str(&format!(".entry {entry}(\n.param .u64 q\n)\n{{ ret; }}\n"));
        }
        // When prepared off and on, then off is today's bytes and on adds exactly three headers.
        let off = prepare_ptx_with(&raw, false).unwrap();
        assert_eq!(
            off.as_bytes(),
            current_composition(&raw).unwrap().as_bytes()
        );
        assert_eq!(prepare_ptx(&raw).unwrap(), off);
        let on = prepare_ptx_with(&raw, true).unwrap();
        let header = ".maxntid 256, 1, 1\n.minnctapersm 1";
        assert_eq!(on.matches(header).count(), off.matches(header).count() + 3);
        assert!(on.contains("_pair_producer(\n.param .u64 q\n)\n.maxntid 288, 1, 1\n.maxnreg 168"));
        assert_eq!(prepare_ptx_with(&on, true).unwrap(), on);
    }

    #[test]
    fn prefill_launch_bounds_are_opt_in_and_spare_the_static_k_down() {
        // Given the combined module plus both entries, the static-K down entries and the FP8
        // prefill entries.
        let mut raw = combined();
        let bounded = super::super::ptx_launch_bounds::prefill_launch_bounds::KERNELS;
        for entry in bounded.iter().map(|(name, _)| *name).chain([
            super::super::ptx_launch_bounds::nvfp4_down_ninfer::KERNEL,
            super::super::ptx_launch_bounds::nvfp4_down_ninfer::UA_KERNEL,
            "fp8_a8_prefill_tma_mxf8",
        ]) {
            raw.push_str(&format!(".entry {entry}(\n.param .u64 q\n)\n{{ ret; }}\n"));
        }
        // When prepared with the flag off and on, alone and with the FP8 prefill flag.
        let off = prepare_ptx_bounded(&raw, false, false).unwrap();
        let on = prepare_ptx_bounded(&raw, false, true).unwrap();
        // Then off is today's bytes; on adds exactly the two headers and nothing else.
        assert_eq!(
            off.as_bytes(),
            current_composition(&raw).unwrap().as_bytes()
        );
        assert_eq!(prepare_ptx(&raw).unwrap(), off);
        assert_eq!(
            prepare_ptx_with(&raw, true).unwrap(),
            prepare_ptx_bounded(&raw, true, false).unwrap()
        );
        let mut expected = off.clone();
        for (name, min_blocks) in bounded {
            let entry = format!(".entry {name}(\n.param .u64 q\n)");
            let header =
                super::super::ptx_launch_bounds::prefill_launch_bounds::directives(min_blocks);
            expected = expected.replacen(
                &format!("{entry}\n{{"),
                &format!("{entry}\n{header}\n\n{{"),
                1,
            );
        }
        assert_eq!(on, expected);
        assert_ne!(on, off);
        assert!(on.contains(&format!(
            "_k17408(\n.param .u64 q\n)\n{}\n\n{{",
            super::super::ptx_launch_bounds::nvfp4_down_ninfer::directives()
        )));
        assert_eq!(prepare_ptx_bounded(&on, false, true).unwrap(), on);
        let both = prepare_ptx_bounded(&raw, true, true).unwrap();
        assert_eq!(prepare_ptx_bounded(&both, true, true).unwrap(), both);
        assert_eq!(
            both.matches(".minnctapersm 2").count(),
            off.matches(".minnctapersm 2").count() + 1
        );
    }

    #[test]
    fn no_matching_entries_preserve_bytes() {
        // Given unrelated entries, when prepared, then neither headers nor whitespace change.
        let raw = "// untouched\r\n.entry other() .maxnreg 64 { ret; }\n";
        assert_eq!(prepare_ptx(raw).unwrap().as_bytes(), raw.as_bytes());
    }

    #[test]
    fn existing_v3_directives_remain_accepted() {
        // Given duplicate v3 directives accepted today, when prepared, then do not reject them.
        let raw =
            ".entry attention_prompt_fp8_mma_v3_k_rotated()\n.maxnreg 64\n.maxnreg 64\n{ ret; }";
        assert_eq!(prepare_ptx(raw).unwrap(), current_composition(raw).unwrap());
        assert_eq!(prepare_ptx(raw).unwrap(), raw);
    }

    #[test]
    fn malformed_and_conflicting_headers_preserve_existing_errors() {
        // Given each malformed family, when prepared, then fail as the current composition does.
        for entry in ENTRIES {
            for suffix in ["(", "()", "() .maxntid 1, 1, 1 { ret; }"] {
                let raw = format!(".entry {entry}{suffix}");
                let old = current_composition(&raw).map_err(|error| error.to_string());
                let new = prepare_ptx(&raw).map_err(|error| error.to_string());
                assert_eq!(new, old);
            }
        }
    }

    #[test]
    fn nul_is_rejected_at_the_same_post_transform_boundary() {
        // Given embedded NUL input, when adapted to CString, then match the loader boundary.
        let raw = format!("{}\0", combined());
        let old = CString::new(current_composition(&raw).unwrap()).unwrap_err();
        let new = CString::new(prepare_ptx(&raw).unwrap()).unwrap_err();
        assert_eq!(new.nul_position(), old.nul_position());
        assert_eq!(new.into_vec(), old.into_vec());
    }
}
