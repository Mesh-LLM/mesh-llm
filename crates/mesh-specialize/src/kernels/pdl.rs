//! Process-fixed programmatic dependent launch (PDL) for audited kernel entries.
//!
//! Unset `MESH_SPECIALIZE_PDL` selects `auto`: the target verify scope (`verify`) wherever
//! it is valid, off elsewhere. Valid means compute capability 9.0 or newer, CUDA driver
//! API 12.3 or newer, `cuLaunchKernelEx` resolves, and the loaded PTX carries
//! `griddepcontrol.wait` and `griddepcontrol.launch_dependents` in every verify entry;
//! otherwise `auto` silently launches without the attribute. `auto` never enables the
//! draft chain, which was rejected as a default (no measurable gain). Explicit `verify`,
//! `draft` and `all` stay strict: an ineligible device, driver or PTX fails at load.
//! `off` is the control.
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_PDL";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Draft,
    Verify,
    All,
    Auto,
}

impl Mode {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value.and_then(OsStr::to_str) {
            None if value.is_none() => Ok(Self::Auto),
            Some("off") => Ok(Self::Off),
            Some("draft") => Ok(Self::Draft),
            Some("verify") => Ok(Self::Verify),
            Some("all") => Ok(Self::All),
            _ => bail!("{ENV} must be Unicode off, draft, verify, or all"),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Draft => "draft",
            Self::Verify => "verify",
            Self::All => "all",
            Self::Auto => "auto",
        }
    }

    pub(crate) fn permits(self, draft: bool, has_wait: bool) -> bool {
        has_wait
            && match self {
                Self::Off | Self::Verify | Self::Auto => false,
                Self::Draft => draft,
                Self::All => true,
            }
    }

    /// Target verify-forward launches, eager or captured; the caller marks the scope.
    /// `eligible` is the entry's verify flag, already gated by `verify_applies` at load.
    pub(crate) fn permits_verify(self, eligible: bool) -> bool {
        eligible && matches!(self, Self::Verify | Self::All | Self::Auto)
    }

    /// Whether a loaded module's verify entries take the attribute. Explicit `verify|all`
    /// were already enforced strictly; `auto` declines silently when anything is missing.
    pub(crate) fn verify_applies(self, device: bool, launch_ex: bool, ptx: bool) -> bool {
        match self {
            Self::Off | Self::Draft => false,
            Self::Verify | Self::All => true,
            Self::Auto => device && launch_ex && ptx,
        }
    }
}

/// PDL needs compute capability >= 9.0 and CUDA driver API >= 12.3.
pub(crate) fn device_supports(major: i32, driver_version: i32) -> bool {
    major >= 9 && driver_version >= 12030
}

pub(crate) fn current() -> Result<Mode> {
    static MODE: OnceLock<Result<Mode, String>> = OnceLock::new();
    MODE.get_or_init(|| Mode::parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

/// `verify_applied`: the loaded module's verify entries take the attribute.
pub(crate) fn report(verify_applied: bool) -> Value {
    match current() {
        Ok(mode) => json!({"env": ENV, "selected": mode.name(), "default": "auto",
            "verify_scope_applied": verify_applied,
            "draft_scope_applied": matches!(mode, Mode::Draft | Mode::All),
            "scope": "auto: verify where valid, else off; draft: recursive MTP graph launches; verify: target verify-forward launches, eager and captured; all: both plus audited entries in every other capture",
            "eligibility": "cc>=9.0, driver>=12.3, cuLaunchKernelEx, per-entry flag and loaded PTX wait/trigger check",
            "class": "EXACT; verify qualified by 7 alternating pairs per KV, draft rejected as default"}),
        Err(error) => json!({"env": ENV, "error": error.to_string()}),
    }
}

/// Only these reviewed entry bodies dominate every dependent read with a wait.
pub(crate) const ENTRIES: &[&str] = &[
    "fp8_embedding_gather",
    "embedding_norm_bf16",
    "native_mtp_concat_rows",
    "native_mtp_q8_sliced_k_fc_c4",
    "native_mtp_q8_projection_qkv_c4",
    "native_mtp_gather_columns",
    "attention_qk_prepare_position",
    "attention_kv_append_position",
    "attention_split_decode_bf16_position",
    "attention_split_reduce_bf16",
    // Default draft merge under `MESH_SPECIALIZE_ATTENTION_REDUCE=v2`: wait first, trigger last.
    "attention_split_reduce_bf16_v2",
    "native_mtp_attention_gate",
    "native_mtp_q8_projection_attention_output_c4",
    "residual_norm_bf16",
    "native_mtp_q8_projection_mlp_c4",
    "native_mtp_silu_mul_paired",
    "native_mtp_q8_projection_mlp_down_c4",
    "residual_add_bf16",
    "native_mtp_q4_head_gemv",
    "greedy_bf16_tiles",
    "greedy_bf16_finish",
    "native_mtp_proposal_token",
    "attention_kv_append_fp8_hadamard_position",
    "fp8_kv_grouped_mma_decode_position",
    // Opt-in warp-query draft partial (`MESH_SPECIALIZE_MTP_FP8_WARP_QUERY`).
    "fp8_kv_grouped_mma_decode_warp_position",
    // Default-on wide draft norms (`MESH_SPECIALIZE_MTP_OPS`, 6aec9da837).
    "mtp_embedding_norm_wide",
    "mtp_residual_norm_wide",
    "mtp_small_embedding",
    "mtp_small_concat",
    "mtp_small_split",
    "mtp_small_swiglu",
    "mtp_small_residual",
    "mtp_small_embedding_norm",
    "mtp_small_residual_norm",
];

/// Target verify-forward entries (eager and graph forms) whose first statement is the
/// wait and whose last is the trigger. Selected only inside a verify-forward scope.
pub(crate) const VERIFY_ENTRIES: &[&str] = &[
    "embedding_norm_bf16_v2",
    "fp8_embedding_gather",
    "residual_norm_bf16_v2",
    "residual_add_bf16",
    "fp8_a16_small_t_w16s1",
    "fp8_a16_small_t_w8s2",
    "fp8_a16_small_t_w16s1_pair",
    "fp8_a16_simt_r2v16s_t2",
    "fp8_a16_simt_r2v16s_t3",
    "fp8_a16_simt_r2v16s_t4",
    "fp8_a16_simt_r2v16p_t2",
    "fp8_a16_simt_r2v8p_t4",
    "fp8_a16_simt_r1v16p_t2",
    "fp8_a16_simt_r1v16p_t3",
    "fp8_a16_simt_r1v16p_t4",
    "nvfp4_verify_down_add_v2",
    "nvfp4_swiglu_small_t_w8s2_ninfer_silu",
    "fp8_verify_swiglu_w4s1",
    "gdn_qk_norm",
    "gdn_verify_conv_v2",
    "gdn_recurrent_ninfer_record_v2",
    "gdn_recurrent_ninfer_record_v2_split",
    "gdn_norm_gating_ninfer",
    "gdn_gated_rms_norm_ninfer",
    "attention_qk_prepare",
    "attention_qk_prepare_position",
    "attention_kv_append",
    "attention_kv_append_position",
    "attention_kv_append_fp8_hadamard",
    "attention_kv_append_fp8_hadamard_position",
    "attention_split_fine_bf16_mma",
    "attention_split_fine_bf16_mma_position",
    // `MESH_SPECIALIZE_KV_V_FP16=on` forms: same wait-first/trigger-last bodies.
    "attention_kv_append_v_fp16_guarded",
    "attention_kv_append_v_fp16_guarded_position",
    "attention_kv_append_v_fp16_classified",
    "attention_kv_append_v_fp16_classified_position",
    "attention_split_fine_vf16_mma",
    "attention_split_fine_vf16_mma_position",
    "fp8_kv_verify_v2_kernel",
    "fp8_kv_verify_v2_kernel_position",
    "fp8_kv_verify_vector_kernel",
    "fp8_kv_verify_vector_kernel_position",
    "fp8_kv_verify_vector_hoist_position",
    "fp8_kv_verify_v2_merge",
    "attention_gate_bf16",
    "fp8_a16_head_mma_rows",
    "greedy_bf16_tiles",
    "greedy_bf16_finish",
];

/// First listed entry in `ptx` that lacks the wait or the trigger.
fn stale_entry(ptx: &str, draft: bool, verify: bool) -> Option<&str> {
    ptx.split(".entry ").skip(1).find_map(|entry| {
        let name = entry
            .split(['(', ' ', '\n', '\r', '\t'])
            .next()
            .unwrap_or("");
        ((draft && ENTRIES.contains(&name)) || (verify && VERIFY_ENTRIES.contains(&name)))
            .then_some(name)
            .filter(|_| {
                !(entry.contains("griddepcontrol.wait;")
                    && entry.contains("griddepcontrol.launch_dependents;"))
            })
    })
}

/// Reject stale PTX rather than enabling early reads on an uninstrumented binary.
/// Explicit modes check the draft list; the verify list only when `mode` can select it.
/// `auto` never fails here; `verify_ptx_ready` decides whether it applies.
pub(crate) fn validate_ptx(ptx: &str, mode: Mode) -> Result<()> {
    let draft = matches!(mode, Mode::Draft | Mode::Verify | Mode::All);
    let verify = matches!(mode, Mode::Verify | Mode::All);
    if let Some(name) = stale_entry(ptx, draft, verify) {
        bail!("{ENV}: entry {name} lacks dependency instructions; rebuild PTX");
    }
    Ok(())
}

/// Every verify entry present in `ptx` carries both dependency instructions.
pub(crate) fn verify_ptx_ready(ptx: &str) -> bool {
    stale_entry(ptx, false, true).is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_policy_never_enables_an_unqualified_entry() {
        for mode in [Mode::Off, Mode::Draft, Mode::Verify, Mode::All, Mode::Auto] {
            for draft in [false, true] {
                assert!(!mode.permits(draft, false));
            }
            assert!(!mode.permits_verify(false));
        }
        assert!(!Mode::Off.permits(true, true));
        assert!(!Mode::Draft.permits(false, true));
        assert!(Mode::Draft.permits(true, true));
        assert!(Mode::All.permits(false, true));
    }

    #[test]
    fn verify_mode_never_touches_draft_or_other_captures() {
        for draft in [false, true] {
            assert!(!Mode::Verify.permits(draft, true));
        }
        assert!(Mode::Verify.permits_verify(true));
        assert!(Mode::All.permits_verify(true));
        assert!(!Mode::Off.permits_verify(true));
        assert!(!Mode::Draft.permits_verify(true));
    }

    #[test]
    fn auto_selects_verify_only_where_valid_and_never_draft() {
        for draft in [false, true] {
            assert!(!Mode::Auto.permits(draft, true));
        }
        assert!(Mode::Auto.permits_verify(true));
        assert!(!Mode::Auto.permits_verify(false));
        assert!(Mode::Auto.verify_applies(true, true, true));
        for (device, launch_ex, ptx) in [
            (false, true, true),
            (true, false, true),
            (true, true, false),
            (false, false, false),
        ] {
            assert!(!Mode::Auto.verify_applies(device, launch_ex, ptx));
            // Explicit modes were enforced at load; they never decline silently.
            assert!(Mode::Verify.verify_applies(device, launch_ex, ptx));
            assert!(Mode::All.verify_applies(device, launch_ex, ptx));
            assert!(!Mode::Off.verify_applies(device, launch_ex, ptx));
            assert!(!Mode::Draft.verify_applies(device, launch_ex, ptx));
        }
        assert!(device_supports(9, 12030));
        assert!(device_supports(12, 13040));
        assert!(!device_supports(8, 13040));
        assert!(!device_supports(12, 12020));
    }

    #[test]
    fn entry_lists_are_unique() {
        for list in [ENTRIES, VERIFY_ENTRIES] {
            let mut sorted = list.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), list.len());
        }
    }

    #[test]
    fn selector_defaults_auto_and_rejects_misspellings() {
        assert_eq!(Mode::parse(None).unwrap(), Mode::Auto);
        for mode in [Mode::Off, Mode::Draft, Mode::Verify, Mode::All] {
            assert_eq!(Mode::parse(Some(OsStr::new(mode.name()))).unwrap(), mode);
        }
        // `auto` is the unset default only, as with MESH_SPECIALIZE_DEVICE_PROPOSAL.
        for value in [
            "", "on", "auto", "AUTO", "DRAFT", "all ", "VERIFY", "verify ",
        ] {
            assert!(Mode::parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_is_not_an_unset_selector() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Mode::parse(Some(OsStr::from_bytes(&[255]))).is_err());
    }

    #[test]
    fn stale_kernel_is_rejected_even_with_an_instrumented_neighbor() {
        let stale = ".entry embedding_norm_bf16() { ret; }\n.entry other() { griddepcontrol.wait; griddepcontrol.launch_dependents; }";
        assert!(validate_ptx(stale, Mode::Draft).is_err());
        assert!(validate_ptx(".entry embedding_norm_bf16() { griddepcontrol.wait; griddepcontrol.launch_dependents; ret; }", Mode::Draft).is_ok());
        let verify_only = ".entry gdn_qk_norm() { griddepcontrol.wait; ret; }";
        assert!(validate_ptx(verify_only, Mode::Draft).is_ok());
        assert!(validate_ptx(verify_only, Mode::Verify).is_err());
        assert!(validate_ptx(verify_only, Mode::All).is_err());
        // Auto never fails at load; the stale verify entry only keeps the scope off.
        assert!(validate_ptx(stale, Mode::Auto).is_ok());
        assert!(validate_ptx(verify_only, Mode::Auto).is_ok());
        assert!(!verify_ptx_ready(verify_only));
        assert!(verify_ptx_ready(stale));
        assert!(verify_ptx_ready(
            ".entry gdn_qk_norm() { griddepcontrol.wait; griddepcontrol.launch_dependents; ret; }"
        ));
    }
}
