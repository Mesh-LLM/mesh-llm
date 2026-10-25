use crate::kernels::{
    fp8_gemm_tail, kv_dtype, kv_fp8_prompt_mma as prompt, kv_fp8_prompt_mma_v3 as prompt_v3,
    kv_fp8_verify_mma as verify, kv_fp8_verify_v2 as verify_v2, mtp_draft_fp8_kv as draft,
    verify_down_v2, verify_epilogues,
};
use std::process::Command;

#[test]
fn default_stack_child() {
    let Ok(case) = std::env::var("MESH_DEFAULT_STACK_CASE") else {
        return;
    };
    let fp8 = case != "bf16";
    let direct = fp8 && !matches!(case.as_str(), "direct-off" | "profile-exact");
    let grouped = direct && !matches!(case.as_str(), "grouped-off" | "prompt-direct");
    let prompt_on = grouped
        && !matches!(
            case.as_str(),
            "prompt-off" | "prompt-baseline" | "pipeline-off" | "tiled-off"
        );
    let verify_on = direct && !matches!(case.as_str(), "verify-off" | "verify-split");
    assert_eq!(
        kv_dtype::grouped::from_env().unwrap() == kv_dtype::grouped::Mode::On,
        grouped
    );
    assert_eq!(prompt::from_env().unwrap() == prompt::Mode::On, prompt_on);
    assert_eq!(prompt_v3::from_env().unwrap(), prompt_on);
    assert_eq!(verify::from_env().unwrap() == verify::Mode::On, verify_on);
    assert_eq!(
        verify_v2::from_env().unwrap() == verify_v2::Mode::On,
        grouped && verify_on
    );
    assert_eq!(draft::active().unwrap(), fp8 && case != "profile-exact");
    let down_add = !matches!(case.as_str(), "down-off" | "verify-baseline");
    assert_eq!(verify_down_v2::enabled().unwrap(), down_add);
    assert_eq!(verify_epilogues::current().unwrap().down_add, down_add);
    assert_eq!(
        verify_epilogues::current().unwrap().fp8_swiglu,
        case != "verify-baseline"
    );
    assert!(fp8_gemm_tail::current().unwrap());
}

#[test]
fn composed_defaults_preserve_bf16_and_explicit_parent_opt_outs() {
    for (case, overrides) in [
        ("bf16", vec![]),
        ("fp8", vec![(kv_dtype::ENV, "fp8")]),
        (
            "direct-off",
            vec![(kv_dtype::ENV, "fp8"), (kv_dtype::DIRECT_ENV, "off")],
        ),
        (
            "grouped-off",
            vec![(kv_dtype::ENV, "fp8"), (kv_dtype::grouped::ENV, "off")],
        ),
        (
            "prompt-off",
            vec![(kv_dtype::ENV, "fp8"), (prompt::ENV, "off")],
        ),
        (
            "verify-off",
            vec![(kv_dtype::ENV, "fp8"), (verify::ENV, "off")],
        ),
        (
            "down-off",
            vec![(kv_dtype::ENV, "fp8"), (verify_epilogues::DOWN_ENV, "off")],
        ),
        (
            "profile-exact",
            vec![
                (kv_dtype::ENV, "fp8"),
                ("MESH_SPECIALIZE_ATTENTION_PROFILE", "exact"),
            ],
        ),
        (
            "prompt-direct",
            vec![
                (kv_dtype::ENV, "fp8"),
                ("MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT", "on"),
            ],
        ),
        (
            "prompt-baseline",
            vec![
                (kv_dtype::ENV, "fp8"),
                ("MESH_SPECIALIZE_PROMPT_ATTENTION", "baseline"),
            ],
        ),
        (
            "pipeline-off",
            vec![
                (kv_dtype::ENV, "fp8"),
                ("MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE", "off"),
            ],
        ),
        (
            "tiled-off",
            vec![
                (kv_dtype::ENV, "fp8"),
                ("MESH_SPECIALIZE_PROMPT_ATTENTION_TILED", "off"),
            ],
        ),
        (
            "verify-split",
            vec![
                (kv_dtype::ENV, "fp8"),
                ("MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE", "split"),
            ],
        ),
        (
            "verify-baseline",
            vec![
                (kv_dtype::ENV, "fp8"),
                ("MESH_SPECIALIZE_VERIFY_SCHEDULE", "baseline"),
            ],
        ),
    ] {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child.args([
            "--exact",
            "kernels::kv_dtype::defaults_tests::default_stack_child",
            "--nocapture",
        ]);
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("MESH_SPECIALIZE_") {
                child.env_remove(key);
            }
        }
        let output = child
            .env("MESH_DEFAULT_STACK_CASE", case)
            .envs(overrides)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{case}: {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
