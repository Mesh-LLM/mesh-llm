use super::Admission;
use crate::kernels::decode_load_schedule::{Arithmetic, Choices, Codegen, Silu};
use anyhow::bail;

const ALL: Admission = Admission {
    fp8_pair: true,
    linear_add: true,
    static_add: true,
    gdn_conv: true,
    nvfp4_swiglu: true,
};

#[test]
fn enabled_handles_resolve_selected_entries_and_preserve_k6144_order() {
    // Given independent opt-in symbols under unchanged FP32 arithmetic.
    let symbols = Choices::parse([Some("loads-first"); 4])
        .unwrap()
        .resolve(Arithmetic {
            codegen: Codegen::V1,
            silu: Silu::Ninfer,
            fp8_pair: true,
        })
        .unwrap();
    // When the executor resolves admitted handles.
    let handles = symbols
        .resolve_functions(ALL, |name| Ok(name.to_owned()))
        .unwrap();
    // Then every handle names its selected entry, with K6144 still first.
    assert_eq!(
        handles.fp8_pair.as_deref(),
        Some("fp8_a16_decode_pair_loads_first")
    );
    assert_eq!(
        handles.linear_add.as_deref(),
        Some("fp8_a16_linear_add_decode")
    );
    assert_eq!(
        handles.static_add.unwrap(),
        [
            "fp8_a16_linear_add_decode_k6144",
            "fp8_a16_linear_add_decode_k17408_loads_first",
        ]
    );
    assert_eq!(
        handles.gdn_conv.as_deref(),
        Some("fp8_a16_gdn_conv_decode_ninfer_silu_loads_first")
    );
    assert_eq!(
        handles.nvfp4_swiglu.as_deref(),
        Some("nvfp4_swiglu_a16_act_ninfer_silu_loads_first")
    );
}

#[test]
fn disabled_admission_never_requests_candidate_handles() {
    // Given valid selectors with all launch admissions disabled.
    let symbols = Choices::parse([None; 4])
        .unwrap()
        .resolve(Arithmetic {
            codegen: Codegen::V1,
            silu: Silu::Ninfer,
            fp8_pair: true,
        })
        .unwrap();
    let admission = Admission {
        fp8_pair: false,
        linear_add: false,
        static_add: false,
        gdn_conv: false,
        nvfp4_swiglu: false,
    };
    // When resolution would fail on any function request.
    let handles = symbols
        .resolve_functions::<String>(admission, |name| bail!("unexpected request: {name}"))
        .unwrap();
    // Then the disabled executor owns no optional decode handles.
    assert!(handles.fp8_pair.is_none());
    assert!(handles.linear_add.is_none());
    assert!(handles.static_add.is_none());
    assert!(handles.gdn_conv.is_none());
    assert!(handles.nvfp4_swiglu.is_none());
}

#[test]
fn missing_selected_entry_fails_without_requesting_a_baseline_fallback() {
    // Given an admitted pair candidate that is absent from the loaded module.
    let symbols = Choices::parse([None, None, Some("loads-first"), None])
        .unwrap()
        .resolve(Arithmetic {
            codegen: Codegen::V1,
            silu: Silu::Ninfer,
            fp8_pair: true,
        })
        .unwrap();
    let mut requested = Vec::new();
    // When module resolution rejects that entry.
    let result = symbols.resolve_functions::<String>(ALL, |name| {
        requested.push(name.to_owned());
        bail!("missing entry")
    });
    // Then construction fails after only the selected entry request.
    assert!(result.is_err());
    assert_eq!(requested, ["fp8_a16_decode_pair_loads_first"]);
}
