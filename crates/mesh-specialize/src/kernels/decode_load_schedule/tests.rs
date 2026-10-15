use super::{Arithmetic, Choices, Codegen, KERNELS, Kernel, Schedule, Silu, Symbols};

fn baseline(arithmetic: Arithmetic) -> Symbols {
    Choices::parse([Some("baseline"); 4])
        .unwrap()
        .resolve(arithmetic)
        .unwrap()
}

#[test]
fn disabled_choices_preserve_every_existing_arithmetic_selection() {
    for codegen in [Codegen::V1, Codegen::V2] {
        for silu in [Silu::Repo, Silu::Ninfer, Silu::Decode] {
            let arithmetic = Arithmetic {
                codegen,
                silu,
                fp8_pair: true,
            };
            let selected = baseline(arithmetic);
            assert_eq!(
                selected.gdn_conv,
                arithmetic.symbol("fp8_a16_gdn_conv_decode")
            );
            assert_eq!(
                selected.nvfp4_swiglu,
                arithmetic.symbol("nvfp4_swiglu_a16_act")
            );
            assert_eq!(
                selected.dynamic_add,
                arithmetic.symbol("fp8_a16_linear_add_decode")
            );
            assert_eq!(selected.fp8_pair, "fp8_a16_decode_pair");
            assert_eq!(selected.add_k17408, "fp8_a16_linear_add_decode_k17408");
        }
    }
}

#[test]
fn an_enabled_arm_changes_only_its_own_dispatch() {
    let arithmetic = Arithmetic {
        codegen: Codegen::V1,
        silu: Silu::Ninfer,
        fp8_pair: true,
    };
    for kernel in KERNELS {
        let mut values = [Some("baseline"); 4];
        values[kernel.index()] = Some("loads-first");
        let selected = Choices::parse(values).unwrap().resolve(arithmetic).unwrap();
        let mut expected = baseline(arithmetic);
        match kernel {
            Kernel::AddK17408 => {
                expected.add_k17408 = "fp8_a16_linear_add_decode_k17408_loads_first"
            }
            Kernel::GdnConv => {
                expected.gdn_conv = "fp8_a16_gdn_conv_decode_ninfer_silu_loads_first"
            }
            Kernel::Fp8Pair => expected.fp8_pair = "fp8_a16_decode_pair_loads_first",
            Kernel::Nvfp4Swiglu => {
                expected.nvfp4_swiglu = "nvfp4_swiglu_a16_act_ninfer_silu_loads_first"
            }
        }
        assert_eq!(selected, expected, "{kernel:?}");
    }
}

#[test]
fn malformed_values_fail_even_when_another_arm_is_valid() {
    for kernel in KERNELS {
        for junk in ["", "on", "v2", "Loads-first", "loads-first ", " baseline"] {
            let mut values = [Some("baseline"); 4];
            values[kernel.index()] = Some(junk);
            let error = Choices::parse(values).err().unwrap().to_string();
            assert!(error.contains(kernel.env()), "{error}");
        }
        assert_eq!(kernel.parse(None).unwrap(), Schedule::Default);
        assert_eq!(kernel.parse(Some("baseline")).unwrap(), Schedule::Baseline);
    }
}

#[test]
fn silu_arms_reject_incompatible_existing_arithmetic() {
    for kernel in [Kernel::GdnConv, Kernel::Nvfp4Swiglu] {
        for arithmetic in [
            Arithmetic {
                codegen: Codegen::V1,
                silu: Silu::Repo,
                fp8_pair: true,
            },
            Arithmetic {
                codegen: Codegen::V2,
                silu: Silu::Ninfer,
                fp8_pair: true,
            },
            Arithmetic {
                codegen: Codegen::V2,
                silu: Silu::Decode,
                fp8_pair: true,
            },
        ] {
            let mut values = [None; 4];
            values[kernel.index()] = Some("loads-first");
            let result = Choices::parse(values).unwrap().resolve(arithmetic);
            assert!(
                result.is_err(),
                "{kernel:?} accepted incompatible arithmetic"
            );
        }
    }
}

#[test]
fn decode_only_silu_keeps_its_verify_arithmetic_when_an_arm_is_enabled() {
    let arithmetic = Arithmetic {
        codegen: Codegen::V1,
        silu: Silu::Decode,
        fp8_pair: true,
    };
    let selected = Choices::parse([None, Some("loads-first"), None, None])
        .unwrap()
        .resolve(arithmetic)
        .unwrap();
    assert_eq!(
        selected.gdn_conv,
        "fp8_a16_gdn_conv_decode_ninfer_silu_loads_first"
    );
    assert_eq!(arithmetic.symbol("causal_conv4_bf16"), "causal_conv4_bf16");
    assert_eq!(
        arithmetic.symbol("nvfp4_swiglu_small_t_w8s2"),
        "nvfp4_swiglu_small_t_w8s2"
    );
}

#[test]
fn loads_first_when_swiglu_and_pair_are_unset() {
    // Given admitted decode arithmetic and unset selectors.
    for silu in [Silu::Ninfer, Silu::Decode] {
        let arithmetic = Arithmetic {
            codegen: Codegen::V1,
            silu,
            fp8_pair: true,
        };
        // When resolving the default symbols.
        let selected = Choices::parse([None; 4])
            .unwrap()
            .resolve(arithmetic)
            .unwrap();
        // Then both promoted kernels use loads-first.
        assert_eq!(
            selected.nvfp4_swiglu,
            "nvfp4_swiglu_a16_act_ninfer_silu_loads_first"
        );
        assert_eq!(selected.fp8_pair, "fp8_a16_decode_pair_loads_first");
    }
}

#[test]
fn baseline_when_unset_prerequisites_are_incompatible() {
    // Given non-default arithmetic and disabled pair admission.
    for (codegen, silu) in [
        (Codegen::V1, Silu::Repo),
        (Codegen::V2, Silu::Ninfer),
        (Codegen::V2, Silu::Decode),
    ] {
        let arithmetic = Arithmetic {
            codegen,
            silu,
            fp8_pair: false,
        };
        // When resolving unset selectors.
        let selected = Choices::parse([None; 4])
            .unwrap()
            .resolve(arithmetic)
            .unwrap();
        // Then resolution succeeds with baseline symbols.
        assert_eq!(selected, baseline(arithmetic));
    }
}

#[test]
fn pair_baseline_when_unset_pair_admission_is_disabled() {
    let arithmetic = Arithmetic {
        codegen: Codegen::V1,
        silu: Silu::Ninfer,
        fp8_pair: false,
    };
    let selected = Choices::parse([None; 4])
        .unwrap()
        .resolve(arithmetic)
        .unwrap();
    assert_eq!(selected.fp8_pair, "fp8_a16_decode_pair");
}

#[test]
fn baseline_when_explicitly_requested() {
    // Given prerequisites that admit both promoted kernels.
    let arithmetic = Arithmetic {
        codegen: Codegen::V1,
        silu: Silu::Ninfer,
        fp8_pair: true,
    };
    // When baseline is explicitly requested.
    let selected = baseline(arithmetic);
    // Then neither promoted kernel uses loads-first.
    assert_eq!(selected.fp8_pair, "fp8_a16_decode_pair");
    assert_eq!(selected.nvfp4_swiglu, "nvfp4_swiglu_a16_act_ninfer_silu");
}

#[test]
fn baseline_when_gdn_and_add_are_unset() {
    // Given prerequisites that admit loads-first.
    let arithmetic = Arithmetic {
        codegen: Codegen::V1,
        silu: Silu::Ninfer,
        fp8_pair: true,
    };
    // When their selectors are unset.
    let selected = Choices::parse([None; 4])
        .unwrap()
        .resolve(arithmetic)
        .unwrap();
    // Then the unpromoted kernels retain baseline symbols.
    assert_eq!(selected.gdn_conv, "fp8_a16_gdn_conv_decode_ninfer_silu");
    assert_eq!(selected.add_k17408, "fp8_a16_linear_add_decode_k17408");
}
