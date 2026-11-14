//! One process-fixed policy. Any explicit key selects the existing diagnostic
//! parser family (unspecified diagnostic children remain off), not default merges.

use super::{
    GDN_INPUT_ENV, GDN_OUTPUT_ENV, GDN_VERIFY_ATTENTION_ENV, GDN_VERIFY_MLP_ENV, parse_gdn_input,
    parse_gdn_output, parse_verify_attention, parse_verify_mlp,
};
use anyhow::Result;
use std::{ffi::OsStr, sync::OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Policy {
    OrdinaryExact,
    Diagnostic {
        input: bool,
        output: bool,
        mlp: bool,
        attention: bool,
    },
}

impl Policy {
    pub(super) fn input(self) -> bool {
        match self {
            Self::OrdinaryExact => true,
            Self::Diagnostic { input, .. } => input,
        }
    }

    pub(super) fn output(self) -> bool {
        match self {
            Self::OrdinaryExact => true,
            Self::Diagnostic { output, .. } => output,
        }
    }

    pub(super) fn mlp(self) -> bool {
        match self {
            Self::OrdinaryExact => true,
            Self::Diagnostic { mlp, .. } => mlp,
        }
    }

    pub(super) fn attention(self) -> bool {
        match self {
            Self::OrdinaryExact => true,
            Self::Diagnostic { attention, .. } => attention,
        }
    }

    pub(super) fn report(self) -> serde_json::Value {
        let (selection, source) = match self {
            Self::OrdinaryExact => ("ordinary-exact", "binary-default"),
            Self::Diagnostic { .. } => ("diagnostic", "explicit-selectors"),
        };
        serde_json::json!({
            "schema": "ordinary-verify-policy-v1",
            "selection": selection,
            "source": source,
            "effective": {
                "input": self.input(),
                "output": self.output(),
                "mlp": self.mlp(),
                "attention": self.attention(),
            },
        })
    }
}

fn parse(values: [Option<&OsStr>; 4]) -> Result<Policy> {
    if values.iter().all(Option::is_none) {
        return Ok(Policy::OrdinaryExact);
    }
    let input = parse_gdn_input(values[0])?;
    let output = parse_gdn_output(values[1], input)?;
    let mlp = parse_verify_mlp(values[2], input, output)?;
    let attention = parse_verify_attention(values[3], [input, output, mlp])?;
    Ok(Policy::Diagnostic {
        input,
        output,
        mlp,
        attention,
    })
}

pub(super) fn current() -> Result<Policy> {
    static POLICY: OnceLock<Result<Policy, String>> = OnceLock::new();
    POLICY
        .get_or_init(|| {
            let values = [
                GDN_INPUT_ENV,
                GDN_OUTPUT_ENV,
                GDN_VERIFY_MLP_ENV,
                GDN_VERIFY_ATTENTION_ENV,
            ]
            .map(std::env::var_os);
            parse(values.each_ref().map(|value| value.as_deref()))
                .map_err(|error| error.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(policy: Policy) -> [bool; 4] {
        [
            policy.input(),
            policy.output(),
            policy.mlp(),
            policy.attention(),
        ]
    }

    #[test]
    fn absent_is_one_coherent_exact_policy_and_explicit_all_on_matches() {
        assert_eq!(parse([None; 4]).unwrap(), Policy::OrdinaryExact);
        assert_eq!(bits(parse([None; 4]).unwrap()), [true; 4]);
        assert_eq!(bits(parse([Some(OsStr::new("on")); 4]).unwrap()), [true; 4]);
        assert_eq!(
            bits(parse([Some(OsStr::new("off")); 4]).unwrap()),
            [false; 4]
        );
    }

    #[test]
    fn report_distinguishes_default_and_diagnostics_without_process_environment() {
        let on = Some(OsStr::new("on"));
        let off = Some(OsStr::new("off"));
        for (values, selection, source, effective) in [
            ([None; 4], "ordinary-exact", "binary-default", [true; 4]),
            ([on; 4], "diagnostic", "explicit-selectors", [true; 4]),
            ([off; 4], "diagnostic", "explicit-selectors", [false; 4]),
            (
                [on, None, None, None],
                "diagnostic",
                "explicit-selectors",
                [true, false, false, false],
            ),
        ] {
            let [input, output, mlp, attention] = effective;
            assert_eq!(
                parse(values).unwrap().report(),
                serde_json::json!({
                    "schema": "ordinary-verify-policy-v1", "selection": selection, "source": source,
                    "effective": {"input": input, "output": output, "mlp": mlp, "attention": attention},
                })
            );
        }
    }

    #[test]
    fn default_marker_bytes_are_fixed_and_independent_of_shared_children() {
        // The shared children are not policy keys; the marker reads only the four.
        let bytes = serde_json::to_string(&parse([None; 4]).unwrap().report()).unwrap();
        assert_eq!(
            bytes,
            concat!(
                r#"{"effective":{"attention":true,"input":true,"mlp":true,"output":true},"#,
                r#""schema":"ordinary-verify-policy-v1","selection":"ordinary-exact","#,
                r#""source":"binary-default"}"#
            )
        );
        for child in [
            super::super::VERIFY_SHARED_SWIGLU_ENV,
            super::super::VERIFY_SHARED_DOWN_ENV,
            super::super::VERIFY_SHARED_FP8_ENV,
            super::super::VERIFY_SHARED_NVFP4_SPLIT_ENV,
            super::super::VERIFY_SHARED_FP8_ADD_ENV,
            super::super::VERIFY_SHARED_ATTENTION_ENV,
        ] {
            assert!(!bytes.contains(child));
        }
    }

    #[test]
    fn every_explicit_diagnostic_combination_preserves_parent_dependencies() {
        let options = [None, Some(OsStr::new("off")), Some(OsStr::new("on"))];
        for a in options {
            for b in options {
                for c in options {
                    for d in options {
                        let values = [a, b, c, d];
                        if values == [None; 4] {
                            continue;
                        }
                        let selected = values.map(|value| value == Some(OsStr::new("on")));
                        let [input, output, mlp, attention] = selected;
                        let valid = (!output || input)
                            && (!mlp || (input && output))
                            && (!attention || (input && output && mlp));
                        let result = parse(values);
                        assert_eq!(result.is_ok(), valid, "{values:?}");
                        if valid {
                            assert_eq!(bits(result.unwrap()), selected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_values_never_fall_back_to_default() {
        for index in 0..4 {
            for bad in ["", "ON", "true", "1", " on", "off "] {
                let mut values = [Some(OsStr::new("on")); 4];
                values[index] = Some(OsStr::new(bad));
                assert!(parse(values).is_err());
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_is_rejected_for_each_selector() {
        use std::os::unix::ffi::OsStrExt;
        for index in 0..4 {
            let mut values = [Some(OsStr::new("on")); 4];
            values[index] = Some(OsStr::from_bytes(&[0xff]));
            assert!(parse(values).is_err());
        }
    }

    #[test]
    fn exact_default_changes_only_actual_verify_rows_two_through_five() {
        for policy in [
            parse([None; 4]).unwrap(),
            parse([Some(OsStr::new("off")); 4]).unwrap(),
        ] {
            for enabled in bits(policy) {
                for verify in [false, true] {
                    for rows in 0..=2048 {
                        assert_eq!(
                            super::super::applies(enabled, verify, rows),
                            enabled && verify && (2..=5).contains(&rows)
                        );
                    }
                }
            }
        }
        assert!(!super::super::parse(None).unwrap());
        assert!(!super::super::parse_layer0_mlp(None, true).unwrap());
        let shared = |default_on| {
            super::super::verify_shared::parse("X", None, [true; 3], false, default_on).unwrap()
        };
        assert!(shared(true).enabled && !shared(false).enabled);
    }
}
