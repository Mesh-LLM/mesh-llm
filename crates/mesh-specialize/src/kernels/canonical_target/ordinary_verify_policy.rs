//! One process-fixed policy. With no key set, verify runs the fast NInfer-style
//! schedule and reports no policy marker (the pre-merge contract). Any explicit key
//! selects the existing diagnostic parser family (unspecified children remain off);
//! all four keys explicitly `on` is the ordinary-exact opt-in.

use super::{
    GDN_INPUT_ENV, GDN_OUTPUT_ENV, GDN_VERIFY_ATTENTION_ENV, GDN_VERIFY_MLP_ENV, parse_gdn_input,
    parse_gdn_output, parse_verify_attention, parse_verify_mlp,
};
use anyhow::Result;
use std::{ffi::OsStr, sync::OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Policy {
    /// Binary default (user decision 2026-11-13): all four lifts off, no marker.
    Fast,
    Diagnostic {
        input: bool,
        output: bool,
        mlp: bool,
        attention: bool,
    },
}

impl Policy {
    fn bits(self) -> [bool; 4] {
        match self {
            Self::Fast => [false; 4],
            Self::Diagnostic {
                input,
                output,
                mlp,
                attention,
            } => [input, output, mlp, attention],
        }
    }

    pub(super) fn input(self) -> bool {
        self.bits()[0]
    }

    pub(super) fn output(self) -> bool {
        self.bits()[1]
    }

    pub(super) fn mlp(self) -> bool {
        self.bits()[2]
    }

    pub(super) fn attention(self) -> bool {
        self.bits()[3]
    }

    /// The ordinary-exact opt-in: all four keys explicitly `on`. Only this policy
    /// lets the default-on shared verify children apply without their own key.
    pub(super) fn ordinary_exact(self) -> bool {
        self.bits() == [true; 4]
    }

    /// `None` under the fast default, so score dispatch keeps its unmarked branch.
    pub(super) fn report(self) -> Option<serde_json::Value> {
        match self {
            Self::Fast => None,
            Self::Diagnostic { .. } => Some(serde_json::json!({
                "schema": "ordinary-verify-policy-v1",
                "selection": "diagnostic",
                "source": "explicit-selectors",
                "effective": {
                    "input": self.input(),
                    "output": self.output(),
                    "mlp": self.mlp(),
                    "attention": self.attention(),
                },
            })),
        }
    }
}

fn parse(values: [Option<&OsStr>; 4]) -> Result<Policy> {
    if values.iter().all(Option::is_none) {
        return Ok(Policy::Fast);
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
    fn absent_is_the_fast_default_and_explicit_all_on_is_the_exact_opt_in() {
        let on = Some(OsStr::new("on"));
        assert_eq!(parse([None; 4]).unwrap(), Policy::Fast);
        assert_eq!(bits(parse([None; 4]).unwrap()), [false; 4]);
        assert!(!parse([None; 4]).unwrap().ordinary_exact());
        let exact = parse([on; 4]).unwrap();
        assert_eq!(bits(exact), [true; 4]);
        assert!(exact.ordinary_exact());
        let off = parse([Some(OsStr::new("off")); 4]).unwrap();
        assert_eq!(bits(off), [false; 4]);
        assert!(!off.ordinary_exact());
        // A partial opt-in is a diagnostic, never ordinary-exact.
        for missing in 0..4 {
            let mut values = [on; 4];
            values[missing] = None;
            if let Ok(policy) = parse(values) {
                assert!(!policy.ordinary_exact());
            }
        }
    }

    #[test]
    fn fast_default_emits_no_marker_and_explicit_keys_emit_the_diagnostic_marker() {
        assert_eq!(parse([None; 4]).unwrap().report(), None);
        let on = Some(OsStr::new("on"));
        let off = Some(OsStr::new("off"));
        for (values, effective) in [
            ([on; 4], [true; 4]),
            ([off; 4], [false; 4]),
            ([on, None, None, None], [true, false, false, false]),
        ] {
            let [input, output, mlp, attention] = effective;
            assert_eq!(
                parse(values).unwrap().report(),
                Some(serde_json::json!({
                    "schema": "ordinary-verify-policy-v1", "selection": "diagnostic",
                    "source": "explicit-selectors",
                    "effective": {"input": input, "output": output, "mlp": mlp, "attention": attention},
                }))
            );
        }
    }

    #[test]
    fn exact_opt_in_marker_bytes_are_fixed_and_independent_of_shared_children() {
        // The shared children are not policy keys; the marker reads only the four.
        let on = Some(OsStr::new("on"));
        let bytes = serde_json::to_string(&parse([on; 4]).unwrap().report()).unwrap();
        assert_eq!(
            bytes,
            concat!(
                r#"{"effective":{"attention":true,"input":true,"mlp":true,"output":true},"#,
                r#""schema":"ordinary-verify-policy-v1","selection":"diagnostic","#,
                r#""source":"explicit-selectors"}"#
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
    fn shared_children_are_inert_under_the_fast_default_and_default_on_only_under_exact() {
        use super::super::verify_shared::{self, Source};
        let on = Some(OsStr::new("on"));
        let off = Some(OsStr::new("off"));
        let child = |policy: Policy, value, default_on| {
            let parents = [policy.input(), policy.output(), policy.mlp()];
            let default_on = default_on && policy.ordinary_exact();
            verify_shared::parse("X", value, parents, false, default_on)
        };
        let fast = parse([None; 4]).unwrap();
        let exact = parse([on; 4]).unwrap();
        let all_off = parse([off; 4]).unwrap();
        for default_on in [false, true] {
            for policy in [fast, all_off] {
                let absent = child(policy, None, default_on).unwrap();
                assert!(!absent.enabled && absent.source == Source::BinaryDefault);
                assert!(!child(policy, off, default_on).unwrap().enabled);
                // Explicit `on` without the exact parents is a startup error, not a no-op.
                assert!(child(policy, on, default_on).is_err());
            }
            assert_eq!(child(exact, None, default_on).unwrap().enabled, default_on);
            assert!(!child(exact, off, default_on).unwrap().enabled);
            assert!(child(exact, on, default_on).unwrap().enabled);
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
    fn exact_opt_in_changes_only_actual_verify_rows_two_through_five() {
        for policy in [
            parse([Some(OsStr::new("on")); 4]).unwrap(),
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
