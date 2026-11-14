//! Exact shared-weight children of the ordinary verify policy. They are not policy
//! keys: the `ordinary-verify-policy-v1` marker never reads them. Only the
//! ordinary-exact opt-in (all four policy keys explicitly `on`) turns a child on
//! without its own key; under the fast binary default every child is inert.
use super::{
    ENV, GDN_INPUT_ENV, GDN_OUTPUT_ENV, GDN_VERIFY_ATTENTION_ENV, GDN_VERIFY_MLP_ENV,
    VERIFY_SHARED_ATTENTION_ENV, VERIFY_SHARED_DOWN_ENV, VERIFY_SHARED_FP8_ADD_ENV,
    VERIFY_SHARED_FP8_ENV, VERIFY_SHARED_NVFP4_SPLIT_ENV, VERIFY_SHARED_SWIGLU_ENV,
    ordinary_verify_policy,
};
use anyhow::{Result, bail};
use std::{ffi::OsStr, sync::OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    BinaryDefault,
    Explicit,
}

/// Process-fixed selection of one shared child, with where it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    pub enabled: bool,
    pub source: Source,
}

impl Selection {
    /// Additive report fields; `requested` keeps its existing meaning.
    pub fn report(self) -> serde_json::Value {
        serde_json::json!({
            "requested": self.enabled,
            "selection": if self.enabled { "shared-tokens" } else { "token-rows" },
            "source": match self.source {
                Source::BinaryDefault => "binary-default",
                Source::Explicit => "explicit-selector",
            },
        })
    }
}

/// `default_on` applies only to an absent key and only with coherent parents.
pub(super) fn parse(
    env: &str,
    value: Option<&OsStr>,
    parents: [bool; 3],
    canonical: bool,
    default_on: bool,
) -> Result<Selection> {
    let coherent = !canonical && parents.into_iter().all(|on| on);
    let explicit = |enabled| Selection {
        enabled,
        source: Source::Explicit,
    };
    match value {
        None => Ok(Selection {
            enabled: default_on && coherent,
            source: Source::BinaryDefault,
        }),
        Some(value) if value == "off" => Ok(explicit(false)),
        Some(value) if value == "on" && coherent => Ok(explicit(true)),
        Some(value) if value == "on" => bail!(
            "{env}=on requires {GDN_INPUT_ENV}=on, {GDN_OUTPUT_ENV}=on, {GDN_VERIFY_MLP_ENV}=on and {ENV}=off"
        ),
        Some(value) => bail!("{env} must be off or on (found {value:?})"),
    }
}

/// A child that replaces verify attention also needs the attention parent.
pub(super) fn require_attention(
    env: &str,
    selection: Selection,
    attention: bool,
) -> Result<Selection> {
    if selection.enabled && !attention {
        bail!("{env}=on requires {GDN_VERIFY_ATTENTION_ENV}=on");
    }
    Ok(selection)
}

fn current(
    env: &'static str,
    default_on: bool,
    attention_child: bool,
    cell: &'static OnceLock<Result<Selection, String>>,
) -> Result<Selection> {
    cell.get_or_init(|| {
        (|| {
            let policy = ordinary_verify_policy::current()?;
            let selection = parse(
                env,
                std::env::var_os(env).as_deref(),
                [policy.input(), policy.output(), policy.mlp()],
                super::enabled()?,
                default_on && policy.ordinary_exact(),
            )?;
            require_attention(env, selection, !attention_child || policy.attention())
        })()
        .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

/// Shared NVFP4 SwiGLU: default on under the ordinary-exact opt-in only.
pub fn swiglu() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_SWIGLU_ENV, true, false, &MODE)
}

/// Shared NVFP4 down/add: default on under the ordinary-exact opt-in only.
pub fn down() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_DOWN_ENV, true, false, &MODE)
}

/// Shared FP8 projection: default on under the ordinary-exact opt-in only.
pub fn fp8() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_FP8_ENV, true, false, &MODE)
}

/// Two-warps-per-channel NVFP4 SwiGLU/down at 4-5 rows: explicit opt-in only. It
/// replaces whichever of shared SwiGLU and shared down is selected.
pub fn nvfp4_split() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_NVFP4_SPLIT_ENV, false, false, &MODE)
}

/// Shared FP8 fused residual add (K6144 and K17408): default on under the
/// ordinary-exact opt-in only.
pub fn fp8_add() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_FP8_ADD_ENV, true, false, &MODE)
}

/// Shared-cache exact BF16 verify attention: explicit opt-in only.
pub fn attention() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_ATTENTION_ENV, false, true, &MODE)
}

/// Rows at which the NVFP4 split and shared FP8 add entries replace their
/// single-warp or token-row forms (the measured high-register window).
pub const fn wide_rows(rows: usize) -> bool {
    rows >= 4 && rows <= 5
}

/// Shared FP8 build measured fastest at each width, 4-5 verify rows only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8Build {
    Uncapped = 0,
    Capped80 = 1,
}

/// Unmeasured widths (12288, 1024), and every 1-3 row verify, keep token rows.
pub fn fp8_build(channels: usize, rows: usize) -> Option<Fp8Build> {
    if !(4..=5).contains(&rows) {
        return None;
    }
    match channels {
        6144 => Some(Fp8Build::Capped80),
        5120 | 10240 | 17408 => Some(Fp8Build::Uncapped),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENVS: [(&str, bool); 4] = [
        (VERIFY_SHARED_SWIGLU_ENV, true),
        (VERIFY_SHARED_DOWN_ENV, true),
        (VERIFY_SHARED_FP8_ENV, true),
        (VERIFY_SHARED_FP8_ADD_ENV, true),
    ];

    #[test]
    fn children_require_coherent_parents_and_exclude_global_canonical() {
        for (env, default_on) in ENVS {
            for bits in 0..8 {
                let parents = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
                for canonical in [false, true] {
                    let coherent = bits == 7 && !canonical;
                    let absent = parse(env, None, parents, canonical, default_on).unwrap();
                    assert_eq!(absent.enabled, default_on && coherent);
                    assert_eq!(absent.source, Source::BinaryDefault);
                    let off = Some(OsStr::new("off"));
                    let off = parse(env, off, parents, canonical, default_on).unwrap();
                    assert_eq!(
                        off,
                        Selection {
                            enabled: false,
                            source: Source::Explicit
                        }
                    );
                    let on = parse(env, Some(OsStr::new("on")), parents, canonical, default_on);
                    assert_eq!(on.is_ok(), coherent);
                    if let Ok(on) = on {
                        assert!(on.enabled && on.source == Source::Explicit);
                    }
                    for bad in ["", "ON", "true", "1", " on", "off "] {
                        let value = Some(OsStr::new(bad));
                        assert!(parse(env, value, parents, canonical, default_on).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn default_on_children_apply_under_exact_and_explicit_off_restores_token_rows() {
        let off = Some(OsStr::new("off"));
        for (env, default_on) in ENVS {
            let absent = parse(env, None, [true; 3], false, default_on).unwrap();
            assert!(absent.enabled && absent.source == Source::BinaryDefault);
            assert!(
                !parse(env, off, [true; 3], false, default_on)
                    .unwrap()
                    .enabled
            );
            // A diagnostic (explicit-key) policy never inherits the default.
            assert!(!parse(env, None, [true; 3], false, false).unwrap().enabled);
        }
    }

    const OPT_IN: [&str; 2] = [VERIFY_SHARED_NVFP4_SPLIT_ENV, VERIFY_SHARED_ATTENTION_ENV];

    #[test]
    fn split_and_attention_stay_default_off_and_keep_explicit_on_and_off() {
        for env in OPT_IN {
            let absent = parse(env, None, [true; 3], false, false).unwrap();
            assert_eq!(
                absent,
                Selection {
                    enabled: false,
                    source: Source::BinaryDefault
                }
            );
            let on = parse(env, Some(OsStr::new("on")), [true; 3], false, false).unwrap();
            assert!(on.enabled && on.source == Source::Explicit);
            assert!(parse(env, Some(OsStr::new("on")), [true; 3], true, false).is_err());
            for bad in ["", "ON", "true", "1", " on", "off "] {
                assert!(parse(env, Some(OsStr::new(bad)), [true; 3], false, false).is_err());
            }
        }
    }

    #[test]
    fn shared_attention_also_requires_the_attention_parent() {
        let on = Selection {
            enabled: true,
            source: Source::Explicit,
        };
        let off = Selection {
            enabled: false,
            source: Source::BinaryDefault,
        };
        let env = VERIFY_SHARED_ATTENTION_ENV;
        assert_eq!(require_attention(env, on, true).unwrap(), on);
        assert!(require_attention(env, on, false).is_err());
        assert_eq!(require_attention(env, off, false).unwrap(), off);
    }

    #[test]
    fn wide_rows_are_exactly_four_and_five() {
        for rows in 0..=8 {
            assert_eq!(wide_rows(rows), (4..=5).contains(&rows));
        }
    }

    #[cfg(unix)]
    #[test]
    fn children_reject_non_unicode() {
        use std::os::unix::ffi::OsStrExt;
        let all = ENVS.into_iter().chain(OPT_IN.map(|env| (env, false)));
        for (env, default_on) in all {
            let value = Some(OsStr::from_bytes(&[0xff]));
            assert!(parse(env, value, [true; 3], false, default_on).is_err());
        }
    }

    #[test]
    fn report_is_additive_and_distinguishes_source() {
        for (enabled, source, selection, label) in [
            (
                true,
                Source::BinaryDefault,
                "shared-tokens",
                "binary-default",
            ),
            (false, Source::BinaryDefault, "token-rows", "binary-default"),
            (true, Source::Explicit, "shared-tokens", "explicit-selector"),
            (false, Source::Explicit, "token-rows", "explicit-selector"),
        ] {
            assert_eq!(
                Selection { enabled, source }.report(),
                serde_json::json!({"requested": enabled, "selection": selection, "source": label})
            );
        }
    }

    #[test]
    fn shared_fp8_build_takes_only_measured_widths_at_four_or_five_rows() {
        for rows in 0..=6 {
            for channels in [1024, 5120, 6144, 10240, 12288, 17408] {
                let expected = match ((4..=5).contains(&rows), channels) {
                    (true, 6144) => Some(Fp8Build::Capped80),
                    (true, 5120 | 10240 | 17408) => Some(Fp8Build::Uncapped),
                    _ => None,
                };
                assert_eq!(fp8_build(channels, rows), expected);
            }
        }
    }
}
