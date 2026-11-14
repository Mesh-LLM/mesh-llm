//! Exact shared-weight children of the ordinary verify policy. They are not policy
//! keys: the `ordinary-verify-policy-v1` marker never reads them. Only the
//! binary-default ordinary-exact policy turns a child on without an explicit key.
use super::{
    ENV, GDN_INPUT_ENV, GDN_OUTPUT_ENV, GDN_VERIFY_MLP_ENV, VERIFY_SHARED_DOWN_ENV,
    VERIFY_SHARED_FP8_ENV, VERIFY_SHARED_SWIGLU_ENV,
    ordinary_verify_policy::{self, Policy},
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

fn current(
    env: &'static str,
    default_on: bool,
    cell: &'static OnceLock<Result<Selection, String>>,
) -> Result<Selection> {
    cell.get_or_init(|| {
        (|| {
            let policy = ordinary_verify_policy::current()?;
            parse(
                env,
                std::env::var_os(env).as_deref(),
                [policy.input(), policy.output(), policy.mlp()],
                super::enabled()?,
                default_on && policy == Policy::OrdinaryExact,
            )
        })()
        .map_err(|error| error.to_string())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

/// Shared NVFP4 SwiGLU: default on under the binary-default ordinary-exact policy.
pub fn swiglu() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_SWIGLU_ENV, true, &MODE)
}

/// Shared NVFP4 down/add: explicit opt-in only.
pub fn down() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_DOWN_ENV, false, &MODE)
}

/// Shared FP8 projection: explicit opt-in only.
pub fn fp8() -> Result<Selection> {
    static MODE: OnceLock<Result<Selection, String>> = OnceLock::new();
    current(VERIFY_SHARED_FP8_ENV, false, &MODE)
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

    const ENVS: [(&str, bool); 3] = [
        (VERIFY_SHARED_SWIGLU_ENV, true),
        (VERIFY_SHARED_DOWN_ENV, false),
        (VERIFY_SHARED_FP8_ENV, false),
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
    fn only_swiglu_defaults_on_and_explicit_off_restores_token_rows() {
        let off = Some(OsStr::new("off"));
        for (env, default_on) in ENVS {
            let absent = parse(env, None, [true; 3], false, default_on).unwrap();
            assert_eq!(absent.enabled, env == VERIFY_SHARED_SWIGLU_ENV);
            assert!(
                !parse(env, off, [true; 3], false, default_on)
                    .unwrap()
                    .enabled
            );
            // A diagnostic (explicit-key) policy never inherits the default.
            assert!(!parse(env, None, [true; 3], false, false).unwrap().enabled);
        }
    }

    #[cfg(unix)]
    #[test]
    fn children_reject_non_unicode() {
        use std::os::unix::ffi::OsStrExt;
        for (env, default_on) in ENVS {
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
