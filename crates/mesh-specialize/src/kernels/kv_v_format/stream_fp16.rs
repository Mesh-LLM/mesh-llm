//! `MESH_SPECIALIZE_KV_V_FP16=off|on|round` (default `off`): FP16 V cache for the BF16-KV stream
//! forward (NInfer's layout, `prefill-wave3-vf16-20261114`).
//!
//! `on` stores V as FP16 at append with the prompt kernel's own conversion
//! (`cvt.rn.f16x2.f32`, RNE, no FTZ) and binds exactly these readers:
//!
//! | Rows | Reader | Today | FP16-V form | Bits |
//! |---|---|---|---|---|
//! | >= 9 | `attention_prompt_bf16_tiled` | converts each staged BF16 V block to FP16 with the same `cvt` | `attention_prompt_bf16_tiled_vf16` (no convert pass) | identical for every value |
//! | 1 | `attention_split_fine_bf16_v2` (decode v2) | BF16 V -> FP32 by shift, FP32 FMA | `attention_split_fine_vf16_v2` (`cvt.f32.f16`) | identical iff FP16 readback == BF16 value |
//! | 6..=8 (2..=5 with MMA off) | same entry as fine/v2 verify; `_position` under graphs | same | same, `_position` | same |
//! | 2..=5 | `attention_split_fine_bf16_mma` (default `Auto`) | BF16 V straight into BF16 `mma` | `attention_split_fine_vf16_mma`: own chunks FP16 -> FP32 -> BF16 (`cvt.rn.bf16x2.f32`) before the publishing barrier | same |
//! | merges | `attention_split_reduce_bf16[_v2]`, `fp8_kv_verify_v2_merge` | FP32 workspace only | unchanged | identical |
//!
//! FP16 has 10 fraction bits, BF16 7, so BF16 -> FP16 is exact for |v| in [2^-14, 65504],
//! for subnormal-range values that are multiples of 2^-24 (always true at |v| >= 2^-17), for
//! zeros and infinities. Every other value (|v| >= 65536 becomes infinity, finer subnormals
//! round, NaN payloads) is counted per element by the classified append. `on` rejects
//! all counted values; `round` accepts subnormal loss but rejects overflow and NaN.
//! Infinite inputs count as overflow under both policies. Failure precedes cursor commit.
//! Every other reader (qcache/MMA/canonical verify, v1 decode, staged/warp/unrolled/causal
//! profiles, FP8 KV, the legacy resident forward) is rejected at construction.
use super::{CacheAccess, FormatError, Reader, Writer};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_V_FP16";
/// Guarded append, by value and device position.
pub(crate) const APPEND: [&str; 2] = [
    "attention_kv_append_v_fp16_classified",
    "attention_kv_append_v_fp16_classified_position",
];
/// Lane-parallel split partial (decode M=1 and fine verify), by value and device position.
pub(crate) const SPLIT: [&str; 2] = [
    "attention_split_fine_vf16_v2",
    "attention_split_fine_vf16_v2_position",
];
/// Grouped MMA verify partial (rows 2..=5), by value and device position.
pub(crate) const MMA: [&str; 2] = [
    "attention_split_fine_vf16_mma",
    "attention_split_fine_vf16_mma_position",
];
pub(crate) const PROMPT: &str = "attention_prompt_bf16_tiled_vf16";

/// The complete stream FP16 access set; a stream session must bind all of it.
pub(crate) const ACCESSES: [CacheAccess; 7] = [
    CacheAccess::Write(Writer::AppendFp16Guarded),
    CacheAccess::Write(Writer::AppendFp16GuardedPosition),
    CacheAccess::Read(Reader::PromptTiledVf16),
    CacheAccess::Read(Reader::SplitFineVf16V2),
    CacheAccess::Read(Reader::SplitFineVf16V2Position),
    CacheAccess::Read(Reader::SplitFineVf16Mma),
    CacheAccess::Read(Reader::SplitFineVf16MmaPosition),
];

/// The FP16-V reader replacing one BF16 split-partial entry; any other BF16 reader has no
/// bit-identical FP16 form here and is rejected.
pub(crate) fn split_entry(bf16: &str) -> anyhow::Result<&'static str> {
    Ok(match bf16 {
        "attention_split_fine_bf16_v2" => SPLIT[0],
        "attention_split_fine_bf16_v2_position" => SPLIT[1],
        "attention_split_fine_bf16_mma" => MMA[0],
        "attention_split_fine_bf16_mma_position" => MMA[1],
        other => anyhow::bail!("{ENV}=on has no FP16-V form of {other} (it reads BF16 V)"),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Policy {
    Off,
    On,
    Round,
}

impl Policy {
    pub(crate) fn rejects(self, [overflow, subnormal, nan]: [u32; 3]) -> bool {
        match self {
            Self::Off => false,
            Self::On => overflow != 0 || subnormal != 0 || nan != 0,
            Self::Round => overflow != 0 || nan != 0,
        }
    }
}

pub(crate) fn parse(value: Option<&str>) -> Result<Policy, FormatError> {
    match value {
        None | Some("off") => Ok(Policy::Off),
        Some("on") => Ok(Policy::On),
        Some("round") => Ok(Policy::Round),
        Some(other) => Err(FormatError::InvalidStreamSelector(other.into())),
    }
}

/// Process-fixed, including malformed input.
#[cfg(target_os = "linux")]
pub(crate) fn selected() -> Result<bool, FormatError> {
    Ok(policy()? != Policy::Off)
}

#[cfg(target_os = "linux")]
pub(crate) fn policy() -> Result<Policy, FormatError> {
    static VALUE: std::sync::OnceLock<Result<Policy, FormatError>> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| match std::env::var(ENV) {
            Ok(value) => parse(Some(&value)),
            Err(std::env::VarError::NotPresent) => parse(None),
            Err(std::env::VarError::NotUnicode(_)) => Err(FormatError::NonUnicodeSelector),
        })
        .clone()
}

/// The FP16-V stream stack the readers above require; each unmet item names its reader.
#[cfg(any(test, target_os = "linux"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stack {
    pub(crate) bf16_kv: bool,
    pub(crate) split_decode_profile: bool,
    pub(crate) decode_v2: bool,
    pub(crate) verify_fine_v2: bool,
    pub(crate) verify_qcache: bool,
    pub(crate) canonical_verify: bool,
    pub(crate) prompt_tiled_ninfer: bool,
}

#[cfg(any(test, target_os = "linux"))]
impl Stack {
    pub(crate) fn ensure(self) -> anyhow::Result<()> {
        let checks = [
            (
                self.bf16_kv,
                "MESH_SPECIALIZE_KV_DTYPE=bf16 (FP8 KV has its own V codes)",
            ),
            (
                self.split_decode_profile,
                "MESH_SPECIALIZE_ATTENTION_PROFILE=split-decode (exact/online/staged/warp/unrolled read BF16 V)",
            ),
            (
                self.decode_v2,
                "the v2 M=1 decode partial (attention_split_decode_bf16 reads BF16 V)",
            ),
            (
                self.verify_fine_v2,
                "the fine v2 verify partial (attention_split_bf16 / _fine_bf16 read BF16 V)",
            ),
            (
                !self.verify_qcache,
                "MESH_SPECIALIZE_VERIFY_ATTENTION_QCACHE off (its partial reads BF16 V)",
            ),
            (
                !self.canonical_verify,
                "ordinary-exact verify attention off (the canonical lift reads BF16 V)",
            ),
            (
                self.prompt_tiled_ninfer,
                "the tiled NInfer prompt attention (pipelined/plain/causal prompt read BF16 V)",
            ),
        ];
        for (ok, need) in checks {
            anyhow::ensure!(ok, "{ENV}=on requires {need}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_defaults_off_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Policy::Off);
        assert_eq!(parse(Some("off")).unwrap(), Policy::Off);
        assert_eq!(parse(Some("on")).unwrap(), Policy::On);
        assert_eq!(parse(Some("round")).unwrap(), Policy::Round);
        for junk in ["", "ON", "fp16", "1", "on "] {
            assert!(parse(Some(junk)).is_err());
        }
    }

    #[test]
    fn policies_reject_only_their_disallowed_conversion_classes() {
        for (value, expected) in [
            ([0, 0, 0], [false, false, false]),
            ([1, 0, 0], [false, true, true]),
            ([0, 1, 0], [false, true, false]),
            ([0, 0, 1], [false, true, true]),
        ] {
            for (policy, reject) in [Policy::Off, Policy::On, Policy::Round]
                .into_iter()
                .zip(expected)
            {
                assert_eq!(policy.rejects(value), reject, "{policy:?} {value:?}");
            }
        }
    }

    #[test]
    fn every_access_is_fp16_and_names_a_registered_entry() {
        for access in ACCESSES {
            assert_eq!(access.storage(), super::super::VStorage::Fp16);
        }
        let names: Vec<_> = ACCESSES.iter().map(|a| a.entry()).collect();
        assert_eq!(
            names,
            [
                APPEND[0], APPEND[1], PROMPT, SPLIT[0], SPLIT[1], MMA[0], MMA[1]
            ]
        );
    }

    #[test]
    fn split_entries_map_only_the_bit_identical_readers() {
        assert_eq!(
            split_entry("attention_split_fine_bf16_v2").unwrap(),
            SPLIT[0]
        );
        assert_eq!(
            split_entry("attention_split_fine_bf16_mma_position").unwrap(),
            MMA[1]
        );
        for bf16 in [
            "attention_split_decode_bf16",
            "attention_split_bf16",
            "attention_split_fine_bf16",
            "attention_split_fine_bf16_v2_qcache",
            "attention_split_canonical_bf16_v2",
        ] {
            assert!(split_entry(bf16).is_err());
        }
    }

    #[test]
    fn the_default_stack_is_admitted_and_each_deviation_is_rejected() {
        let ok = Stack {
            bf16_kv: true,
            split_decode_profile: true,
            decode_v2: true,
            verify_fine_v2: true,
            verify_qcache: false,
            canonical_verify: false,
            prompt_tiled_ninfer: true,
        };
        assert!(ok.ensure().is_ok());
        let deviations = [
            Stack {
                bf16_kv: false,
                ..ok
            },
            Stack {
                split_decode_profile: false,
                ..ok
            },
            Stack {
                decode_v2: false,
                ..ok
            },
            Stack {
                verify_fine_v2: false,
                ..ok
            },
            Stack {
                verify_qcache: true,
                ..ok
            },
            Stack {
                canonical_verify: true,
                ..ok
            },
            Stack {
                prompt_tiled_ninfer: false,
                ..ok
            },
        ];
        for stack in deviations {
            assert!(stack.ensure().is_err());
        }
    }
}
