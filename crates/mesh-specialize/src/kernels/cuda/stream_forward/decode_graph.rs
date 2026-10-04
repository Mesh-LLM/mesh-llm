//! Process-fixed selector and pure planning for whole-token M=1 graph replay.
//!
//! Absent (`auto`, default) enables replay when the attention profile and KV
//! dtype admit it and stays eager otherwise. `off` keeps every forward eager. `on`
//! requires an admissible stack and the first M=1 forward of a `StreamForward` as one CUDA graph and
//! replays it for every later M=1 forward. Prefill (M>1) stays eager.
//!
//! Every per-token value is read from device memory, so the captured nodes are
//! identical for every position of one session: the token and `past` are uploaded
//! to an 8-byte ingress buffer before each launch, RoPE uses base tables offset on
//! device, KV append/exact attention/split decode read `past` through a pointer.
//! Split decode already launches `split_count(capacity)` slots for every past, so
//! no split-count bucket exists. Only a different session state allocation (or
//! capacity) changes node parameters; that re-captures and updates the executable
//! in place (`cuGraphExecUpdate`), falling back to re-instantiation.

use crate::kernels::{attention_profile::Profile, kv_dtype::KvDtype};
use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_DECODE_GRAPH";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Auto,
    Off,
    On,
}

impl Mode {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::On => "on",
        }
    }
}

fn parse(value: Option<&str>) -> Result<Mode> {
    match value {
        None | Some("auto") => Ok(Mode::Auto),
        Some("off") => Ok(Mode::Off),
        Some("on") => Ok(Mode::On),
        Some(other) => bail!("{ENV} must be auto, off or on (found {other:?})"),
    }
}

/// Read once per process; absent means auto, anything else invalid is an error.
pub(super) fn current() -> Result<Mode> {
    static VALUE: OnceLock<Result<Mode, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let parsed = match std::env::var(ENV) {
                Ok(value) => parse(Some(&value)),
                Err(std::env::VarError::NotPresent) => parse(None),
                Err(error) => Err(anyhow!("{ENV} is not valid Unicode: {error}")),
            };
            parsed.map_err(|error| error.to_string())
        })
        .clone()
        .map_err(|message| anyhow!(message))
}

/// Attention schedules whose M=1 launches have a device-position variant.
pub(super) fn ensure_position_attention(profile: Profile) -> Result<()> {
    ensure!(
        matches!(profile, Profile::Exact | Profile::SplitDecode),
        "graph decode requires exact or split-decode attention; {} has no device-position variant",
        profile.name()
    );
    Ok(())
}

/// Fail at construction, before any capture, for schedules that are not graph-safe.
/// Paired A/B, FP8 A16 GEMV/fused residual, Ninfer GDN decode, prmt NVFP4 decode
/// and chunked GDN (prefill only) take only fixed pointers and dimensions at M=1.
pub(super) fn admit(attention: Profile, kv: KvDtype) -> Result<()> {
    ensure_position_attention(attention)?;
    ensure!(
        kv == KvDtype::Bf16,
        "{ENV}=on requires {}=bf16; FP8 KV binds host-planned per-past codec ranges",
        crate::kernels::kv_dtype::ENV
    );
    Ok(())
}

/// Every captured address that can differ between M=1 forwards of one executor.
/// Arena, RoPE, split workspace, weights and module are fixed per `StreamForward`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Binding {
    pub(super) state: u64,
    pub(super) state_bytes: usize,
    pub(super) capacity: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Action {
    /// No executable yet: capture and instantiate.
    Capture,
    /// Same topology, different session addresses: capture and update in place.
    Update,
    /// Captured parameters are valid for this forward: launch only.
    Replay,
}

pub(super) fn action(current: Option<Binding>, next: Binding) -> Action {
    match current {
        None => Action::Capture,
        Some(bound) if bound == next => Action::Replay,
        Some(_) => Action::Update,
    }
}

/// Host token and past, in the ingress layout the captured graph reads.
pub(super) fn ingress_bytes(token: u32, past: usize) -> Result<[u8; INGRESS_BYTES]> {
    let mut bytes = [0; INGRESS_BYTES];
    bytes[..4].copy_from_slice(&token.to_le_bytes());
    bytes[4..].copy_from_slice(&u32::try_from(past)?.to_le_bytes());
    Ok(bytes)
}

/// `[token u32 | past u32]`; the position pointer is the ingress base plus this.
pub(super) const INGRESS_BYTES: usize = 8;
pub(super) const PAST_OFFSET: u64 = 4;

#[derive(Debug, Default)]
pub(super) struct Counters {
    pub(super) captures: usize,
    pub(super) instantiations: usize,
    pub(super) updates: usize,
    pub(super) update_fallbacks: usize,
    pub(super) replays: usize,
    pub(super) launches: usize,
}

impl Counters {
    pub(super) fn record(&mut self, action: Action) {
        self.launches += 1;
        match action {
            Action::Capture | Action::Update => self.captures += 1,
            Action::Replay => self.replays += 1,
        }
    }

    pub(super) fn report(&self, mode: Mode) -> Value {
        json!({
            "mode": mode.name(),
            "captures": self.captures,
            "replays": self.replays,
            "updates": self.updates,
            "update_fallback_instantiations": self.update_fallbacks,
            "instantiations": self.instantiations,
            "launches": self.launches,
            "scope": "M=1 only: ingress DtoD token copy, embedding, all layers, head, GPU greedy",
            "per_token": "one 8-byte HtoD ingress upload, one cuGraphLaunch, one stream synchronize, 16-byte selection readback",
            "replays_are": "launches that reused the executable without capture",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_is_auto_and_off_and_on_parse() {
        assert_eq!(parse(None).unwrap(), Mode::Auto);
        assert_eq!(parse(Some("auto")).unwrap(), Mode::Auto);
        assert_eq!(parse(Some("off")).unwrap(), Mode::Off);
        assert_eq!(parse(Some("on")).unwrap(), Mode::On);
        for bad in ["", "ON", "true", "1", " on", "graph"] {
            assert!(parse(Some(bad)).is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn admits_default_stack_attention_and_rejects_unqualified_variants() {
        assert!(admit(Profile::SplitDecode, KvDtype::Bf16).is_ok());
        assert!(admit(Profile::Exact, KvDtype::Bf16).is_ok());
        assert!(admit(Profile::SplitDecode, KvDtype::Fp8).is_err());
        for profile in [
            Profile::Online,
            Profile::OnlineAudit,
            Profile::WarpFp64,
            Profile::UnrolledFp64,
            Profile::StagedFp64,
        ] {
            assert!(admit(profile, KvDtype::Bf16).is_err(), "{profile:?}");
        }
    }

    #[test]
    fn same_session_replays_and_another_session_updates() {
        let first = Binding {
            state: 0x7000_0000,
            state_bytes: 4096,
            capacity: 8192,
        };
        let moved = Binding {
            state: 0x7100_0000,
            ..first
        };
        let resized = Binding {
            capacity: 4096,
            ..first
        };
        assert_eq!(action(None, first), Action::Capture);
        assert_eq!(action(Some(first), first), Action::Replay);
        assert_eq!(action(Some(first), moved), Action::Update);
        assert_eq!(action(Some(first), resized), Action::Update);
    }

    #[test]
    fn counters_separate_captured_launches_from_replays() {
        let mut counters = Counters::default();
        for step in [
            Action::Capture,
            Action::Replay,
            Action::Replay,
            Action::Update,
        ] {
            counters.record(step);
        }
        assert_eq!(
            (counters.captures, counters.replays, counters.launches),
            (2, 2, 4)
        );
    }

    #[test]
    fn ingress_is_token_then_past_little_endian() {
        let bytes = ingress_bytes(0x0102_0304, 5).unwrap();
        assert_eq!(bytes, [4, 3, 2, 1, 5, 0, 0, 0]);
        assert_eq!(PAST_OFFSET as usize * 2, INGRESS_BYTES);
        assert!(ingress_bytes(0, usize::MAX).is_err());
    }
}
