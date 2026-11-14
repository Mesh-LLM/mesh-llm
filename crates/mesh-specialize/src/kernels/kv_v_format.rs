//! Private, immutable session V interpretation. A u16 address is not a dtype.
//!
//! Parent integration must construct this before state allocation or append,
//! carry it through forks and recovery, and bind every dispatch to its access list.
//! The only FP16 scope supplied by this batch is an explicit prompt-only session.

use std::ffi::OsStr;

#[cfg(target_os = "linux")]
use std::sync::OnceLock;

use super::kv_dtype::KvDtype;

pub(crate) mod access;
mod continuation;
mod error;
pub(crate) mod stream_fp16;

pub(crate) use access::{CacheAccess, Reader, Writer};
pub(crate) use error::FormatError;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_PROMPT_V_STORAGE";
#[cfg(test)]
pub(crate) const APPEND_ENTRY: &str = "attention_kv_append_v_fp16";
#[cfg(test)]
pub(crate) const PROMPT_ENTRY: &str = "attention_prompt_v_fp16";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum VStorage {
    #[default]
    Bf16,
    Fp16,
}

impl VStorage {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
        }
    }

    pub(crate) fn parse(value: Option<&OsStr>) -> Result<Self, FormatError> {
        match value {
            None => Ok(Self::Bf16),
            Some(value) => match value.to_str() {
                Some("bf16") => Ok(Self::Bf16),
                Some("fp16") => Ok(Self::Fp16),
                Some(_) => Err(FormatError::InvalidSelector(value.to_owned())),
                None => Err(FormatError::NonUnicodeSelector),
            },
        }
    }

    /// Process-fixed, including malformed input. No invalid value becomes a default.
    #[cfg(target_os = "linux")]
    pub(crate) fn current() -> Result<Self, FormatError> {
        static VALUE: OnceLock<Result<VStorage, FormatError>> = OnceLock::new();
        VALUE
            .get_or_init(|| Self::parse(std::env::var_os(ENV).as_deref()))
            .clone()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SessionScope {
    /// No decode, verify, draft, graph, or BF16 diagnostic path may follow prefill.
    #[cfg(test)]
    PromptOnly,
    StreamForward,
    ResidentForward,
    NativeDraft,
    Bf16Draft,
    #[cfg(test)]
    DecodeGraph,
    #[cfg(test)]
    VerifyGraph,
    #[cfg(test)]
    Diagnostics,
}

pub(crate) struct SessionPlan<'a> {
    pub(crate) scope: SessionScope,
    pub(crate) kv_dtype: KvDtype,
    /// Every reachable writer/reader, including tails, audits and position entries.
    pub(crate) accesses: &'a [CacheAccess],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SessionVFormat {
    storage: VStorage,
    kv_dtype: KvDtype,
    scope: SessionScope,
    accesses: Box<[CacheAccess]>,
}

impl SessionVFormat {
    /// Checks the complete session, never only the first prompt launch.
    pub(crate) fn new(storage: VStorage, plan: SessionPlan<'_>) -> Result<Self, FormatError> {
        match (storage, plan.kv_dtype) {
            (VStorage::Fp16, KvDtype::Fp8) => return Err(FormatError::Fp8Conflict),
            (VStorage::Bf16, KvDtype::Bf16 | KvDtype::Fp8) | (VStorage::Fp16, KvDtype::Bf16) => {}
        }
        if !plan
            .accesses
            .iter()
            .any(|access| matches!(access, CacheAccess::Write(_)))
            || !plan
                .accesses
                .iter()
                .any(|access| matches!(access, CacheAccess::Read(_)))
        {
            return Err(FormatError::IncompleteAccessList);
        }
        for &access in plan.accesses {
            if access.storage() != storage {
                return Err(FormatError::IncompatibleAccess { storage, access });
            }
            if access.requires_fp8() && plan.kv_dtype != KvDtype::Fp8 {
                return Err(FormatError::Fp8AccessRequiresCodes(access));
            }
        }
        match storage {
            VStorage::Bf16 => {}
            VStorage::Fp16 => match plan.scope {
                #[cfg(test)]
                SessionScope::PromptOnly => {}
                #[cfg(test)]
                SessionScope::DecodeGraph
                | SessionScope::VerifyGraph
                | SessionScope::Diagnostics => {
                    return Err(FormatError::UnsupportedSession(plan.scope));
                }
                // Admitted only with every stream FP16 writer/reader (`stream_fp16::ACCESSES`).
                SessionScope::StreamForward
                    if stream_fp16::ACCESSES
                        .iter()
                        .all(|access| plan.accesses.contains(access)) => {}
                SessionScope::StreamForward
                | SessionScope::ResidentForward
                | SessionScope::NativeDraft
                | SessionScope::Bf16Draft => {
                    return Err(FormatError::UnsupportedSession(plan.scope));
                }
            },
        }
        Ok(Self {
            storage,
            kv_dtype: plan.kv_dtype,
            scope: plan.scope,
            accesses: plan.accesses.into(),
        })
    }

    #[cfg(test)]
    pub(crate) const fn storage(&self) -> VStorage {
        self.storage
    }

    /// Dispatch may resolve only entries admitted when the session was constructed.
    pub(crate) fn entry(&self, access: CacheAccess) -> Result<&'static str, FormatError> {
        if self.accesses.contains(&access) {
            Ok(access.entry())
        } else if self.storage == VStorage::Fp16 && self.scope == SessionScope::StreamForward {
            Err(FormatError::StreamFp16Reader(access))
        } else {
            Err(FormatError::UnboundAccess(access))
        }
    }

    /// Forks keep this contract; equal buffer sizes do not admit cross-format restores.
    pub(crate) fn ensure_same_storage(&self, source: &Self) -> Result<(), FormatError> {
        if self.kv_dtype != source.kv_dtype {
            return Err(FormatError::KvDtypeMismatch);
        }
        if self.storage == source.storage {
            Ok(())
        } else {
            Err(FormatError::StateMismatch {
                destination: self.storage,
                source: source.storage,
            })
        }
    }
}

#[cfg(test)]
mod tests;
