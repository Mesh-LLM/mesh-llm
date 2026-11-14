use std::{ffi::OsString, fmt};

use super::{CacheAccess, SessionScope, VStorage};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FormatError {
    InvalidSelector(OsString),
    NonUnicodeSelector,
    /// `MESH_SPECIALIZE_KV_V_FP16` was neither `off` nor `on`.
    InvalidStreamSelector(String),
    Fp8Conflict,
    IncompleteAccessList,
    IncompatibleAccess {
        storage: VStorage,
        access: CacheAccess,
    },
    UnsupportedSession(SessionScope),
    UnboundAccess(CacheAccess),
    KvDtypeMismatch,
    Fp8AccessRequiresCodes(CacheAccess),
    StateMismatch {
        destination: VStorage,
        source: VStorage,
    },
}

impl fmt::Display for FormatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSelector(value) => write!(
                formatter,
                "{} must be bf16 or fp16, found {value:?}",
                super::ENV
            ),
            Self::NonUnicodeSelector => {
                write!(formatter, "{} must be Unicode bf16 or fp16", super::ENV)
            }
            Self::InvalidStreamSelector(value) => write!(
                formatter,
                "{} must be off or on, found {value:?}",
                super::stream_fp16::ENV
            ),
            Self::Fp8Conflict => write!(
                formatter,
                "{}=fp16 requires MESH_SPECIALIZE_KV_DTYPE=bf16; FP8 codecs require BF16 input and scratch",
                super::ENV
            ),
            Self::IncompleteAccessList => {
                formatter.write_str("session requires explicit KV writer and reader entries")
            }
            Self::IncompatibleAccess { storage, access } => write!(
                formatter,
                "{}={} is incompatible with {}; its V contract is {}",
                super::ENV,
                storage.name(),
                access.entry(),
                access.storage().name()
            ),
            Self::UnsupportedSession(scope) => write!(
                formatter,
                "{}=fp16 cannot construct {scope:?}: this batch supplies only an eager prompt-only reader; compatible continuation readers and writers are required",
                super::ENV
            ),
            Self::UnboundAccess(access) => write!(
                formatter,
                "{} was not bound by the session V-format contract",
                access.entry()
            ),
            Self::KvDtypeMismatch => {
                formatter.write_str("cannot copy KV state across BF16 and FP8 cache encodings")
            }
            Self::Fp8AccessRequiresCodes(access) => write!(
                formatter,
                "{} requires MESH_SPECIALIZE_KV_DTYPE=fp8",
                access.entry()
            ),
            Self::StateMismatch {
                destination,
                source,
            } => write!(
                formatter,
                "cannot copy KV state from V={} into V={}",
                source.name(),
                destination.name()
            ),
        }
    }
}

impl std::error::Error for FormatError {}
