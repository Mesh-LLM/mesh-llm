use super::{
    CacheAccess, FormatError, Reader, SessionPlan, SessionScope, SessionVFormat, VStorage, Writer,
};
use crate::kernels::kv_dtype::KvDtype;

const BF16_READERS: &[Reader] = &[
    Reader::PromptBf16,
    Reader::PromptPipelinedBf16,
    Reader::PromptTiledBf16,
    Reader::CausalBf16,
    Reader::CausalBf16Position,
    Reader::OnlineBf16,
    Reader::SplitBf16,
    Reader::SplitBf16Position,
    Reader::SplitDecodeBf16,
    Reader::SplitDecodeBf16Position,
    Reader::SplitFineBf16,
    Reader::SplitFineBf16Position,
    Reader::SplitFineBf16V2,
    Reader::SplitFineBf16V2Position,
    Reader::SplitFineBf16Qcache,
    Reader::SplitFineBf16QcachePosition,
    Reader::SplitFineBf16Mma,
    Reader::SplitFineBf16MmaPosition,
    Reader::StagedValuesFp64,
    Reader::WarpFp64,
    Reader::UnrolledFp64,
];
const FP8_READERS: &[Reader] = &[
    Reader::Fp8Codec,
    Reader::SplitFp8,
    Reader::SplitFp8Position,
    Reader::SplitDecodeFp8,
    Reader::SplitDecodeFp8Position,
    Reader::SplitFineFp8,
    Reader::SplitFineFp8Position,
    Reader::SplitFineFp8V2,
    Reader::SplitFineFp8V2Position,
];

impl SessionVFormat {
    /// `MESH_SPECIALIZE_KV_V_FP16=on` makes the stream-forward target cache FP16 V; the
    /// draft caches (`NativeDraft`, `Bf16Draft`) stay BF16, and the legacy resident forward,
    /// whose readers are all BF16, is rejected.
    #[cfg(target_os = "linux")]
    pub(crate) fn continuation(
        scope: SessionScope,
        kv_dtype: KvDtype,
    ) -> Result<Self, FormatError> {
        match (super::stream_fp16::selected()?, scope) {
            (true, SessionScope::StreamForward) => Self::stream_fp16(kv_dtype),
            (true, SessionScope::ResidentForward) => Err(FormatError::UnsupportedSession(scope)),
            _ => Self::new_continuation(VStorage::current()?, scope, kv_dtype),
        }
    }

    /// The stream FP16-V contract: exactly `stream_fp16::ACCESSES`. FP8 KV is rejected.
    #[cfg(any(test, target_os = "linux"))]
    fn stream_fp16(kv_dtype: KvDtype) -> Result<Self, FormatError> {
        Self::new(
            VStorage::Fp16,
            SessionPlan {
                scope: SessionScope::StreamForward,
                kv_dtype,
                accesses: &super::stream_fp16::ACCESSES,
            },
        )
    }

    /// The format of a target session's state: the stream contract under
    /// `MESH_SPECIALIZE_KV_V_FP16=on`, the resident continuation otherwise (same storage).
    #[cfg(target_os = "linux")]
    pub(crate) fn target(kv_dtype: KvDtype) -> Result<Self, FormatError> {
        let scope = if super::stream_fp16::selected()? {
            SessionScope::StreamForward
        } else {
            SessionScope::ResidentForward
        };
        Self::continuation(scope, kv_dtype)
    }

    fn new_continuation(
        storage: VStorage,
        scope: SessionScope,
        kv_dtype: KvDtype,
    ) -> Result<Self, FormatError> {
        let mut accesses = vec![
            CacheAccess::Write(Writer::AppendBf16),
            CacheAccess::Write(Writer::AppendBf16Position),
        ];
        accesses.extend(BF16_READERS.iter().copied().map(CacheAccess::Read));
        match kv_dtype {
            KvDtype::Bf16 => {}
            KvDtype::Fp8 => {
                accesses.extend([
                    CacheAccess::Write(Writer::Fp8Encode),
                    CacheAccess::Write(Writer::Fp8Decode),
                    CacheAccess::Write(Writer::Fp8Append),
                    CacheAccess::Write(Writer::Fp8AppendPosition),
                ]);
                accesses.extend(FP8_READERS.iter().copied().map(CacheAccess::Read));
            }
        }
        Self::new(
            storage,
            SessionPlan {
                scope,
                kv_dtype,
                accesses: &accesses,
            },
        )
    }
}

#[cfg(test)]
#[path = "continuation/tests.rs"]
mod tests;
