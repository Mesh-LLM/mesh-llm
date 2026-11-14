//! Closed inventory of existing dtype-sensitive entries, plus this private pair.

use super::VStorage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Writer {
    AppendBf16,
    AppendBf16Position,
    #[cfg(test)]
    AppendFp16,
    /// `MESH_SPECIALIZE_KV_V_FP16=on`: FP16 V with the inexact-conversion counter.
    AppendFp16Guarded,
    AppendFp16GuardedPosition,
    Fp8Encode,
    Fp8Decode,
    Fp8Append,
    Fp8AppendPosition,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reader {
    PromptBf16,
    PromptPipelinedBf16,
    PromptTiledBf16,
    #[cfg(test)]
    PromptFp16,
    /// `MESH_SPECIALIZE_KV_V_FP16=on` stream readers: tiled prompt and lane-parallel split.
    PromptTiledVf16,
    SplitFineVf16V2,
    SplitFineVf16V2Position,
    SplitFineVf16Mma,
    SplitFineVf16MmaPosition,
    CausalBf16,
    CausalBf16Position,
    OnlineBf16,
    SplitBf16,
    SplitBf16Position,
    SplitDecodeBf16,
    SplitDecodeBf16Position,
    SplitFineBf16,
    SplitFineBf16Position,
    SplitFineBf16V2,
    SplitFineBf16V2Position,
    SplitFineBf16Qcache,
    SplitFineBf16QcachePosition,
    SplitFineBf16Mma,
    SplitFineBf16MmaPosition,
    StagedValuesFp64,
    WarpFp64,
    UnrolledFp64,
    Fp8Codec,
    SplitFp8,
    SplitFp8Position,
    SplitDecodeFp8,
    SplitDecodeFp8Position,
    SplitFineFp8,
    SplitFineFp8Position,
    SplitFineFp8V2,
    SplitFineFp8V2Position,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CacheAccess {
    Write(Writer),
    Read(Reader),
}

impl CacheAccess {
    pub(crate) const fn requires_fp8(self) -> bool {
        matches!(
            self,
            Self::Write(
                Writer::Fp8Encode
                    | Writer::Fp8Decode
                    | Writer::Fp8Append
                    | Writer::Fp8AppendPosition
            ) | Self::Read(
                Reader::Fp8Codec
                    | Reader::SplitFp8
                    | Reader::SplitFp8Position
                    | Reader::SplitDecodeFp8
                    | Reader::SplitDecodeFp8Position
                    | Reader::SplitFineFp8
                    | Reader::SplitFineFp8Position
                    | Reader::SplitFineFp8V2
                    | Reader::SplitFineFp8V2Position
            )
        )
    }

    pub(crate) const fn storage(self) -> VStorage {
        match self {
            #[cfg(test)]
            Self::Write(Writer::AppendFp16) | Self::Read(Reader::PromptFp16) => VStorage::Fp16,
            Self::Write(Writer::AppendFp16Guarded | Writer::AppendFp16GuardedPosition)
            | Self::Read(
                Reader::PromptTiledVf16
                | Reader::SplitFineVf16V2
                | Reader::SplitFineVf16V2Position
                | Reader::SplitFineVf16Mma
                | Reader::SplitFineVf16MmaPosition,
            ) => VStorage::Fp16,
            Self::Write(
                Writer::AppendBf16
                | Writer::AppendBf16Position
                | Writer::Fp8Encode
                | Writer::Fp8Decode
                | Writer::Fp8Append
                | Writer::Fp8AppendPosition,
            )
            | Self::Read(
                Reader::PromptBf16
                | Reader::PromptPipelinedBf16
                | Reader::PromptTiledBf16
                | Reader::CausalBf16
                | Reader::CausalBf16Position
                | Reader::OnlineBf16
                | Reader::SplitBf16
                | Reader::SplitBf16Position
                | Reader::SplitDecodeBf16
                | Reader::SplitDecodeBf16Position
                | Reader::SplitFineBf16
                | Reader::SplitFineBf16Position
                | Reader::SplitFineBf16V2
                | Reader::SplitFineBf16V2Position
                | Reader::SplitFineBf16Qcache
                | Reader::SplitFineBf16QcachePosition
                | Reader::SplitFineBf16Mma
                | Reader::SplitFineBf16MmaPosition
                | Reader::StagedValuesFp64
                | Reader::WarpFp64
                | Reader::UnrolledFp64
                | Reader::Fp8Codec
                | Reader::SplitFp8
                | Reader::SplitFp8Position
                | Reader::SplitDecodeFp8
                | Reader::SplitDecodeFp8Position
                | Reader::SplitFineFp8
                | Reader::SplitFineFp8Position
                | Reader::SplitFineFp8V2
                | Reader::SplitFineFp8V2Position,
            ) => VStorage::Bf16,
        }
    }

    pub(crate) const fn entry(self) -> &'static str {
        match self {
            Self::Write(writer) => match writer {
                Writer::AppendBf16 => "attention_kv_append",
                Writer::AppendBf16Position => "attention_kv_append_position",
                #[cfg(test)]
                Writer::AppendFp16 => super::APPEND_ENTRY,
                Writer::AppendFp16Guarded => super::stream_fp16::APPEND[0],
                Writer::AppendFp16GuardedPosition => super::stream_fp16::APPEND[1],
                Writer::Fp8Encode => "kv_fp8_encode_bf16_width256",
                Writer::Fp8Decode => "kv_fp8_decode_bf16_width256",
                Writer::Fp8Append => "attention_kv_append_fp8",
                Writer::Fp8AppendPosition => "attention_kv_append_fp8_position",
            },
            Self::Read(reader) => match reader {
                Reader::PromptBf16 => "attention_prompt_bf16",
                Reader::PromptPipelinedBf16 => "attention_prompt_bf16_pipelined",
                Reader::PromptTiledBf16 => "attention_prompt_bf16_tiled",
                #[cfg(test)]
                Reader::PromptFp16 => super::PROMPT_ENTRY,
                Reader::PromptTiledVf16 => super::stream_fp16::PROMPT,
                Reader::SplitFineVf16V2 => super::stream_fp16::SPLIT[0],
                Reader::SplitFineVf16V2Position => super::stream_fp16::SPLIT[1],
                Reader::SplitFineVf16Mma => super::stream_fp16::MMA[0],
                Reader::SplitFineVf16MmaPosition => super::stream_fp16::MMA[1],
                Reader::CausalBf16 => "causal_attention_bf16",
                Reader::CausalBf16Position => "causal_attention_bf16_position",
                Reader::OnlineBf16 => "attention_online_bf16",
                Reader::SplitBf16 => "attention_split_bf16",
                Reader::SplitBf16Position => "attention_split_bf16_position",
                Reader::SplitDecodeBf16 => "attention_split_decode_bf16",
                Reader::SplitDecodeBf16Position => "attention_split_decode_bf16_position",
                Reader::SplitFineBf16 => "attention_split_fine_bf16",
                Reader::SplitFineBf16Position => "attention_split_fine_bf16_position",
                Reader::SplitFineBf16V2 => "attention_split_fine_bf16_v2",
                Reader::SplitFineBf16V2Position => "attention_split_fine_bf16_v2_position",
                Reader::SplitFineBf16Qcache => "attention_split_fine_bf16_v2_qcache",
                Reader::SplitFineBf16QcachePosition => {
                    "attention_split_fine_bf16_v2_qcache_position"
                }
                Reader::SplitFineBf16Mma => "attention_split_fine_bf16_mma",
                Reader::SplitFineBf16MmaPosition => "attention_split_fine_bf16_mma_position",
                Reader::StagedValuesFp64 => "attention_staged_values_fp64",
                Reader::WarpFp64 => "causal_attention_warp_fp64",
                Reader::UnrolledFp64 => "causal_attention_unrolled_fp64",
                Reader::Fp8Codec => "kv_fp8_encode_bf16_width256",
                Reader::SplitFp8 => "attention_split_fp8",
                Reader::SplitFp8Position => "attention_split_fp8_position",
                Reader::SplitDecodeFp8 => "attention_split_decode_fp8",
                Reader::SplitDecodeFp8Position => "attention_split_decode_fp8_position",
                Reader::SplitFineFp8 => "attention_split_fine_fp8",
                Reader::SplitFineFp8Position => "attention_split_fine_fp8_position",
                Reader::SplitFineFp8V2 => "attention_split_fine_fp8_v2",
                Reader::SplitFineFp8V2Position => "attention_split_fine_fp8_v2_position",
            },
        }
    }
}
