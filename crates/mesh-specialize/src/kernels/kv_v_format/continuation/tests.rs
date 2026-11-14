use super::*;

#[test]
fn continuation_rejects_fp16_before_an_allocation_can_receive_a_format() {
    for scope in [
        SessionScope::StreamForward,
        SessionScope::ResidentForward,
        SessionScope::NativeDraft,
        SessionScope::Bf16Draft,
        SessionScope::DecodeGraph,
        SessionScope::VerifyGraph,
        SessionScope::Diagnostics,
    ] {
        let result = SessionVFormat::new_continuation(VStorage::Fp16, scope, KvDtype::Bf16);
        assert!(result.is_err());
    }
}

#[test]
fn bf16_continuation_binds_every_dense_reader_and_rejects_compressed_entries() {
    let format = SessionVFormat::new_continuation(
        VStorage::Bf16,
        SessionScope::ResidentForward,
        KvDtype::Bf16,
    )
    .unwrap();
    for &reader in BF16_READERS {
        assert_eq!(
            format.entry(CacheAccess::Read(reader)).unwrap(),
            CacheAccess::Read(reader).entry()
        );
    }
    for &reader in FP8_READERS {
        assert!(format.entry(CacheAccess::Read(reader)).is_err());
    }
}

#[test]
fn compressed_continuation_binds_scratch_and_code_readers_without_changing_v_storage() {
    let format =
        SessionVFormat::new_continuation(VStorage::Bf16, SessionScope::StreamForward, KvDtype::Fp8)
            .unwrap();
    for &reader in BF16_READERS.iter().chain(FP8_READERS) {
        assert!(format.entry(CacheAccess::Read(reader)).is_ok());
    }
    assert_eq!(format.storage(), VStorage::Bf16);
}

#[test]
fn forked_continuation_keeps_encoding_and_dispatch_bindings() {
    let source =
        SessionVFormat::new_continuation(VStorage::Bf16, SessionScope::StreamForward, KvDtype::Fp8)
            .unwrap();
    let fork = source.clone();
    assert_eq!(fork, source);
    assert!(fork.ensure_same_storage(&source).is_ok());
    assert_eq!(
        fork.entry(CacheAccess::Read(Reader::SplitFineFp8V2Position))
            .unwrap(),
        "attention_split_fine_fp8_v2_position"
    );
}

#[test]
fn stream_fp16_binds_only_its_readers_and_rejects_fp8_and_bf16_entries() {
    let format = SessionVFormat::stream_fp16(KvDtype::Bf16).unwrap();
    assert_eq!(format.storage(), VStorage::Fp16);
    for access in crate::kernels::kv_v_format::stream_fp16::ACCESSES {
        assert_eq!(format.entry(access).unwrap(), access.entry());
    }
    for &reader in BF16_READERS {
        assert!(format.entry(CacheAccess::Read(reader)).is_err());
    }
    assert!(
        format
            .entry(CacheAccess::Write(Writer::AppendBf16Position))
            .is_err()
    );
    assert_eq!(
        SessionVFormat::stream_fp16(KvDtype::Fp8),
        Err(FormatError::StreamFp16Fp8)
    );
    // The BF16 default and an FP16 stream state never exchange bytes.
    let bf16 = SessionVFormat::new_continuation(
        VStorage::Bf16,
        SessionScope::StreamForward,
        KvDtype::Bf16,
    )
    .unwrap();
    assert!(format.ensure_same_storage(&bf16).is_err());
}

#[test]
fn stream_scope_still_rejects_fp16_with_a_partial_access_set() {
    let partial = &crate::kernels::kv_v_format::stream_fp16::ACCESSES[..4];
    let result = SessionVFormat::new(
        VStorage::Fp16,
        SessionPlan {
            scope: SessionScope::StreamForward,
            kv_dtype: KvDtype::Bf16,
            accesses: partial,
        },
    );
    assert_eq!(
        result,
        Err(FormatError::UnsupportedSession(SessionScope::StreamForward))
    );
}

/// The parity-bench startup path under `MESH_SPECIALIZE_KV_V_FP16=on`: `Model::new` (selector
/// check), the target `ResidentState`, and the stream forward all construct; the stream binds
/// its FP16 entries.
#[test]
fn kv_v_fp16_stream_request_starts_when_the_resident_model_is_also_built() {
    // `Model::new` and `ResidentState::new` both call `target`.
    let state = SessionVFormat::target_with(true, VStorage::Bf16, KvDtype::Bf16).unwrap();
    // `StreamForward::new`.
    let stream = SessionVFormat::continuation_with(
        true,
        VStorage::Bf16,
        SessionScope::StreamForward,
        KvDtype::Bf16,
    )
    .unwrap();
    assert!(stream.ensure_same_storage(&state).is_ok());
    for access in crate::kernels::kv_v_format::stream_fp16::ACCESSES {
        assert_eq!(state.entry(access).unwrap(), access.entry());
    }
    // Drafts keep their own BF16 caches.
    for scope in [SessionScope::NativeDraft, SessionScope::Bf16Draft] {
        let draft =
            SessionVFormat::continuation_with(true, VStorage::Bf16, scope, KvDtype::Bf16).unwrap();
        assert!(draft.entry(CacheAccess::Write(Writer::AppendBf16)).is_ok());
    }
}

/// A resident forward executing on the FP16 target state fails at its first KV binding
/// (`resident_attention_core::{run, run_prompt, append_kv}` resolve these through
/// `ResidentState::cache_entry`), and the message names the selector in use.
#[test]
fn kv_v_fp16_resident_forward_fails_when_it_binds_a_kv_entry() {
    let state = SessionVFormat::target_with(true, VStorage::Bf16, KvDtype::Bf16).unwrap();
    let resident = [
        CacheAccess::Write(Writer::AppendBf16),
        CacheAccess::Write(Writer::AppendBf16Position),
        CacheAccess::Read(Reader::PromptBf16),
        CacheAccess::Read(Reader::CausalBf16),
        CacheAccess::Read(Reader::SplitDecodeBf16),
        CacheAccess::Read(Reader::SplitFineBf16V2),
        CacheAccess::Read(Reader::StagedValuesFp64),
        CacheAccess::Read(Reader::OnlineBf16),
    ];
    for access in resident {
        let error = state.entry(access).unwrap_err();
        assert_eq!(error, FormatError::StreamFp16Reader(access));
        let text = error.to_string();
        assert!(text.starts_with("MESH_SPECIALIZE_KV_V_FP16=on"), "{text}");
        assert!(!text.contains("PROMPT_V_STORAGE"), "{text}");
    }
    // An explicit resident target contract is still rejected, naming the same selector.
    let explicit = SessionVFormat::continuation_with(
        true,
        VStorage::Bf16,
        SessionScope::ResidentForward,
        KvDtype::Bf16,
    )
    .unwrap_err();
    assert_eq!(
        explicit,
        FormatError::StreamFp16Scope(SessionScope::ResidentForward)
    );
    assert!(
        explicit
            .to_string()
            .starts_with("MESH_SPECIALIZE_KV_V_FP16=on")
    );
    // FP8 KV with the selector on fails at startup with the right selector named.
    let fp8 = SessionVFormat::target_with(true, VStorage::Bf16, KvDtype::Fp8).unwrap_err();
    assert!(fp8.to_string().starts_with("MESH_SPECIALIZE_KV_V_FP16=on"));
}

#[test]
fn kv_v_fp16_off_keeps_the_resident_contract() {
    let state = SessionVFormat::target_with(false, VStorage::Bf16, KvDtype::Bf16).unwrap();
    assert_eq!(state.storage(), VStorage::Bf16);
    assert!(state.entry(CacheAccess::Write(Writer::AppendBf16)).is_ok());
    assert_eq!(
        state.entry(CacheAccess::Write(Writer::AppendFp16Guarded)),
        Err(FormatError::UnboundAccess(CacheAccess::Write(
            Writer::AppendFp16Guarded
        )))
    );
}
