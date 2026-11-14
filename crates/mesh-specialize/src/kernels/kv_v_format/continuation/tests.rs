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
        Err(FormatError::Fp8Conflict)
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
