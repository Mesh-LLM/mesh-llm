use std::ffi::OsStr;

use super::*;

const FP16_PAIR: [CacheAccess; 2] = [
    CacheAccess::Write(Writer::AppendFp16),
    CacheAccess::Read(Reader::PromptFp16),
];
const BF16_PAIR: [CacheAccess; 2] = [
    CacheAccess::Write(Writer::AppendBf16),
    CacheAccess::Read(Reader::PromptBf16),
];

fn plan(accesses: &[CacheAccess]) -> SessionPlan<'_> {
    SessionPlan {
        scope: SessionScope::PromptOnly,
        kv_dtype: KvDtype::Bf16,
        accesses,
    }
}

#[test]
fn default_preserves_legacy_entries_when_selector_is_absent() {
    let storage = VStorage::parse(None).unwrap();

    let session = SessionVFormat::new(storage, plan(&BF16_PAIR)).unwrap();

    assert_eq!(session.storage(), VStorage::Bf16);
    assert_eq!(
        session
            .entry(CacheAccess::Write(Writer::AppendBf16))
            .unwrap(),
        "attention_kv_append"
    );
    assert_eq!(
        session
            .entry(CacheAccess::Read(Reader::PromptBf16))
            .unwrap(),
        "attention_prompt_bf16"
    );
}

#[test]
fn selector_rejects_malformed_values_when_explicit() {
    for input in [
        "",
        "FP16",
        " fp16",
        "fp16 ",
        "half",
        "auto",
        "on",
        "bf16|fp16",
    ] {
        let result = VStorage::parse(Some(OsStr::new(input)));
        assert!(
            matches!(result, Err(FormatError::InvalidSelector(_))),
            "{input:?}"
        );
    }
}

#[test]
#[cfg(unix)]
fn selector_rejects_non_unicode_when_environment_is_malformed() {
    use std::os::unix::ffi::OsStrExt;
    let input = OsStr::from_bytes(&[0xff]);

    let result = VStorage::parse(Some(input));

    assert_eq!(result, Err(FormatError::NonUnicodeSelector));
}

#[test]
fn prompt_pair_is_bound_when_fp16_is_explicit() {
    let storage = VStorage::parse(Some(OsStr::new("fp16"))).unwrap();

    let session = SessionVFormat::new(storage, plan(&FP16_PAIR)).unwrap();

    assert_eq!(
        session
            .entry(CacheAccess::Write(Writer::AppendFp16))
            .unwrap(),
        "attention_kv_append_v_fp16"
    );
    assert_eq!(
        session
            .entry(CacheAccess::Read(Reader::PromptFp16))
            .unwrap(),
        "attention_prompt_v_fp16"
    );
    assert!(
        session
            .entry(CacheAccess::Read(Reader::CausalBf16))
            .is_err()
    );
}

#[test]
fn construction_rejects_every_bf16_reader_when_v_is_fp16() {
    for reader in [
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
        Reader::Fp8Codec,
        Reader::SplitFp8,
        Reader::SplitFp8Position,
        Reader::SplitDecodeFp8,
        Reader::SplitDecodeFp8Position,
        Reader::SplitFineFp8,
        Reader::SplitFineFp8Position,
        Reader::SplitFineFp8V2,
        Reader::SplitFineFp8V2Position,
    ] {
        let access = CacheAccess::Read(reader);
        let accesses = [FP16_PAIR[0], FP16_PAIR[1], access];

        let result = SessionVFormat::new(VStorage::Fp16, plan(&accesses));

        assert_eq!(
            result,
            Err(FormatError::IncompatibleAccess {
                storage: VStorage::Fp16,
                access
            })
        );
    }
}

#[test]
fn construction_rejects_every_legacy_writer_when_v_is_fp16() {
    for writer in [
        Writer::AppendBf16,
        Writer::AppendBf16Position,
        Writer::Fp8Encode,
        Writer::Fp8Decode,
        Writer::Fp8Append,
        Writer::Fp8AppendPosition,
    ] {
        let access = CacheAccess::Write(writer);
        let accesses = [access, FP16_PAIR[1]];

        let result = SessionVFormat::new(VStorage::Fp16, plan(&accesses));

        assert_eq!(
            result,
            Err(FormatError::IncompatibleAccess {
                storage: VStorage::Fp16,
                access
            })
        );
    }
}

#[test]
fn construction_rejects_continuation_even_when_only_prompt_accesses_are_declared() {
    for scope in [
        SessionScope::StreamForward,
        SessionScope::ResidentForward,
        SessionScope::NativeDraft,
        SessionScope::Bf16Draft,
        SessionScope::DecodeGraph,
        SessionScope::VerifyGraph,
        SessionScope::Diagnostics,
    ] {
        let requested = SessionPlan {
            scope,
            ..plan(&FP16_PAIR)
        };

        let result = SessionVFormat::new(VStorage::Fp16, requested);

        assert_eq!(result, Err(FormatError::UnsupportedSession(scope)));
    }
}

#[test]
fn construction_rejects_fp8_when_fp16_v_is_requested() {
    let requested = SessionPlan {
        kv_dtype: KvDtype::Fp8,
        ..plan(&FP16_PAIR)
    };

    let result = SessionVFormat::new(VStorage::Fp16, requested);

    assert_eq!(result, Err(FormatError::Fp8Conflict));
}

#[test]
fn construction_rejects_fp16_readers_when_storage_remains_bf16() {
    let accesses = [BF16_PAIR[0], FP16_PAIR[1]];

    let result = SessionVFormat::new(VStorage::Bf16, plan(&accesses));

    assert_eq!(
        result,
        Err(FormatError::IncompatibleAccess {
            storage: VStorage::Bf16,
            access: FP16_PAIR[1],
        })
    );
}

#[test]
fn state_copy_rejects_same_sized_caches_when_formats_differ() {
    let destination = SessionVFormat::new(VStorage::Fp16, plan(&FP16_PAIR)).unwrap();
    let source = SessionVFormat::new(VStorage::Bf16, plan(&BF16_PAIR)).unwrap();

    let result = destination.ensure_same_storage(&source);

    assert_eq!(
        result,
        Err(FormatError::StateMismatch {
            destination: VStorage::Fp16,
            source: VStorage::Bf16
        })
    );
}

#[test]
fn construction_rejects_incomplete_inventory_when_a_side_is_missing() {
    for accesses in [&[][..], &FP16_PAIR[..1], &FP16_PAIR[1..]] {
        let result = SessionVFormat::new(VStorage::Fp16, plan(accesses));
        assert_eq!(result, Err(FormatError::IncompleteAccessList));
    }
}

#[test]
fn state_copy_rejects_compressed_cache_when_v_selector_matches() {
    let destination = SessionVFormat::new(VStorage::Bf16, plan(&BF16_PAIR)).unwrap();
    let requested = SessionPlan {
        kv_dtype: KvDtype::Fp8,
        ..plan(&BF16_PAIR)
    };
    let source = SessionVFormat::new(VStorage::Bf16, requested).unwrap();

    let result = destination.ensure_same_storage(&source);

    assert_eq!(result, Err(FormatError::KvDtypeMismatch));
}

#[test]
fn default_keeps_compressed_pipeline_when_fp8_is_selected() {
    let accesses = [
        CacheAccess::Write(Writer::Fp8Append),
        CacheAccess::Read(Reader::SplitDecodeFp8),
    ];
    let requested = SessionPlan {
        kv_dtype: KvDtype::Fp8,
        ..plan(&accesses)
    };

    let result = SessionVFormat::new(VStorage::Bf16, requested);

    assert!(result.is_ok());
}

#[test]
fn dense_cache_rejects_compressed_reader_when_access_expects_codes() {
    let access = CacheAccess::Read(Reader::SplitDecodeFp8);
    let accesses = [BF16_PAIR[0], access];

    let result = SessionVFormat::new(VStorage::Bf16, plan(&accesses));

    assert_eq!(result, Err(FormatError::Fp8AccessRequiresCodes(access)));
}
