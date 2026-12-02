use super::{Choices, FC_K64, FC_VECTOR, FC_WIDE, Fc, KV_PAIR, Kv};
use std::ffi::OsStr;

#[test]
fn explicit_window_keeps_window_schedules() {
    let choices = Choices::parse(Some(OsStr::new("window")), Some(OsStr::new("window"))).unwrap();
    assert_eq!(
        choices,
        Choices {
            fc: Fc::Window,
            kv: Kv::Window
        }
    );
    for tokens in [1, 2, 4, 5, 6, 127, 128, 129, 2047, 2048] {
        let fc = choices.fc_launch(tokens).unwrap();
        assert_eq!(
            fc.entry,
            if tokens == 1 {
                "native_mtp_q8_sliced_k_fc_c4"
            } else {
                "native_mtp_q8_sliced_k_fc_c8"
            }
        );
        assert_eq!(
            fc.grid,
            [320, u32::try_from(tokens.div_ceil(5)).unwrap(), 1]
        );
        assert_eq!(choices.kv_launch(tokens).unwrap(), None);
    }
}

#[test]
fn opt_in_entries_preserve_final_one_to_five_rows() {
    let baseline = Choices::WINDOW;
    let enabled =
        Choices::parse(Some(OsStr::new("r64t128")), Some(OsStr::new("c128-pair"))).unwrap();
    for tokens in 1..=5 {
        assert_eq!(
            enabled.fc_launch(tokens).unwrap(),
            baseline.fc_launch(tokens).unwrap()
        );
        assert_eq!(enabled.kv_launch(tokens).unwrap(), None);
    }
}

#[test]
fn independent_options_change_only_their_projection() {
    let fc = Choices::parse(Some(OsStr::new("r64t128")), Some(OsStr::new("window"))).unwrap();
    let kv = Choices::parse(None, Some(OsStr::new("c128-pair"))).unwrap();
    for tokens in [6, 127, 128, 129, 255, 256, 257, 2047, 2048] {
        assert_eq!(fc.fc_launch(tokens).unwrap().entry, FC_WIDE);
        assert_eq!(
            fc.fc_launch(tokens).unwrap().grid,
            [80, u32::try_from(tokens.div_ceil(128)).unwrap(), 1]
        );
        assert_eq!(fc.kv_launch(tokens).unwrap(), None);
        assert_ne!(kv.fc_launch(tokens).unwrap().entry, FC_WIDE);
        let pair = kv.kv_launch(tokens).unwrap().unwrap();
        assert_eq!(pair.entry, KV_PAIR);
        assert_eq!(
            pair.grid,
            [64, u32::try_from(tokens.div_ceil(128)).unwrap(), 1]
        );
    }
}

#[test]
fn named_schedules_match_their_selector_values() {
    assert_eq!(
        Choices::parse(Some(OsStr::new("window")), Some(OsStr::new("window"))).unwrap(),
        Choices::WINDOW
    );
    assert_eq!(
        Choices::parse(Some(OsStr::new("r64t128")), Some(OsStr::new("c128-pair"))).unwrap(),
        Choices::WIDE
    );
}

#[test]
fn k64_fc_selection_preserves_window_kv_and_small_rows() {
    let baseline = Choices::WINDOW;
    let candidate =
        Choices::parse(Some(OsStr::new("r64t128-k64")), Some(OsStr::new("window"))).unwrap();
    assert_eq!(candidate.fc, Fc::R64T128K64);
    for tokens in 1..=2048 {
        // When resolving every admitted token extent.
        let launch = candidate.fc_launch(tokens).unwrap();
        // Then small rows retain their entry, wide rows cover exactly ceil(T/128)
        // tiles, and no K/V pair is selected.
        if tokens <= 5 {
            assert_eq!(launch, baseline.fc_launch(tokens).unwrap());
        } else {
            assert_eq!(launch.entry, FC_K64);
            assert_eq!(
                launch.grid,
                [80, u32::try_from(tokens.div_ceil(128)).unwrap(), 1]
            );
        }
        assert_eq!(candidate.kv_launch(tokens).unwrap(), None);
    }
}

#[test]
fn k64_fc_selection_retains_explicit_kv_choice() {
    // Given a K/V opt-in independently combined with the new FC schedule.
    let kv = Choices::parse(None, Some(OsStr::new("c128-pair"))).unwrap();
    let candidate = Choices::parse(
        Some(OsStr::new("r64t128-k64")),
        Some(OsStr::new("c128-pair")),
    )
    .unwrap();
    // When resolving small, full and partial token tiles.
    for tokens in [1, 5, 6, 127, 128, 129, 2047, 2048] {
        // Then FC selection cannot override the explicit K/V contract.
        assert_eq!(
            candidate.kv_launch(tokens).unwrap(),
            kv.kv_launch(tokens).unwrap()
        );
    }
    for tokens in [0, 2049, usize::MAX] {
        assert!(candidate.fc_launch(tokens).is_err());
    }
}

#[test]
fn malformed_values_fail_even_without_wide_rows() {
    for word in ["", "on", "off", "WINDOW", " r64t128", "c128-pair "] {
        assert!(Choices::parse(Some(OsStr::new(word)), None).is_err());
        assert!(Choices::parse(None, Some(OsStr::new(word))).is_err());
    }
}

#[test]
fn vector_fc_only_changes_the_measured_full_chunk_and_preserves_kv() {
    // Given an explicit vector opt-in and independent paired KV selection.
    let baseline =
        Choices::parse(Some(OsStr::new("window")), Some(OsStr::new("c128-pair"))).unwrap();
    let candidate = Choices::parse(
        Some(OsStr::new("vector-2048")),
        Some(OsStr::new("c128-pair")),
    )
    .unwrap();
    // When resolving every admitted row count, then unmeasured tails retain C4/C8.
    for tokens in 1..=2048 {
        let launch = candidate.fc_launch(tokens).unwrap();
        if tokens == 2048 {
            assert_eq!(launch.entry, FC_VECTOR);
            assert_eq!(launch.grid, [80, 16, 1]);
        } else {
            assert_eq!(launch, baseline.fc_launch(tokens).unwrap());
        }
        assert_eq!(
            candidate.kv_launch(tokens).unwrap(),
            baseline.kv_launch(tokens).unwrap()
        );
    }
    for tokens in [0, 2049, usize::MAX] {
        assert!(candidate.fc_launch(tokens).is_err());
    }
}

#[test]
fn empty_and_oversized_row_counts_fail() {
    let choices = Choices::parse(None, None).unwrap();
    for tokens in [0, 2049, usize::MAX] {
        assert!(choices.fc_launch(tokens).is_err());
        assert!(choices.kv_launch(tokens).is_err());
    }
}

#[test]
fn absent_selectors_default_to_mma_for_both_projections() {
    let choices = Choices::parse(None, None).unwrap();
    assert_eq!(
        choices,
        Choices {
            fc: Fc::Mma,
            kv: Kv::Mma
        }
    );
    assert_eq!(
        choices,
        Choices::parse(Some(OsStr::new("mma")), Some(OsStr::new("mma"))).unwrap()
    );
}

#[test]
fn paired_kv_mma_selects_only_prefill_mma_shapes() {
    let choice = Choices::parse(None, None).unwrap();
    for (tokens, expected) in [
        (4, None),
        (85, None),
        (86, Some(1)),
        (129, Some(2)),
        (2048, Some(16)),
    ] {
        assert_eq!(
            choice
                .kv_launch(tokens)
                .unwrap()
                .map(|launch| (launch.entry, launch.grid)),
            expected.map(|tiles| ("native_mtp_q8_kv_mma", [32, tiles, 1]))
        );
    }
}

#[test]
fn mma_selection_covers_whole_chunks_without_changing_small_rows_or_kv() {
    // Given the default FC selector against the explicit window control.
    let baseline = Choices::WINDOW;
    let candidate = Choices::parse(Some(OsStr::new("mma")), Some(OsStr::new("window"))).unwrap();
    // When resolving all admitted token counts.
    for tokens in 1..=2048 {
        let launch = candidate.fc_launch(tokens).unwrap();
        // Then the NInfer wide threshold admits full and partial 128-row tiles.
        if tokens > 48 {
            assert_eq!(launch.entry, super::FC_MMA);
            assert_eq!(
                launch.grid,
                [80, u32::try_from(tokens.div_ceil(128)).unwrap(), 1]
            );
        } else {
            assert_eq!(launch, baseline.fc_launch(tokens).unwrap());
        }
        assert_eq!(candidate.kv_launch(tokens).unwrap(), None);
    }
    assert!(candidate.fc_launch(0).is_err());
    assert!(candidate.fc_launch(2049).is_err());
}

#[cfg(unix)]
#[test]
fn non_unicode_options_fail_at_the_boundary() {
    use std::os::unix::ffi::OsStrExt;
    let word = OsStr::from_bytes(&[0xff]);
    assert!(Choices::parse(Some(word), None).is_err());
    assert!(Choices::parse(None, Some(word)).is_err());
}
