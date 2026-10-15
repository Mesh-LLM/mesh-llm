use super::{fixture::{Fixture, Kind, Shape}, oracle, report};

#[test]
fn g32_boundary_when_adjacent_groups_have_different_signed_scales() {
    // Given
    let fixture = Fixture::new(Shape::Fc, Kind::Boundaries).expect("fixture");
    let input = fixture.input(8).expect("input");
    let parent = crate::native_mtp_q8_fc_r64t128_reference::Parent::new(&fixture.codes, &fixture.scales).expect("parent");
    // When
    let actual = crate::native_mtp_q8_fc_r64t128_reference::run(&parent, &input, &[0]).expect("reference");
    // Then
    assert_eq!(actual.output_bf16[0], oracle::expected(&fixture, 0, 0).expect("analytic"));
    let mut wrong = Fixture::new(Shape::Fc, Kind::Boundaries).expect("fixture");
    wrong.scales.swap(0, 1);
    let parent = crate::native_mtp_q8_fc_r64t128_reference::Parent::new(&wrong.codes, &wrong.scales).expect("parent");
    let mutated = crate::native_mtp_q8_fc_r64t128_reference::run(&parent, &input[..10240], &[0]).expect("reference");
    assert_ne!(mutated.output_bf16[0], actual.output_bf16[0]);
}

#[test]
fn parent_offsets_when_decoy_rows_have_distinct_signatures() {
    // Given
    let fixture = Fixture::new(Shape::Kv, Kind::Boundaries).expect("fixture");
    // When
    let expected = [0, 1024, 6143, 6144, 7168, 13311, 13312].map(|row|
        oracle::expected(&fixture, 4, row).expect("analytic"));
    // Then
    assert_ne!(expected[3], expected[0]);
    assert_ne!(expected[3], expected[1]);
    assert_ne!(expected[3], expected[2]);
    assert_ne!(expected[6], expected[4]);
    assert_ne!(expected[6], expected[5]);
    assert_ne!(expected[3], expected[6]);
    assert_eq!(oracle::crosscheck(&fixture).expect("independent full-parent run"), 4096);
}

#[test]
fn rne_when_signed_results_land_on_even_and_odd_ties() {
    // Given
    let fixture = Fixture::new(Shape::Fc, Kind::Ties).expect("fixture");
    // When
    let words = [(4, 0), (4, 1), (5, 0), (5, 1)].map(|(token, row)|
        oracle::expected(&fixture, token, row).expect("analytic"));
    // Then
    assert_eq!(words, [0x3f80, 0x3f82, 0xbf80, 0xbf82]);
    assert_eq!(oracle::crosscheck(&fixture).expect("independent run"), 64);
}

#[test]
fn admission_when_parent_input_or_scale_boundary_is_malformed() {
    // Given
    let mut fixture = Fixture::new(Shape::Fc, Kind::Ties).expect("fixture");
    let mut input = fixture.input(1).expect("input");
    // When
    let empty = fixture.admit(&[]);
    let short = fixture.admit(&input[..input.len() - 1]);
    let oversized = fixture.input(2049);
    input[0] = 0x7fc1;
    let nonfinite = fixture.admit(&input);
    input[0] = 0x3fc0;
    let outside_domain = fixture.admit(&input);
    input[0] = 0;
    fixture.scales[0] = 0x7c00;
    let scale = fixture.admit(&input);
    fixture.scales[0] = 0;
    fixture.codes.truncate(fixture.codes.len() - 1);
    let parent = fixture.admit(&input);
    // Then
    assert!(empty.is_err() && short.is_err() && oversized.is_err());
    assert!(nonfinite.is_err() && outside_domain.is_err() && scale.is_err() && parent.is_err());
}

#[test]
fn full_plane_check_when_last_live_word_or_guard_is_corrupted() {
    // Given
    let mut words = vec![report::GUARD; 2 * report::GUARD_WORDS + 2];
    words[report::GUARD_WORDS..report::GUARD_WORDS + 2].copy_from_slice(&[0x3f80, 0x7fc1]);
    words[0] = 0;
    // When
    let result = report::output(&report::bytes(&words), &[0x3f80, 0x4000], 2);
    // Then
    assert_eq!(result["all_passed"], false);
    assert_eq!(result["mismatches"], 1);
    assert_eq!(result["guard_mismatches"], 1);
    assert_eq!(result["nonfinite_or_poisoned_words"], 1);
    assert_eq!(result["first_mismatch"]["row"], 1);
}

#[test]
fn admission_when_kv_parent_planes_are_pre_offset_rejects_them() {
    // Given
    let mut fixture = Fixture::new(Shape::Kv, Kind::Ties).expect("fixture");
    let input = fixture.input(1).expect("input");
    fixture.scales = fixture.scales[6144 * 160..].to_vec();
    // When
    let sliced = fixture.admit(&input);
    // Then
    assert!(sliced.is_err());
}
