use super::{BASELINE_DYNAMIC, BASELINE_STATIC, CANDIDATE, K, cases};
use crate::fp8_add_k17408_loads_first_reference::{self as reference, fixtures as source};

#[test]
fn signed_scales_and_last_column_match_literal_cycle() {
    // Given: signed-tail fixtures span the fixed widths and include both signs and zeros.
    let fixtures = cases().expect("valid fixed fixtures");
    let signed: Vec<_> = fixtures
        .iter()
        .filter(|fixture| fixture.name.starts_with("signed-final-phase"))
        .collect();
    let cycle = [0x4020, 0x3fc0, 0x3f00, 0x3f00];
    // When: inspect their exact reference outputs and final-K-column operands.
    // Then: each literal output follows the signed-scale cycle from the final column.
    assert_eq!(
        signed
            .iter()
            .map(|fixture| fixture.rows())
            .collect::<Vec<_>>(),
        [1, 2, 3, 15, 16, 17, 31, 32, 33, 65, 128]
    );
    for fixture in signed {
        assert_eq!(fixture.input[K - 1], 0x4000);
        for row in 0..fixture.rows() {
            let last_column = row * K + K - 1;
            assert_eq!(
                fixture.weight[last_column],
                if row % 2 == 0 { 0x38 } else { 0xb8 }
            );
        }
        assert_eq!(
            fixture.expected,
            (0..fixture.rows())
                .map(|row| cycle[row % 4])
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn cancellation_preserves_schedule_loss_and_fp64_diagnostic() {
    // Given: the four phase cancellation fixture is explicitly padded to sixteen rows.
    let fixture = cases()
        .expect("valid fixed fixtures")
        .into_iter()
        .find(|fixture| {
            fixture
                .name
                .starts_with("same-chain-four-phase-cancellation")
        })
        .expect("cancellation fixture");
    // When: compute the independent sequential FP64 diagnostic.
    let diagnostic = reference::oracle(fixture.inputs()).expect("finite cancellation fixture");
    // Then: scheduled BF16 is 1.0 while FP64 retains 2.0, with neutral padded rows.
    assert_eq!(fixture.expected[0], 0x3f80);
    assert_eq!(diagnostic[0], 0x4000);
    assert_eq!(&fixture.expected[1..], &[0; 15]);
    assert!(fixture.weight[K..].iter().all(|&code| code == 0));
    assert_eq!(&fixture.scale[1..], &[0; 15]);
    assert_eq!(&fixture.residual[1..], &[0; 15]);
}

#[test]
fn residual_rounding_keeps_original_rows_and_one_round_bits() {
    // Given: the three source rows are extended only by initialized neutral rows.
    let fixture = cases()
        .expect("valid fixed fixtures")
        .into_iter()
        .find(|fixture| {
            fixture
                .name
                .starts_with("residual-ties-and-premature-projection-rounding")
        })
        .expect("residual fixture");
    let original = source::residual_rounding();
    // When: compare fixture source rows and the reference's fused epilogue output.
    let exact = reference::exact(fixture.inputs()).expect("finite residual fixture");
    // Then: source arithmetic is unchanged and literal one-round results are retained.
    assert_eq!(&fixture.input, &original.input);
    assert_eq!(&fixture.weight[..3 * K], &original.weight);
    assert_eq!(&fixture.scale[..3], &original.scale);
    assert_eq!(&fixture.residual[..3], &original.residual);
    assert_eq!(&exact.bf16[..3], &[0x4000, 0x4002, 0x3b80]);
    assert_eq!(&fixture.expected[..3], &[0x4000, 0x4002, 0x3b80]);
    assert!(fixture.weight[3 * K..].iter().all(|&code| code == 0));
}

#[test]
fn odd_and_tail_rows_use_dynamic_control_without_static_launch() {
    // Given: requested fixture widths include aligned and non-aligned row counts.
    let fixtures = cases().expect("valid fixed fixtures");
    // When: determine the control and fixed-K candidate entries.
    // Then: static control is admitted exactly for N divisible by sixteen.
    assert_eq!(CANDIDATE, "fp8_a16_linear_add_decode_k17408_loads_first");
    for fixture in fixtures {
        let expected = if fixture.rows() % 16 == 0 {
            BASELINE_STATIC
        } else {
            BASELINE_DYNAMIC
        };
        assert_eq!(fixture.control_entry, expected);
    }
}
