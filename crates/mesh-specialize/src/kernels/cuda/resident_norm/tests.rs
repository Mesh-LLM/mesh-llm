use super::extents::{
    MAX_ELEMENTS, matrix_extents, row_ids, validate_add_extents, validate_matrix_buffer,
    validate_matrix_pair,
};
use super::row_selection::{Bf16RowRange, RowExtents, checked_pointer_end, validate_contexts};

#[test]
fn validates_norm_input_at_minimum_and_maximum_extents() {
    assert_eq!(matrix_extents(1, 1).unwrap(), (1, 2, 4));
    assert_eq!(
        validate_matrix_buffer(134_217_728, 2048, 32768).unwrap(),
        (MAX_ELEMENTS, 134_217_728, 268_435_456)
    );
}

#[test]
fn rejects_invalid_norm_shapes_and_input_byte_lengths() {
    assert!(matrix_extents(0, 1).is_err());
    assert!(matrix_extents(2049, 1).is_err());
    assert!(matrix_extents(1, 0).is_err());
    assert!(matrix_extents(1, 32769).is_err());
    assert!(validate_matrix_buffer(4, 1, 1).is_err());
    assert!(validate_matrix_pair(2, 4, 1, 1).is_err());
}

#[test]
fn validates_residual_add_even_extents_and_count_bounds() {
    assert_eq!(validate_add_extents(2, 2).unwrap(), (1, 2));
    assert_eq!(
        validate_add_extents(134_217_728, 134_217_728).unwrap(),
        (MAX_ELEMENTS, 134_217_728)
    );
    assert!(validate_add_extents(0, 0).is_err());
    assert!(validate_add_extents(2, 4).is_err());
    assert!(validate_add_extents(3, 3).is_err());
    assert!(validate_add_extents(134_217_730, 134_217_730).is_err());
}

#[test]
fn selects_nonzero_rows_when_source_exceeds_launch_limit() {
    let range = Bf16RowRange {
        source_rows: 4096,
        first_row: 2048,
        rows: 2048,
    };

    let selected = RowExtents::new(4096 * 6, range, 3).unwrap();

    assert_eq!(selected.pointer(0x1000).unwrap(), 0x4000);
    assert_eq!((selected.rows, selected.width), (2048, 3));
    assert_eq!((selected.bf16_bytes, selected.fp32_bytes), (12_288, 24_576));
}

#[test]
fn selects_last_row_when_only_bf16_alignment_is_available() {
    let range = Bf16RowRange {
        source_rows: 3,
        first_row: 2,
        rows: 1,
    };

    let selected = RowExtents::new(18, range, 3).unwrap();

    assert_eq!(selected.pointer(0x1002).unwrap(), 0x100e);
    assert_eq!((selected.bf16_bytes, selected.fp32_bytes), (6, 12));
}

#[test]
fn rejects_selection_when_full_source_extent_differs() {
    let range = Bf16RowRange {
        source_rows: 4,
        first_row: 1,
        rows: 2,
    };

    let results = [12, 23, 25, 30].map(|bytes| RowExtents::new(bytes, range, 3));

    assert!(results.into_iter().all(|result| result.is_err()));
}

#[test]
fn rejects_selection_when_rows_are_empty_too_many_or_outside_source() {
    let ranges = [
        (4096, 0, 0),
        (4096, 0, 2049),
        (4096, 4096, 1),
        (4096, 4095, 2),
        (0, 0, 1),
    ];

    let results = ranges.map(|(source_rows, first_row, rows)| {
        let range = Bf16RowRange {
            source_rows,
            first_row,
            rows,
        };
        RowExtents::new(source_rows * 2, range, 1)
    });

    assert!(results.into_iter().all(|result| result.is_err()));
}

#[test]
fn rejects_selection_when_row_addition_overflows() {
    let range = Bf16RowRange {
        source_rows: usize::MAX,
        first_row: usize::MAX,
        rows: 1,
    };

    let result = RowExtents::new(usize::MAX, range, 1);

    assert!(result.is_err());
}

#[test]
fn rejects_selection_when_source_byte_multiplication_overflows() {
    let range = Bf16RowRange {
        source_rows: usize::MAX / 2 + 1,
        first_row: 0,
        rows: 1,
    };

    let result = RowExtents::new(usize::MAX, range, 1);

    assert!(result.is_err());
}

#[test]
fn rejects_selection_when_full_source_device_end_overflows() {
    let range = Bf16RowRange {
        source_rows: 2,
        first_row: 0,
        rows: 1,
    };
    let selected = RowExtents::new(4, range, 1).unwrap();

    let result = selected.pointer(u64::MAX - 3);

    assert!(result.is_err());
}

#[test]
fn rejects_selection_when_offset_device_address_would_overflow() {
    let range = Bf16RowRange {
        source_rows: 2,
        first_row: 1,
        rows: 1,
    };
    let selected = RowExtents::new(4, range, 1).unwrap();

    let result = selected.pointer(u64::MAX - 1);

    assert!(result.is_err());
}

#[test]
fn rejects_selection_when_source_is_null_or_misaligned() {
    let range = Bf16RowRange {
        source_rows: 1,
        first_row: 0,
        rows: 1,
    };
    let selected = RowExtents::new(2, range, 1).unwrap();

    let results = [0, 0x1001].map(|pointer| selected.pointer(pointer));

    assert!(results.into_iter().all(|result| result.is_err()));
}

#[test]
fn rejects_scratch_pointer_when_scalar_alignment_is_missing() {
    let pointer = 0x1002;

    let result = checked_pointer_end(pointer, 4, 4);

    assert!(result.is_err());
}

#[test]
fn accepts_contexts_when_every_identity_matches() {
    let identities = (true, true, true);

    let result = validate_contexts(identities.0, identities.1, identities.2);

    assert!(result.is_ok());
}

#[test]
fn rejects_contexts_when_any_owner_identity_differs() {
    let identities = [
        (false, true, true),
        (true, false, true),
        (true, true, false),
    ];

    let results = identities.map(|(norm, module, source)| validate_contexts(norm, module, source));

    assert!(results.into_iter().all(|result| result.is_err()));
}

#[test]
fn row_map_is_local_when_selecting_nonzero_source_rows() {
    let range = Bf16RowRange {
        source_rows: 10,
        first_row: 7,
        rows: 3,
    };

    let ids = row_ids(range.rows).unwrap();

    assert_eq!(ids, [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]);
}
