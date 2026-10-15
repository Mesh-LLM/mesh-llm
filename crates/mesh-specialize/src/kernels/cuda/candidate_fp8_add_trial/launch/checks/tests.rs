use super::{Readbacks, Uploads, inputs_unchanged};

fn inputs() -> (&'static [u8], &'static [u8], &'static [u8]) {
    (&[0x11, 0x22], &[0x33, 0x44], &[0x55, 0x66])
}

#[test]
fn accepts_changed_in_place_output_with_matching_residual_alias_readback() {
    let (input, weight, scale) = inputs();
    let original_residual = [0x10, 0x20, 0xa5];
    let actual_output = [0x30, 0x40, 0xa5];

    assert!(inputs_unchanged(
        Readbacks {
            input,
            weight,
            scale,
            residual: &actual_output,
            output: &actual_output,
        },
        Uploads {
            input,
            weight,
            scale,
            residual: &original_residual,
        },
        true,
    ));
}

#[test]
fn rejects_mutated_in_place_alias_readback() {
    let (input, weight, scale) = inputs();
    let original_residual = [0x10, 0x20, 0xa5];
    let actual_output = [0x30, 0x40, 0xa5];
    let residual_readback = [0x30, 0x41, 0xa5];

    assert!(!inputs_unchanged(
        Readbacks {
            input,
            weight,
            scale,
            residual: &residual_readback,
            output: &actual_output,
        },
        Uploads {
            input,
            weight,
            scale,
            residual: &original_residual,
        },
        true,
    ));
}

#[test]
fn accepts_unchanged_out_of_place_residual() {
    let (input, weight, scale) = inputs();
    let original_residual = [0x10, 0x20, 0xa5];
    let actual_output = [0x30, 0x40, 0xa5];

    assert!(inputs_unchanged(
        Readbacks {
            input,
            weight,
            scale,
            residual: &original_residual,
            output: &actual_output,
        },
        Uploads {
            input,
            weight,
            scale,
            residual: &original_residual,
        },
        false,
    ));
}

#[test]
fn rejects_mutated_out_of_place_residual() {
    let (input, weight, scale) = inputs();
    let original_residual = [0x10, 0x20, 0xa5];
    let mutated_residual = [0x10, 0x21, 0xa5];
    let actual_output = [0x30, 0x40, 0xa5];

    assert!(!inputs_unchanged(
        Readbacks {
            input,
            weight,
            scale,
            residual: &mutated_residual,
            output: &actual_output,
        },
        Uploads {
            input,
            weight,
            scale,
            residual: &original_residual,
        },
        false,
    ));
}
