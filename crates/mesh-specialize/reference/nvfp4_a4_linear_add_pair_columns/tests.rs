use super::{Error, Inputs, Shape, codec, epilogue, fixtures, logical, native_scale_offset};

#[test]
fn separate_rounding_when_product_cancels_signed_residual() {
    let accumulator = f32::from_bits(0x3f80_0001);
    let factor = f32::from_bits(0x3f7f_fffe);
    let residual = 0xbf80;
    let result = epilogue(accumulator, factor, residual);
    assert_eq!(result, 0);
    assert_eq!(codec::bf16_rne(accumulator.mul_add(factor, -1.0)), 0xa880);
}

#[test]
fn factor_multiplies_when_not_reciprocal() {
    let result = epilogue(4.0, 0.25, 0xbf00);
    assert_eq!(result, 0x3f00);
}

#[test]
fn bf16_ties_round_even_when_residual_is_signed() {
    let result = [epilogue(1.0, 1.0, 0x3b80), epilogue(-1.0, 1.0, 0xbb80)];
    assert_eq!(result, [0x3f80, 0xbf80]);
}

#[test]
fn native_offsets_match_when_crossing_row_and_group_blocks() {
    let cases = [
        (0, 0, 512, 0),
        (31, 3, 512, 499),
        (32, 0, 512, 4),
        (63, 7, 512, 1015),
        (64, 4, 512, 520),
        (127, 31, 512, 4095),
        (128, 0, 512, 4096),
        (255, 31, 512, 8191),
        (128, 1087, 17408, 278019),
    ];
    let result: Vec<_> = cases
        .iter()
        .map(|&(r, g, k, _)| native_scale_offset(r, g, k))
        .collect();
    assert_eq!(result, cases.map(|(_, _, _, offset)| offset));
}

#[test]
fn signed_nonuniform_g16_products_match_when_native_scales_are_packed_independently() {
    for k in [512, 17408] {
        for m in fixtures::TAIL_ROWS {
            let fixture = fixtures::sparse(m, 256, k);
            let inputs = fixture.inputs();
            let result = [
                logical(inputs, [m - 1, 31]).unwrap(),
                logical(inputs, [m - 1, 128]).unwrap(),
            ];
            assert_eq!(result, [-9.0, 18.0]);
        }
    }
}

#[test]
fn full_epilogue_matches_when_signed_dot_and_factor_are_combined() {
    let fixture = fixtures::sparse(127, 256, 17408);
    let result = [
        super::output_at(fixture.inputs(), [126, 31]).unwrap(),
        super::output_at(fixture.inputs(), [126, 128]).unwrap(),
    ];
    assert_eq!(result, [0xc030, 0x4080]);
}

#[test]
fn live_rows_only_change_when_epilogue_runs_exactly_in_place() {
    for m in fixtures::TAIL_ROWS {
        let shape = Shape { m, n: 128, k: 512 };
        let mut residual = vec![0xbf00; m * 128 + 128];
        let accumulators = vec![4.0; m * 128];
        super::finish_in_place(shape, 0.25, &accumulators, &mut residual).unwrap();
        assert!(residual[..m * 128].iter().all(|&bits| bits == 0x3f00));
        assert!(residual[m * 128..].iter().all(|&bits| bits == 0xbf00));
    }
}

#[test]
fn rejects_extents_when_shape_or_buffers_cannot_cover_live_output() {
    let fixture = fixtures::sparse(1, 128, 512);
    let valid = fixture.inputs();
    for shape in [
        Shape {
            m: 0,
            ..valid.shape
        },
        Shape {
            n: 127,
            ..valid.shape
        },
        Shape {
            k: 256,
            ..valid.shape
        },
        Shape {
            k: 513,
            ..valid.shape
        },
        Shape {
            m: usize::MAX,
            ..valid.shape
        },
    ] {
        assert_eq!(
            logical(Inputs { shape, ..valid }, [0, 0]),
            Err(Error::Extent)
        );
    }
    for bad in [
        Inputs {
            a: &valid.a[..255],
            ..valid
        },
        Inputs { w: &[], ..valid },
        Inputs { sa: &[], ..valid },
        Inputs { sw: &[], ..valid },
        Inputs {
            residual: &[],
            ..valid
        },
    ] {
        assert_eq!(logical(bad, [0, 0]), Err(Error::Extent));
    }
    assert_eq!(logical(valid, [1, 0]), Err(Error::Extent));
}

#[test]
fn rejects_nonfinite_when_factor_or_scale_is_invalid() {
    let mut fixture = fixtures::sparse(1, 128, 512);
    for factor in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(
            logical(
                Inputs {
                    factor,
                    ..fixture.inputs()
                },
                [0, 0]
            ),
            Err(Error::Nonfinite)
        );
    }
    fixture.sw[0] = 0xff;
    assert_eq!(logical(fixture.inputs(), [0, 0]), Err(Error::Nonfinite));
}
