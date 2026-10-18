use super::*;

#[test]
fn physical_widths_preserve_payload_caps_and_legacy_layout() {
    let two = Layout::new().unwrap();
    let five = Layout::for_width(Width::Five).unwrap();
    assert_eq!(
        (
            two.offsets.len(),
            two.stride,
            two.bytes + Width::Two.poison_bytes()
        ),
        (10, 3419648, 164192256)
    );
    assert_eq!(
        Width::Five.sizes(),
        &[
            3145728, 61440, 40960, 40960, 102400, 480, 960, 61440, 61440, 122880, 102400
        ]
    );
    assert_eq!(Width::Five.words(), &[4, 2, 4, 4, 2, 2, 4, 2, 2, 4, 2]);
    assert_eq!((five.stride, five.bytes), (3744256, 179724288));
    assert_eq!(five.bytes + Width::Five.poison_bytes(), 179847168);
    assert!(five.bytes + Width::Five.poison_bytes() < LIMIT);
    assert_eq!(Width::Five.capacity(), 111);
    assert_eq!(
        Width::Five.record_sizes(),
        [3145728, 61440, 40960, 960, 122880, 102400]
    );
}

#[test]
fn unsupported_physical_widths_are_invalid() {
    let results = [0, 1, 3, 4, 6, usize::MAX].map(Width::from_rows);
    assert!(results.iter().all(Result::is_err));
}

#[test]
fn n5_requires_192_ordered_boundaries_and_rejects_each_omission() {
    for missing in 0..192 {
        let mut sequence = Sequence::new(Width::Five);
        assert_eq!(sequence.ordinal(), 0);
        let result = (0..192)
            .filter(|&boundary| boundary != missing)
            .try_for_each(|boundary| {
                sequence.accept(boundary / 4, Width::Five.phases()[boundary % 4])
            })
            .and_then(|()| sequence.complete());
        assert!(result.is_err(), "missing {missing}");
    }
    let mut sequence = Sequence::new(Width::Five);
    for ordinal in 0..48 {
        for &phase in Width::Five.phases() {
            sequence.accept(ordinal, phase).unwrap();
        }
    }
    assert!(sequence.complete().is_ok());
    assert_eq!(sequence.ordinal(), 47);
    assert!(sequence.accept(48, Phase::Pre).is_err());
}

#[test]
fn projected_boundary_rejects_duplicate_wrong_ordinal_and_reordering() {
    for observed in [
        (0, Phase::Pre),
        (1, Phase::Projected),
        (0, Phase::Inputs),
        (0, Phase::Readout),
    ] {
        let mut sequence = Sequence::new(Width::Five);
        sequence.accept(0, Phase::Pre).unwrap();
        assert!(sequence.accept(observed.0, observed.1).is_err());
    }
    let mut sequence = Sequence::new(Width::Five);
    sequence.accept(0, Phase::Pre).unwrap();
    sequence.accept(0, Phase::Projected).unwrap();
    assert!(sequence.accept(0, Phase::Projected).is_err());
}

#[test]
fn early_source_binds_address_rows_extent_owner_and_fused_m1_rejection() {
    let source = projected::Source {
        width: Width::Five,
        arena: Span {
            start: 256,
            bytes: 102400,
        },
        projected: Span {
            start: 256,
            bytes: 102400,
        },
    };
    assert!(source.validate((256, 5, false)).is_ok());
    for observed in [
        (512, 5, false),
        (256, 2, false),
        (256, 1, true),
        (256, 5, true),
    ] {
        assert!(source.validate(observed).is_err());
    }
    for span in [
        Span {
            start: 256,
            bytes: 102398,
        },
        Span {
            start: 512,
            bytes: 102400,
        },
    ] {
        let invalid = projected::Source {
            projected: span,
            ..source
        };
        assert!(invalid.validate((span.start, 5, false)).is_err());
    }
}

#[test]
fn n5_early_plane_requires_every_row_written_and_finite() {
    let layout = Layout::for_width(Width::Five).unwrap();
    let mut bytes = vec![255; layout.stride];
    for (&offset, &size) in layout.offsets.iter().zip(layout.width.sizes()) {
        bytes[offset..offset + size].fill(0);
    }
    assert!(layout.check_layer(&bytes).is_ok());
    for row in 0..5 {
        let offset = layout.offsets[10] + row * 20480;
        bytes[offset..offset + 2].copy_from_slice(&0x7fc0_u16.to_le_bytes());
        assert!(layout.check_layer(&bytes).is_err());
        bytes[offset..offset + 2].fill(0);
    }
    assert!(layout.check_layer(&bytes[..layout.stride - 1]).is_err());
}
