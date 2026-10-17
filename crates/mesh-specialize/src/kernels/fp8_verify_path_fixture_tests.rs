use super::*;

#[test]
fn independent_decode_ignores_changed_unused_capacity() -> Result<()> {
    let mut fixture = Fixture::new(2, 15)?;
    let original_hashes = fixture.hashes();
    let before = oracle::stage(fixture.input(), fixture.shape)?;
    fixture.change_poison();
    let after = oracle::stage(fixture.input(), fixture.shape)?;
    let changed_hashes = fixture.hashes();
    assert_eq!(original_hashes["q_bf16"], changed_hashes["q_bf16"]);
    assert_ne!(original_hashes["k_codes"], changed_hashes["k_codes"]);
    assert_eq!(before.k, after.k);
    assert_eq!(before.v, after.v);
    Ok(())
}

#[test]
fn partial_validation_distinguishes_causal_boundaries_and_tile_widths() -> Result<()> {
    let shape = oracle::Shape {
        rows: 5,
        past: 28,
        capacity: CAPACITY,
        scale: 0.0625,
    };
    for tile in [16, 32] {
        let mut records = vec![0.0; shape.rows * 24 * SLOTS * 258];
        for (index, record) in records.as_chunks_mut::<258>().0.iter_mut().enumerate() {
            let row = index / (24 * SLOTS);
            let slot = index % SLOTS;
            let visible = slot * tile <= shape.past + row && slot < 33_usize.div_ceil(tile);
            record[0] = if visible { 0.0 } else { f32::NEG_INFINITY };
            record[1] = if visible { 1.0 } else { 0.0 };
        }
        validate_partial(&records, shape, tile)?;
        assert!(validate_partial(&records, shape, 48 - tile).is_err());
        records[84 * 258 + 2] = 1.0;
        assert!(validate_partial(&records, shape, tile).is_err());
    }
    Ok(())
}

#[test]
fn poisoned_active_record_is_rejected() {
    let shape = oracle::Shape {
        rows: 2,
        past: 31,
        capacity: CAPACITY,
        scale: 0.0625,
    };
    let records = vec![f32::NAN; 2 * 24 * SLOTS * 258];
    assert!(validate_partial(&records, shape, 16).is_err());
    assert!(validate_partial(&records, shape, 32).is_err());
}

#[test]
fn fixture_launch_extents_cover_live_prefix_without_decoding_poison() -> Result<()> {
    let fixture = Fixture::new(5, 32767)?;
    let rows = fixture.live_rows();
    assert!(rows <= crate::kernels::kv_dtype::MAX_LAUNCH_ROWS);
    assert_eq!(fixture.k[..rows * 256].len(), (32767 + 5) * 4 * 256);
    assert!(fixture.k[rows * 256..].iter().all(|code| code & 127 == 127));
    assert!(
        fixture.ks[..rows]
            .iter()
            .all(|scale| *scale > 0 && *scale < 0x7c00)
    );
    assert!(Fixture::new(5, CAPACITY).is_err());
    Ok(())
}

#[test]
fn decoded_check_rejects_missing_live_write_after_rearm() -> Result<()> {
    let expected: &[u16] = &[0x3f80, 0];
    let mut data = words(&[0x3f80, 0, 0x7fc1][..]);
    validate_decoded(&data, expected)?;

    data[..4].copy_from_slice(&destination_poison(4));
    data[..2].copy_from_slice(&expected[0].to_le_bytes());

    assert!(validate_decoded(&data, expected).is_err());
    assert_eq!(&data[4..], &0x7fc1_u16.to_le_bytes());
    Ok(())
}

#[test]
fn decoded_check_rejects_live_corruption_before_redecode() -> Result<()> {
    let expected: &[u16] = &[0x3f80, 0];
    let mut data = words(&[0x3f80, 0, 0x7fc1][..]);
    validate_decoded(&data, expected)?;

    data[0] ^= 1;

    assert!(validate_decoded(&data, expected).is_err());
    Ok(())
}

#[test]
fn decoded_check_rejects_unused_capacity_corruption() {
    let expected: &[u16] = &[0x3f80, 0];
    let data = words(&[0x3f80, 0, 0][..]);

    let check = validate_decoded(&data, expected);

    assert!(check.is_err());
}

#[test]
fn status_check_rejects_missing_zero_write_after_rearm() -> Result<()> {
    let mut data = vec![0; 8];
    validate_status(&data)?;

    data.copy_from_slice(&destination_poison(8));
    data[..4].fill(0);

    assert!(validate_status(&data).is_err());
    Ok(())
}

#[test]
fn destination_poison_cannot_pass_as_finite_attention_values() {
    let data = destination_poison(4);

    let raw = f32::from_le_bytes(data.as_slice().try_into().unwrap());
    let bits = u16::from_le_bytes(data[..2].try_into().unwrap());

    assert!(raw.is_nan());
    assert!(crate::entry_reference::bf16_to_f32(bits).is_nan());
}
