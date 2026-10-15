use super::{Candidate, SLOTS, CAPACITY, fixture::{Fixture, Spec}, partial::validate_m1};

#[test]
fn neutral_validation_rejects_unwritten_channel_when_short_position_reuses_workspace() {
    let mut records = vec![0.0; 24 * SLOTS * 258];
    for (index, record) in records.chunks_exact_mut(258).enumerate() {
        record[0] = if index % SLOTS == 0 { 0.0 } else { f32::NEG_INFINITY };
        record[1] = if index % SLOTS == 0 { 1.0 } else { 0.0 };
    }
    records[258 + 257] = f32::NAN;
    let result = validate_m1(&records, 0);
    assert!(result.is_err());
}

#[test]
fn compressed_fixture_keeps_future_tail_invalid_when_prefix_is_admitted() {
    let spec = Spec { candidate: Candidate::Fp8, rows: 2, uniform: false };
    let fixture = Fixture::new(spec, 1).unwrap();
    let staged = crate::attention_split_fp8_v2_reference::stage(
        crate::attention_split_fp8_v2_reference::Inputs { q: &fixture.q,
            k: &fixture.codes_k, v: &fixture.codes_v, k_scale: &fixture.ks, v_scale: &fixture.vs },
        fixture.shape()).unwrap();
    assert_eq!(staged.k.len(), 3 * 4 * 256);
    assert!(fixture.codes_k[3 * 4 * 256..].iter().all(|code| *code == 0x7f));
    assert!(fixture.ks[3 * 4..].iter().all(|scale| *scale == 0x7c00));
    assert!(fixture.codes_v[..3 * 4 * 256].iter().any(|code| *code == 0x81));
}

#[test]
fn replay_extents_respect_admission_when_capacity_tail_is_tested() {
    let positions = Candidate::Fp8.positions(8);
    assert!(positions.iter().all(|past| *past > 0 && *past + 8 <= CAPACITY));
    assert!(positions.contains(&(CAPACITY - 8)));
    let plan = crate::kernels::decode_attention_plan::Plan::new(
        crate::kernels::decode_attention_plan::Kernel::V2,
        crate::kernels::decode_attention_plan::ReplayInterval {
            past: 0, capacity: CAPACITY, max_length: CAPACITY,
        }).unwrap();
    assert_eq!(plan.launch_plan().split_slots, SLOTS);
    assert_eq!(plan.active_splits(0).unwrap(), 1);
    assert_eq!(plan.active_splits(CAPACITY - 1).unwrap(), SLOTS);
}
