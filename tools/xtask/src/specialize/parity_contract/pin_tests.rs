use super::{model::*, tests::fixture, validate};

#[test]
fn final_gate_rejects_wrong_reference_revision_and_model_even_when_pair_matches() {
    let (manifest, _) = fixture();
    assert!(validate::manifest(&manifest).is_ok());
    let mut other_reference = manifest.clone();
    other_reference
        .builds
        .get_mut(&Side::Ninfer)
        .unwrap()
        .source_revision = "other-revision".into();
    assert!(validate::manifest(&other_reference).is_err());
    let mut other_model = manifest;
    for build in other_model.builds.values_mut() {
        build.model_sha256 = "b".repeat(64);
    }
    assert!(validate::manifest(&other_model).is_err());
}
