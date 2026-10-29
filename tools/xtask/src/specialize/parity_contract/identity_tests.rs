use super::{
    collect,
    model::*,
    tests::{fixture, sample},
    validate,
};

fn collected(identity: SpeculativeIdentity) -> (Manifest, Vec<Sample>) {
    let (mut manifest, _) = fixture();
    manifest.speculative_identity = identity;
    let target = sample(&manifest.cells[0], Side::Ours, 0);
    let cell = manifest
        .cells
        .iter()
        .find(|c| c.key.profile == Profile::Bf16Mtp4 && c.key.input_tokens == 106)
        .unwrap();
    let mut speculative = sample(cell, Side::Ours, 0);
    speculative.measured.generated_token_ids[18] = 2;
    let mut nonce = [0; 16];
    getrandom::fill(&mut nonce).unwrap();
    let directory = std::env::temp_dir().join(format!("parity-identity-{}", hex::encode(nonce)));
    std::fs::create_dir(&directory).unwrap();
    for receipt in [
        &target.warmup,
        &target.measured,
        &speculative.warmup,
        &speculative.measured,
    ] {
        std::fs::write(
            directory.join(format!("{}.json", receipt.receipt_id)),
            serde_json::to_vec(receipt).unwrap(),
        )
        .unwrap();
    }
    let samples = collect::collect(&manifest, &directory).unwrap();
    std::fs::remove_dir_all(directory).unwrap();
    (manifest, samples)
}

#[test]
fn exact_rejects_collected_speculative_mismatch() {
    // Given joined receipts with a mismatch at index 18.
    let (manifest, samples) = collected(SpeculativeIdentity::Exact);
    let speculative = samples
        .iter()
        .find(|s| s.measured.resolved.mtp_depth > 0)
        .unwrap();
    let cell = manifest
        .cells
        .iter()
        .find(|c| c.key == speculative.measured.cell)
        .unwrap();
    // When checking the collector output in exact mode.
    let result = collect::validate_sample(speculative, cell, &manifest);
    // Then collection and gating reject the mismatch.
    assert!(result.is_err());
    assert!(validate(&manifest, &samples, &[]).is_err());
}

#[test]
fn quality_records_collected_divergence_and_report_mode() {
    // Given the same mismatch under the declared quality mode.
    let (manifest, samples) = collected(SpeculativeIdentity::Quality);
    let speculative = samples
        .iter()
        .find(|s| s.measured.resolved.mtp_depth > 0)
        .unwrap();
    // When validating the joined collector output.
    let report = validate(&manifest, &samples, &[]).unwrap();
    // Then both sample and report preserve the actual comparison.
    let comparison = IdentityComparison {
        matches: false,
        first_divergence_index: Some(18),
    };
    assert_eq!(
        speculative.ordinary_target_identity.as_ref(),
        Some(&comparison)
    );
    assert_eq!(
        report.speculative_identity,
        Some(SpeculativeIdentity::Quality)
    );
    assert_eq!(
        report.speculative_identity_comparisons[0].comparison,
        comparison
    );
    assert!(report.failures.is_empty());
    assert_eq!(
        serde_json::to_value(report).unwrap()["speculative_identity"],
        "quality"
    );
}

#[test]
fn quality_rejects_structural_and_forged_identity_joins() {
    // Given valid quality receipts.
    let (manifest, original) = collected(SpeculativeIdentity::Quality);
    for mutation in 0..7 {
        let mut samples = original.clone();
        let speculative = samples
            .iter_mut()
            .find(|s| s.measured.resolved.mtp_depth > 0)
            .unwrap();
        match mutation {
            0 => speculative.ordinary_target_token_ids.as_mut().unwrap()[0] = 9,
            1 => {
                speculative
                    .ordinary_target_identity
                    .as_mut()
                    .unwrap()
                    .matches = true
            }
            2 => {
                speculative
                    .ordinary_target_identity
                    .as_mut()
                    .unwrap()
                    .first_divergence_index = Some(19)
            }
            3 => speculative.measured.build.source_revision = "wrong".into(),
            4 => speculative.measured.pair = 1,
            5 => speculative.measured.resolved.kv = "fp8".into(),
            _ => speculative.measured.prompt_token_ids[0] = 9,
        }
        // When a structural join or comparison is corrupted.
        let result = validate(&manifest, &samples, &[]);
        // Then quality mode cannot admit it.
        assert!(result.is_err(), "mutation {mutation}");
    }
}

#[test]
fn generation_identity_is_required_only_in_exact_mode() {
    // Given a nondegenerate MTP generation differing from its control.
    let (mut manifest, mut rows) = fixture();
    let row = rows
        .iter_mut()
        .find(|r| r.key.kind == QualityKind::Generation)
        .unwrap();
    if let QualityEvidence::Generation { token_ids, .. } = &mut row.evidence {
        token_ids[18] = 2;
    }
    // When gating each declared mode.
    for (identity, fails) in [
        (SpeculativeIdentity::Exact, true),
        (SpeculativeIdentity::Quality, false),
    ] {
        manifest.speculative_identity = identity;
        let report = validate(&manifest, &[], &rows).unwrap();
        // Then only exact mode rejects token inequality.
        assert_eq!(!report.failures.is_empty(), fails);
    }
}

#[test]
fn quality_still_rejects_short_runaway_and_repeated_generation() {
    // Given quality mode with differing MTP IDs.
    let (mut manifest, original) = fixture();
    manifest.speculative_identity = SpeculativeIdentity::Quality;
    for mutation in 0..3 {
        let mut rows = original.clone();
        let row = rows
            .iter_mut()
            .find(|r| r.key.kind == QualityKind::Generation)
            .unwrap();
        if let QualityEvidence::Generation {
            token_ids,
            runaway_special_tokens,
            novel_repeated_eightgram,
            ..
        } = &mut row.evidence
        {
            token_ids[18] = 2;
            match mutation {
                0 => {
                    token_ids.pop();
                }
                1 => *runaway_special_tokens = true,
                _ => *novel_repeated_eightgram = true,
            }
        }
        // When any retained generation guard fails.
        let report = validate(&manifest, &[], &rows).unwrap();
        // Then quality mode fails rather than merely remaining incomplete.
        assert_eq!(report.verdict, Verdict::Fail);
    }
}

#[test]
fn manifest_without_identity_mode_is_rejected() {
    // Given a legacy manifest without a declared identity mode.
    let (manifest, _) = fixture();
    let mut value = serde_json::to_value(manifest).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .remove("speculative_identity");
    // When parsing it at the boundary.
    let result = serde_json::from_value::<Manifest>(value);
    // Then there is no silent default.
    assert!(result.is_err());
}

#[test]
fn identity_comparison_records_length_only_divergence() {
    // Given an identical prefix with a missing suffix.
    let tokens = [1, 2];
    // When comparing against the longer ordinary target.
    let comparison = IdentityComparison::compare(&tokens, &[1, 2, 3]);
    // Then the first absent token is the zero-based divergence.
    assert_eq!(
        comparison,
        IdentityComparison {
            matches: false,
            first_divergence_index: Some(2)
        }
    );
}
