use super::*;

fn weights() -> Weights {
    Weights {
        embedding: vec![0x3e80; WIDTH],
        hidden: vec![0xbe80; WIDTH],
        input: vec![0; WIDTH],
    }
}

#[test]
fn rejects_plain_gain_when_offset_gain_is_required() {
    let input = mixed(1).unwrap();
    let weights = weights();
    let expected = normalize(&input, &weights.hidden).unwrap();
    let plain = norm::evaluate(
        &norm::Request {
            input: &input,
            weight: &weights.hidden,
            epsilon: 1e-6,
        },
        norm::Gain::Plain,
    )
    .unwrap();

    let result = compare(&expected, &plain.scheduled);

    assert!(!result.passed);
    assert!(result.mismatch_count > 0);
}

#[test]
fn rejects_reversed_halves_when_embedding_is_first() {
    let hidden = mixed(5).unwrap();
    let gathered = vec![0x3f80; hidden.len()];
    let expected = expected(gathered, &hidden, &weights()).unwrap();
    let reversed: Vec<_> = expected
        .hidden
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .zip(expected.embedding.as_chunks::<WIDTH>().0)
        .flat_map(|(hidden, embedding)| hidden.iter().chain(embedding).copied())
        .collect();

    let result = compare(&expected.concatenated, &reversed);

    assert!(!result.passed);
}

#[test]
fn rejects_interior_corruption_when_endpoints_match() {
    let expected = mixed(5).unwrap();
    let mut actual = expected.clone();
    actual[WIDTH * 2 + 731] ^= 1;

    let result = compare(&expected, &actual);

    assert!(!result.passed);
    assert_eq!(result.mismatch_count, 1);
    assert_eq!(result.first_mismatches[0].index, WIDTH * 2 + 731);
}

#[test]
fn rejects_column_major_packing_when_rows_are_embedding_first() {
    let hidden = mixed(5).unwrap();
    let expected = expected(vec![0x3f80; hidden.len()], &hidden, &weights()).unwrap();
    let mut packed = expected.embedding.clone();
    packed.extend_from_slice(&expected.hidden);

    let result = compare(&expected.concatenated, &packed);

    assert!(!result.passed);
}

#[test]
fn rejects_empty_comparison_when_no_words_were_checked() {
    let expected = [];

    let result = compare(&expected, &expected);

    assert!(!result.passed);
}

#[test]
fn rejects_incomplete_readback_when_prefix_matches() {
    let expected = mixed(1).unwrap();

    let result = compare(&expected, &expected[..WIDTH - 1]);

    assert!(!result.passed);
    assert_eq!(result.compared_words, WIDTH - 1);
}

#[test]
fn rejects_matching_nonfinite_words() {
    let expected = [0x7f80, 0x7fc0];

    let result = compare(&expected, &expected);

    assert!(!result.passed);
    assert_eq!(result.nonfinite_words, 4);
}

#[test]
fn rejects_overflowing_intermediate_when_input_words_are_finite() {
    let input = vec![0x7f7f; WIDTH];

    let result = normalize(&input, &weights().input);

    assert!(result.is_err());
}

#[test]
fn accepts_complete_finite_exact_words() {
    let expected = mixed(5).unwrap();

    let result = compare(&expected, &expected);

    assert!(result.passed);
    assert_eq!(result.compared_words, WIDTH * 5);
}
