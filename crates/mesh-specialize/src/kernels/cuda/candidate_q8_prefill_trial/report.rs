use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(super) const GUARD_WORDS: usize = 128;
pub(super) const GUARD: u16 = 0x5a93;

pub(super) fn hash(bytes: &[u8]) -> String { hex::encode(Sha256::digest(bytes)) }

pub(super) fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

pub(super) fn output(actual: &[u8], table: &[u16], rows: usize) -> Value {
    let words: Vec<_> = actual.as_chunks::<2>().0.iter().map(|word| u16::from_le_bytes(*word)).collect();
    let live = &words[GUARD_WORDS..words.len() - GUARD_WORDS];
    let mut mismatches = 0;
    let mut poisoned = 0;
    let mut first = None;
    for (index, &word) in live.iter().enumerate() {
        let expected = table[index % table.len()];
        poisoned += usize::from(word & 0x7f80 == 0x7f80);
        if word != expected {
            mismatches += 1;
            if first.is_none() {
                first = Some(json!({ "token": index / rows, "row": index % rows,
                    "actual_bits": word, "expected_bits": expected }));
            }
        }
    }
    let guards = words[..GUARD_WORDS].iter().chain(&words[words.len() - GUARD_WORDS..])
        .filter(|&&word| word != GUARD).count();
    json!({ "live_words_checked": live.len(), "mismatches": mismatches,
        "nonfinite_or_poisoned_words": poisoned, "guard_mismatches": guards,
        "guard_words_checked": 2 * GUARD_WORDS, "first_mismatch": first,
        "allocation_sha256": hash(actual), "all_passed": mismatches == 0 && poisoned == 0 && guards == 0 })
}

pub(super) fn unchanged(actual: &[u8], expected: &[u8]) -> Value {
    let mismatches = actual.iter().zip(expected).filter(|(a, b)| a != b).count();
    let first = actual.iter().zip(expected).position(|(a, b)| a != b);
    json!({ "bytes_checked": actual.len(), "mismatches": mismatches,
        "first_mismatch_byte": first, "sha256": hash(actual), "all_passed": mismatches == 0 })
}
