//! Exact pre-FC checks for the Rust schedule. FC arithmetic remains uncertified.

#[path = "native_mtp_norm.rs"]
pub(super) mod norm;
#[path = "native_mtp_stem_tests.rs"]
#[cfg(test)]
mod tests;

use anyhow::{Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};

pub const WIDTH: usize = 5120;

pub struct Weights {
    pub embedding: Vec<u16>,
    pub hidden: Vec<u16>,
    pub input: Vec<u16>,
}

pub struct Expected {
    pub gathered: Vec<u16>,
    pub embedding: Vec<u16>,
    pub hidden: Vec<u16>,
    pub concatenated: Vec<u16>,
    pub gain_discriminating_words: [usize; 2],
}

pub fn expected(gathered: Vec<u16>, hidden: &[u16], weights: &Weights) -> Result<Expected> {
    ensure!(gathered.len() == hidden.len(), "stem row extent mismatch");
    ensure!(
        matches!(hidden.len(), WIDTH | 25_600),
        "stem requires T1 or T5"
    );
    let embedding = normalize(&gathered, &weights.embedding)?;
    let normalized_hidden = normalize(hidden, &weights.hidden)?;
    let gain_discriminating_words = [
        gain_discrimination(&gathered, &weights.embedding, &embedding)?,
        gain_discrimination(hidden, &weights.hidden, &normalized_hidden)?,
    ];
    let hidden = normalized_hidden;
    let concatenated = embedding
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .zip(hidden.as_chunks::<WIDTH>().0)
        .flat_map(|(embedding, hidden)| embedding.iter().chain(hidden).copied())
        .collect();
    Ok(Expected {
        gathered,
        embedding,
        hidden,
        concatenated,
        gain_discriminating_words,
    })
}

fn gain_discrimination(input: &[u16], weight: &[u16], offset: &[u16]) -> Result<usize> {
    let plain = norm::evaluate(
        &norm::Request {
            input,
            weight,
            epsilon: 1e-6,
        },
        norm::Gain::Plain,
    )?;
    ensure!(
        plain
            .scheduled
            .iter()
            .all(|&word| norm::decode(word).is_finite())
            && plain.ideal.iter().all(|value| value.is_finite()),
        "nonfinite plain-gain diagnostic"
    );
    Ok(compare(offset, &plain.scheduled).mismatch_count)
}

pub fn normalize(input: &[u16], weights: &[u16]) -> Result<Vec<u16>> {
    ensure!(weights.len() == WIDTH, "stem norm weight extent mismatch");
    for row in input.as_chunks::<WIDTH>().0 {
        let sum: f64 = row
            .iter()
            .map(|&word| f64::from(norm::decode(word)).powi(2))
            .sum();
        ensure!(
            sum.is_finite() && sum < f64::from(f32::MAX) / 2.0,
            "nonfinite or overflow-risk reference norm intermediate"
        );
    }
    let result = norm::evaluate(
        &norm::Request {
            input,
            weight: weights,
            epsilon: 1e-6,
        },
        norm::Gain::Offset,
    )?;
    ensure!(
        result
            .scheduled
            .iter()
            .all(|&word| norm::decode(word).is_finite())
            && result.ideal.iter().all(|value| value.is_finite()),
        "nonfinite reference norm result"
    );
    Ok(result.scheduled)
}

#[derive(Serialize)]
pub struct Mismatch {
    pub index: usize,
    pub expected: u16,
    pub actual: u16,
}

#[derive(Serialize)]
pub struct Comparison {
    pub expected_words: usize,
    pub actual_words: usize,
    pub compared_words: usize,
    pub mismatch_count: usize,
    pub nonfinite_words: usize,
    pub first_mismatches: Vec<Mismatch>,
    pub passed: bool,
}

pub fn compare(expected: &[u16], actual: &[u16]) -> Comparison {
    let mut mismatches = Vec::new();
    let mut mismatch_count = 0;
    for (index, (&expected, &actual)) in expected.iter().zip(actual).enumerate() {
        if expected != actual {
            mismatch_count += 1;
            if mismatches.len() < 8 {
                mismatches.push(Mismatch {
                    index,
                    expected,
                    actual,
                });
            }
        }
    }
    let nonfinite_words = expected
        .iter()
        .chain(actual)
        .filter(|&&word| !norm::decode(word).is_finite())
        .count();
    Comparison {
        expected_words: expected.len(),
        actual_words: actual.len(),
        compared_words: expected.len().min(actual.len()),
        mismatch_count,
        nonfinite_words,
        first_mismatches: mismatches,
        passed: !expected.is_empty()
            && expected.len() == actual.len()
            && mismatch_count == 0
            && nonfinite_words == 0,
    }
}

pub fn mixed(rows: usize) -> Result<Vec<u16>> {
    ensure!(matches!(rows, 1 | 5), "mixed fixture requires T1 or T5");
    const PATTERN: [u16; 16] = [
        0x0000, 0x8000, 0x3b81, 0xbc37, 0x3d55, 0xbec3, 0x3f01, 0xbf7f, 0x3f81, 0xbfab, 0x402d,
        0xc0d3, 0x4157, 0xc18b, 0x4271, 0xc2ef,
    ];
    Ok((0..rows * WIDTH)
        .map(|index| PATTERN[(index * 7 + index / WIDTH * 3 + index / 16) % PATTERN.len()])
        .collect())
}

pub fn hash(words: &[u16]) -> String {
    let mut hash = Sha256::new();
    for word in words {
        hash.update(word.to_le_bytes());
    }
    hex::encode(hash.finalize())
}

pub fn words(bytes: &[u8]) -> Result<Vec<u16>> {
    ensure!(bytes.len().is_multiple_of(2), "incomplete BF16 word");
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect())
}
