use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy)]
pub(super) enum Encoding {
    Bf16,
    Fp32,
}

impl Encoding {
    fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::Fp32 => 4,
        }
    }

    fn word(self, bytes: &[u8]) -> u32 {
        match self {
            Self::Bf16 => u32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
            Self::Fp32 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        }
    }

    fn value(self, word: u32) -> f64 {
        f64::from(f32::from_bits(match self {
            Self::Bf16 => word << 16,
            Self::Fp32 => word,
        }))
    }
}

pub(super) fn outcome(result: Result<Value>) -> Value {
    match result {
        Ok(report) => json!({"status": "complete", "report": report}),
        Err(error) => json!({"status": "error", "error": format!("{error:#}")}),
    }
}

pub(super) fn attach(report: &mut Value, diagnostic: Result<Value>) {
    report["layer00_diagnostic"] = outcome(diagnostic);
}

pub(super) fn digest(bytes: &[u8]) -> Value {
    json!({"bytes": bytes.len(), "sha256": hex::encode(Sha256::digest(bytes))})
}

pub(super) fn words(bytes: &[u8]) -> Result<Vec<u16>> {
    ensure!(bytes.len().is_multiple_of(2), "incomplete BF16 word");
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect())
}

pub(super) fn compare(left: &[u8], right: &[u8], encoding: Encoding) -> Result<Value> {
    let width = encoding.bytes();
    ensure!(left.len() == right.len(), "comparison extents differ");
    ensure!(
        left.len().is_multiple_of(width),
        "incomplete comparison word"
    );
    let pairs: Vec<_> = left
        .chunks_exact(width)
        .zip(right.chunks_exact(width))
        .map(|(a, b)| (encoding.word(a), encoding.word(b)))
        .collect();
    let first = pairs.iter().position(|(a, b)| a != b);
    let mismatches = pairs.iter().filter(|(a, b)| a != b).count();
    let mut nonfinite = 0;
    let mut max_abs = 0.0_f64;
    let mut max_relative = 0.0_f64;
    for &(a, b) in &pairs {
        let (a, b) = (encoding.value(a), encoding.value(b));
        if a.is_finite() && b.is_finite() {
            let error = (a - b).abs();
            max_abs = max_abs.max(error);
            let scale = a.abs().max(b.abs());
            if scale > 0.0 {
                max_relative = max_relative.max(error / scale);
            }
        } else {
            nonfinite += 1;
        }
    }
    let neighborhood: Vec<_> = first
        .into_iter()
        .flat_map(|index| {
            let start = index.saturating_sub(2);
            let end = (index + 3).min(pairs.len());
            (start..end)
                .map(|index| {
                    json!({"index": index, "left_bits": pairs[index].0,
            "right_bits": pairs[index].1})
                })
                .collect::<Vec<_>>()
        })
        .collect();
    Ok(json!({
        "left": digest(left), "right": digest(right), "word_bytes": width,
        "mismatched_words": mismatches, "equal_bits": mismatches == 0,
        "mismatched_bytes": left.iter().zip(right).filter(|(a, b)| a != b).count(),
        "first_difference": first.map(|index| json!({"index": index,
            "left_bits": pairs[index].0, "right_bits": pairs[index].1})),
        "nonfinite_pairs": nonfinite, "finite_max_abs": max_abs,
        "finite_max_relative": max_relative, "neighborhood": neighborhood,
    }))
}

pub(super) fn history_mapping(histories: [&[u8]; 3], channels: usize) -> Result<Value> {
    let [base, one, two] = histories;
    let row = channels
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("history row overflow"))?;
    let extent = row
        .checked_mul(3)
        .ok_or_else(|| anyhow::anyhow!("history extent overflow"))?;
    ensure!(
        row > 0 && histories.iter().all(|bytes| bytes.len() == extent),
        "history shape mismatch"
    );
    let mapping = [
        ("A.row0_base.row1", &one[..row], &base[row..2 * row]),
        ("A.row1_base.row2", &one[row..2 * row], &base[2 * row..]),
        ("B.row0_base.row2", &two[..row], &base[2 * row..]),
        ("A.row2_B.row1", &one[2 * row..], &two[row..2 * row]),
    ];
    let mut result = serde_json::Map::new();
    for (name, left, right) in mapping {
        result.insert(name.to_owned(), compare(left, right, Encoding::Bf16)?);
    }
    Ok(Value::Object(result))
}

#[cfg(test)]
#[path = "layer00_comparison_tests.rs"]
mod tests;
