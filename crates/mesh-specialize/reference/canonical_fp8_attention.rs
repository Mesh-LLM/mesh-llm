//! Independent FP64 oracle over encoded cache planes, shared with the existing
//! grouped-attention check. It does not call the candidate or reproduce its splits.
use crate::kernels::cuda::kv_fp8_grouped_trial::reference as logical;

pub(crate) fn bf16(bits: u16) -> f64 {
    logical::bf16(bits)
}

pub(crate) struct Cache {
    pub key: Vec<u8>,
    pub value: Vec<u8>,
    pub key_scale: Vec<u16>,
    pub value_scale: Vec<u16>,
}

/// Finite encoded fixtures with nonconstant channels, heads, keys, and signs.
/// Poison changes every row after the first query's causal endpoint, including
/// later appended rows. Query zero must remain invariant across poison variants.
pub(crate) fn fixture(capacity: usize, past: usize, poison: bool) -> Cache {
    let codes = |seed: usize| {
        (0..capacity * 4 * 256)
            .map(|i| {
                let future = poison && i / 1024 > past;
                let x = i.wrapping_mul(1664525).wrapping_add(seed)
                    ^ if future { 0x7193_a5d7 } else { 0 };
                let magnitude = 0x18 + ((x >> 9) % 65) as u8;
                magnitude | (((x >> 17) & 1) as u8 * 128)
            })
            .collect()
    };
    Cache {
        key: codes(311),
        value: codes(971),
        key_scale: vec![0x2c00; capacity * 4],
        value_scale: vec![0x2c00; capacity * 4],
    }
}

pub(crate) fn queries(rows: usize) -> Vec<u16> {
    (0..rows * 24 * 256)
        .map(|i| {
            let x = ((i * 37 + 17) % 1024) as f32 / 1024.0 - 0.5;
            let bits = x.to_bits();
            ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
        })
        .collect()
}

pub(crate) fn expected(cache: &Cache, q: &[u16], rows: usize, past: usize) -> Vec<f64> {
    let (k, v) = logical::decode_cache(
        &cache.key,
        &cache.value,
        &cache.key_scale,
        &cache.value_scale,
        past + rows,
    );
    logical::attention(q, &k, &v, rows, past)
}

/// Exactly the existing grouped-attention bound. Bitwise ordinary equivalence is
/// a separate, stricter comparison and never inferred from this numerical check.
pub(crate) fn check(actual: &[u16], expected: &[f64]) -> (f64, f64, bool) {
    if actual.len() != expected.len() || actual.is_empty() {
        return (f64::INFINITY, f64::INFINITY, false);
    }
    let (max, mean) = logical::errors(actual.iter().map(|x| bf16(*x)), expected.iter().copied());
    (max, mean, max <= 2e-2 && mean <= 2e-3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_ignores_future_when_appended_rows_change() {
        // Given equal causal prefixes and distinct suffixes, when evaluated, then row zero agrees.
        let q = queries(3);
        let a = expected(&fixture(8, 2, false), &q, 3, 2);
        let b = expected(&fixture(8, 2, true), &q, 3, 2);
        assert_eq!(&a[..24 * 256], &b[..24 * 256]);
        assert_ne!(&a[24 * 256..], &b[24 * 256..]);
    }

    #[test]
    fn oracle_is_uniform_when_queries_are_zero() {
        // Given zero Q and constant V, when evaluated, then every output equals V.
        let mut cache = fixture(3, 0, false);
        cache.value.fill(0x38); // E4M3 1 times FP16 1/16.
        let output = expected(&cache, &vec![0; 2 * 24 * 256], 2, 0);
        assert!(output.iter().all(|value| *value == 0.0625));
    }

    #[test]
    fn numerical_check_fails_when_nonfinite_or_incomplete() {
        // Given invalid numerical evidence, when checked, then never accept it.
        for (actual, expected) in [
            (vec![], vec![]),
            (vec![0], vec![]),
            (vec![0x7fc0], vec![0.0]),
            (vec![0], vec![f64::NAN]),
        ] {
            assert!(!check(&actual, &expected).2);
        }
        assert!(check(&[0], &[0.0]).2);
    }
}
