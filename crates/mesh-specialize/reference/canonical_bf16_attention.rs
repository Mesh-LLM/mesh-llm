//! Fixtures for the inactive BF16 lift. Arithmetic and acceptance remain owned by
//! attention_v2_reference, which uses the existing complete-dot FP64 oracle.
pub(crate) use crate::attention_v2_reference::{compare, run};
use crate::entry_reference::round_bf16;

pub(crate) struct Cache {
    pub key: Vec<u16>,
    pub value: Vec<u16>,
}

fn value(index: usize, seed: u32) -> u16 {
    let mut x = (index as u32).wrapping_add(seed);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    round_bf16(((x % 1025) as f32 - 512.0) / 512.0)
}

/// Poison starts strictly after an individual causal endpoint. Finite changed
/// appended rows remain admissible to the unchanged multi-row FP64 oracle.
pub(crate) fn fixture(capacity: usize, past: usize, poison: bool) -> Cache {
    let plane = |seed| {
        (0..capacity * 4 * 256)
            .map(|i| {
                let seed = if poison && i / 1024 > past {
                    seed ^ 0x7193_a5d7
                } else {
                    seed
                };
                value(i, seed)
            })
            .collect()
    };
    Cache {
        key: plane(311),
        value: plane(971),
    }
}

pub(crate) fn queries(rows: usize) -> Vec<u16> {
    (0..rows * 24 * 256).map(|i| value(i, 17)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_ignores_future_when_appended_rows_change() {
        // Given distinct future rows, when evaluated, then only later queries change.
        let q = queries(3);
        let a = fixture(8, 2, false);
        let b = fixture(8, 2, true);
        let a = run(&q, &a.key, &a.value, 3, 2, 8).unwrap();
        let b = run(&q, &b.key, &b.value, 3, 2, 8).unwrap();
        assert_eq!(&a.unrounded[..24 * 256], &b.unrounded[..24 * 256]);
        assert_ne!(&a.unrounded[24 * 256..], &b.unrounded[24 * 256..]);
    }

    #[test]
    fn oracle_is_uniform_when_queries_are_zero() {
        // Given zero Q and constant V, when evaluated, then output is exactly V.
        let mut cache = fixture(3, 0, false);
        cache.value.fill(round_bf16(0.5));
        let output = run(&vec![0; 2 * 24 * 256], &cache.key, &cache.value, 2, 0, 3).unwrap();
        assert!(output.unrounded.iter().all(|value| *value == 0.5));
    }
}
