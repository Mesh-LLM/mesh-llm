use super::finite;
use anyhow::{Result, ensure};
use std::ops::Range;

pub(in super::super) fn initialized(source: &[u8], capacity: usize) -> Result<Vec<u8>> {
    ensure!(
        source.len() <= capacity && capacity.is_multiple_of(2),
        "invalid allocation extent"
    );
    let mut bytes = vec![0xff; capacity];
    bytes[..source.len()].copy_from_slice(source);
    Ok(bytes)
}

pub(in super::super) fn transition(
    before: &[u8],
    after: &[u8],
    write: Option<(Range<usize>, usize)>,
) -> Result<()> {
    ensure!(before.len() == after.len(), "boundary extent changed");
    match write {
        Some((range, width)) => {
            ensure!(
                range.start <= range.end && range.end <= after.len(),
                "invalid write extent"
            );
            ensure!(
                before[..range.start] == after[..range.start]
                    && before[range.end..] == after[range.end..],
                "untouched scratch bytes changed"
            );
            finite(&after[range], width)?;
        }
        None => ensure!(before == after, "immutable scratch bytes changed"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omitted_writes_are_rejected_when_required_words_remain_poisoned() {
        let given = initialized(&[], 16).unwrap();
        let mut partial = given.clone();
        partial[..4].copy_from_slice(&2.5_f32.to_le_bytes());
        let when = [
            transition(&given, &given, Some((0..16, 4))),
            transition(&given, &partial, Some((0..16, 4))),
        ];
        assert!(when.into_iter().all(|result| result.is_err()));
    }

    #[test]
    fn mutation_is_rejected_when_operand_record_or_table_is_immutable() {
        let given = initialized(&[3; 12], 20).unwrap();
        let mut changed = given.clone();
        changed[4] ^= 1;
        let when = transition(&given, &changed, None);
        assert!(when.is_err());
    }

    #[test]
    fn tail_mutation_is_rejected_when_only_first_row_is_writable() {
        let given = initialized(&[], 16).unwrap();
        let mut changed = [2.5_f32.to_le_bytes(); 4].concat();
        changed[8..].copy_from_slice(&given[8..]);
        changed[12] ^= 1;
        let when = transition(&given, &changed, Some((0..8, 4)));
        assert!(when.is_err());
    }

    #[test]
    fn prior_output_corruption_is_rejected_when_second_row_is_written() {
        let given = [2.5_f32.to_le_bytes(); 4].concat();
        let mut changed = given.clone();
        changed[..4].copy_from_slice(&7.0_f32.to_le_bytes());
        let when = transition(&given, &changed, Some((8..16, 4)));
        assert!(when.is_err());
    }

    #[test]
    fn complete_writes_pass_when_both_encodings_replace_poison_and_preserve_padding() {
        let given = [2, 4].map(|width| (width, initialized(&[], 24).unwrap()));
        let when = given
            .into_iter()
            .map(|(width, before)| {
                let mut after = before.clone();
                let word = match width {
                    2 => 0x4020_u16.to_le_bytes().to_vec(),
                    4 => 2.5_f32.to_le_bytes().to_vec(),
                    _ => unreachable!(),
                };
                for destination in after[..16].chunks_exact_mut(width) {
                    destination.copy_from_slice(&word);
                }
                transition(&before, &after, Some((0..16, width)))
            })
            .collect::<Vec<_>>();
        assert!(when.into_iter().all(|result| result.is_ok()));
    }

    #[test]
    fn record_source_corruption_is_rejected_when_fold_must_only_read_it() {
        let given = [2.5_f32.to_le_bytes(); 8].concat();
        let mut changed = given.clone();
        changed[28..].copy_from_slice(&7.0_f32.to_le_bytes());
        let when = transition(&given, &changed, None);
        assert!(when.is_err());
    }

    #[test]
    fn omitted_bf16_writes_are_rejected_when_one_word_retains_poison() {
        let given = initialized(&[], 12).unwrap();
        let mut partial = [0x4020_u16.to_le_bytes(); 6].concat();
        partial[6..8].copy_from_slice(&given[6..8]);
        let when = transition(&given, &partial, Some((0..12, 2)));
        assert!(when.is_err());
    }
}
